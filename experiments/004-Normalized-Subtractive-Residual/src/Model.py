import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

VARIANTS = ('baseline', 'nsr')
XSA_VARIANTS = ('xsa', 'xsa_nsr')

def apply_rope(q, k):
    B, H, T, D = q.shape
    assert D % 2 == 0

    positions = torch.arange(T, device=q.device)

    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, D, 2, device=q.device).float() / D)
    )

    angles = torch.outer(positions, inv_freq)

    cos = angles.cos()[None, None, :, :].to(q.dtype)
    sin = angles.sin()[None, None, :, :].to(q.dtype)

    def rotate(x):
        x = x.reshape(B, H, T, D // 2, 2)

        x1 = x[..., 0]
        x2 = x[..., 1]

        rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)

        return rotated.flatten(-2)

    return rotate(q), rotate(k)


class Attention(nn.Module):

    def __init__(self, d=72, heads=4, exclusive=False):
        super().__init__()
        assert d % heads == 0
        assert (d // heads) % 2 == 0

        self.heads = heads
        self.head_dim = d // heads
        self.exclusive = exclusive

        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x):

        B, T, D = x.shape

        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        # [B, T, D] -> [B, heads, T, head_dim]
        q = q.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to queries and keys
        q, k = apply_rope(q, k)
        v = v.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.exclusive:
            unit_v = F.normalize(v, dim=-1)
            y = y - (y * unit_v).sum(dim=-1, keepdim=True) * unit_v

        # [B, heads, T, head_dim] -> [B, T, D]
        y = y.transpose(1, 2).contiguous().reshape(B, T, D)

        return self.out(y)

class Block(nn.Module):

    def __init__(self, d, heads, subtract=False, exclusive=False):
        super().__init__()

        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, exclusive)
        self.subtract = subtract

        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        z = self.norm2(x)
        x = x + self.mlp(z)
        if self.subtract:
            x = torch.add(x, z, alpha=-0.25)
        return x

class Transformer(nn.Module):

    def __init__(self, vocab_size, d=72, layers=2, heads=4, context=128, variant=VARIANTS[0], checkpoint_blocks=False):
        super().__init__()

        if variant not in VARIANTS + XSA_VARIANTS:
            raise ValueError(f'Unknown variant: {variant}')
        self.checkpoint_blocks = checkpoint_blocks
        self.context = context

        self.token_emb = nn.Embedding(vocab_size, d)

        self.blocks = nn.ModuleList([
            Block(d, heads, subtract=(variant in ('nsr', 'xsa_nsr') and i == 0),
                  exclusive=variant in XSA_VARIANTS) for i in range(layers)
        ])

        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, x):
        B, T = x.shape
        assert T <= self.context

        x = self.token_emb(x)

        for block in self.blocks:
            if self.training and self.checkpoint_blocks:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.norm(x)
        logits = self.lm_head(x)

        return logits

@torch.no_grad()
def negative_identity(model):
    # trace(W2 @ W1) is the elementwise inner product of W2 and W1.T.
    return [float((b.mlp[2].weight.float() * b.mlp[0].weight.float().T).sum()
                  / (2 * b.norm2.normalized_shape[0])) for b in model.blocks]
