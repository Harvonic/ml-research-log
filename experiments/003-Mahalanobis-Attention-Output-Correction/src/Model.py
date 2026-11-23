import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = [
    'baseline',
    'mahalanobis',
    'pre-softmax-mahalanobis',
    'xsa-mahalanobis',
    'mahalanobis-xsa',
    # 'full-covariance-mahalanobis', this one gonna take too long lol so commented out
]

ALPHA = 0.1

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

    def __init__(self, d=72, heads=4, variant=VARIANTS[0], alpha=ALPHA):
        super().__init__()
        assert d % heads == 0
        assert (d // heads) % 2 == 0

        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant: {variant}. Choose from {VARIANTS}')

        self.heads = heads
        self.head_dim = d // heads
        self.variant = variant
        self.alpha = alpha

        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def mahalanobis_distance(self, v, full=False):
        B, H, T, D = v.shape
        v32 = v.float()

        counts = torch.arange(1, T + 1, device=v.device, dtype=v32.dtype).view(1, 1, T, 1)
        mean = v32.cumsum(dim=2) / counts

        if full:
            outer = v32.unsqueeze(-1) * v32.unsqueeze(-2)
            cov = outer.cumsum(dim=2) / counts.unsqueeze(-1) - mean.unsqueeze(-1) * mean.unsqueeze(-2)
            cov = (cov + cov.transpose(-1, -2)) * 0.5
            cov = cov + 0.5 * torch.eye(D, device=v.device, dtype=v32.dtype)

            diff = v32.unsqueeze(3) - v32.unsqueeze(2)
            solved = torch.linalg.solve(cov, diff.transpose(-1, -2)).transpose(-1, -2)
            d2 = (diff * solved).sum(dim=-1)
        else:
            var = (v32.square().cumsum(dim=2) / counts - mean.square()).clamp_min(0)
            inv = (var + 0.5).reciprocal()

            # Keep the distance matmuls in float32 even during mixed-precision training.
            with torch.autocast(device_type=v.device.type, enabled=False):
                d2 = (v32.square() * inv).sum(-1, keepdim=True) + inv @ v32.square().transpose(-1, -2) - 2 * (v32 * inv) @ v32.transpose(-1, -2)

        return d2.clamp_min(0)

    def apply_xsa(self, y, v):
        v_norm = F.normalize(v, dim=-1)
        return y - (y * v_norm).sum(dim=-1, keepdim=True) * v_norm

    def apply_mahalanobis(self, y, v, a, full=False):
        d2 = self.mahalanobis_distance(v, full=full)
        similarity = torch.exp(-d2 / (2 * self.head_dim)).to(v.dtype)
        weighted = a * similarity
        delta = weighted.sum(dim=-1, keepdim=True) * v - weighted @ v
        return y - self.alpha * delta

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

        scores = q @ k.transpose(-1, -2) / (self.head_dim ** 0.5)

        if self.variant == 'pre-softmax-mahalanobis':
            d2 = self.mahalanobis_distance(v)
            scores = scores - self.alpha * d2 / (2 * self.head_dim)

        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        a = F.softmax(scores.masked_fill(~causal, float('-inf')), dim=-1).to(v.dtype)
        y = a @ v

        if self.variant == 'mahalanobis':
            y = self.apply_mahalanobis(y, v, a)
        elif self.variant == 'xsa-mahalanobis':
            y = self.apply_xsa(y, v)
            y = self.apply_mahalanobis(y, v, a)
        elif self.variant == 'mahalanobis-xsa':
            y = self.apply_mahalanobis(y, v, a)
            y = self.apply_xsa(y, v)
        elif self.variant == 'full-covariance-mahalanobis':
            y = self.apply_mahalanobis(y, v, a, full=True)

        # [B, heads, T, head_dim] -> [B, T, D]
        y = y.transpose(1, 2).contiguous().reshape(B, T, D)

        return self.out(y)

class Block(nn.Module):

    def __init__(self, d, heads, variant, alpha):
        super().__init__()

        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, variant, alpha)

        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Transformer(nn.Module):

    def __init__(self, vocab_size, d=72, layers=2, heads=4, context=128, variant=VARIANTS[0], alpha=ALPHA):
        super().__init__()

        self.context = context

        self.token_emb = nn.Embedding(vocab_size, d)

        self.blocks = nn.ModuleList([
            Block(d, heads, variant, alpha) for _ in range(layers)
        ])

        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, x):
        B, T = x.shape
        assert T <= self.context

        x = self.token_emb(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        logits = self.lm_head(x)

        return logits

if __name__ == "__main__":
    model = Transformer(vocab_size=100, d=72, layers=2, heads=4, context=128, variant='mahalanobis')
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
