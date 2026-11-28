"""Round 43 architecture, adapted to the existing TinyStories protocol.
No extra learned parameters; packed QKV, cached RoPE, FP32 reductions.
GPU fusion is selected by TrainOptimized.py (FlexAttention + torch.compile).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

VARIANTS = ('round43', 'round43_no_bias')
QUAD_K = .25 / math.sqrt(2 * math.pi)
NORM_EPS = torch.finfo(torch.float32).eps
RMS_MIN = 1e-8


def score_mod(score, b, h, q_idx, kv_idx):
    d = q_idx - kv_idx
    return score - .4 * (d - 1).abs() - .35 * (d == 0)


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def predecessor_mask(context):
    p = torch.arange(context)
    d = p[:, None] - p[None, :]
    return (-.4 * (d - 1).abs().float() - .35 * (d == 0).float()).masked_fill(d < 0, -torch.inf)


def gain_at(step, steps):
    return .5 + .5 * max(0., min(1., (step / steps - .2) / .8))


def apply_rope(x, cos, sin):
    u, v = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((u * cos - v * sin, u * sin + v * cos), -1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def with_magnitude(self, x):
        # Same FP32 RMSNorm epsilon as Round 43. Reuse the moment for trace.
        xf = x.float()
        m = xf.square().mean(-1, keepdim=True)
        z = xf * torch.rsqrt(m + NORM_EPS) * self.weight.float()
        return z.to(x.dtype), m / (m + NORM_EPS)

    def forward(self, x):
        return self.with_magnitude(x)[0]


class PackedQKV(nn.Module):
    def __init__(self, d):
        super().__init__()
        # Match original Model.py RNG draws exactly (q, k, v separately).
        q, k, v = (nn.Linear(d, d) for _ in range(3))
        self.weight = nn.Parameter(torch.cat([m.weight.detach() for m in (q, k, v)]))
        self.bias = nn.Parameter(torch.cat([m.bias.detach() for m in (q, k, v)]))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Attention(nn.Module):
    def __init__(self, d, heads, context, local_bias=False):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.heads, self.head_dim = heads, d // heads
        self.context, self.local_bias = context, local_bias
        self.qkv = PackedQKV(d)
        self.out = nn.Linear(d, d)
        self.flex_mask = None
        self.flex = False
        if local_bias:
            self.register_buffer('bias', predecessor_mask(context), persistent=False)

    def set_backend(self, backend, device):
        self.flex = self.local_bias and backend == 'flex'
        self.flex_mask = None
        if self.flex:
            from torch.nn.attention.flex_attention import create_block_mask
            self.flex_mask = create_block_mask(causal_mask, B=None, H=None,
                                               Q_LEN=self.context, KV_LEN=self.context,
                                               device=str(device))

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.flex and T == self.context and torch.compiler.is_compiling():
            from torch.nn.attention.flex_attention import flex_attention
            y = flex_attention(q, k, v, score_mod=score_mod, block_mask=self.flex_mask)
        elif self.local_bias:
            # FP32 mask avoids quantizing the prior; full causal attention, not a window.
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias[:T, :T], is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, context, first=False, local_bias=False):
        super().__init__()
        self.first = first
        self.norm1 = RMSNorm(d)
        self.attn = Attention(d, heads, context, local_bias)
        self.norm2 = RMSNorm(d)
        # Preserve original model's parameter initialization order.
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.Identity(), nn.Linear(4 * d, d))

    def forward(self, x, cos, sin, gain):
        old = x
        x = x + self.attn(self.norm1(x), cos, sin)
        z, unit_mean_square = self.norm2.with_magnitude(x)
        h = self.mlp[0](z)
        # Original trace = ||W_up * norm_gain||^2 * mean((z/norm_gain)^2).
        # Computing the second factor directly avoids division by learned gains.
        trace = (self.mlp[0].weight.float() * self.norm2.weight.float()).square().sum(-1)
        h2 = h.float().square()
        r = h2.mean(-1, keepdim=True).clamp_min(RMS_MIN).sqrt()
        activated = QUAD_K * (h2 - trace * unit_mean_square) / r
        x = x + self.mlp[2](activated.to(h.dtype))
        if self.first:
            return torch.add(x, z, alpha=-.25)
        # Whole-block gain (NOT separate attention/FFN scaling).
        rms = old.float().square().mean(-1, keepdim=True).clamp_min(RMS_MIN).sqrt()
        return old + gain * rms * (x - old)


class Transformer(nn.Module):
    def __init__(self, vocab_size, d=320, layers=6, heads=5, context=256,
                 variant='round43', checkpoint_blocks=False, init='matched'):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant: {variant}')
        if init not in ('matched', 'round43'):
            raise ValueError(f'Unknown initialization: {init}')
        self.context, self.checkpoint_blocks = context, checkpoint_blocks
        self.token_emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList([Block(d, heads, context, first=i == 0,
                                           local_bias=i == 0 and variant == 'round43')
                                     for i in range(layers)])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        if init == 'round43':
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding, PackedQKV)):
                    nn.init.normal_(m.weight, std=.02)
                    if getattr(m, 'bias', None) is not None:
                        nn.init.zeros_(m.bias)
        ang = torch.arange(context).float()[:, None] * 10000 ** (-torch.arange(0, d // heads, 2).float() / (d // heads))
        self.register_buffer('cos', ang.cos(), persistent=False)
        self.register_buffer('sin', ang.sin(), persistent=False)
        # A tensor, not a Python float: changing gain need not trigger recompilation.
        self.register_buffer('gain', torch.tensor(.5), persistent=False)

    def set_backend(self, backend, device):
        for b in self.blocks:
            b.attn.set_backend(backend, device)

    def set_gain(self, step, steps):
        self.gain.fill_(gain_at(step, steps))

    def forward(self, x):
        T = x.shape[1]
        assert T <= self.context
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.token_emb(x)
        for block in self.blocks:
            if self.training and self.checkpoint_blocks:
                x = checkpoint(block, x, cos, sin, self.gain, use_reentrant=False)
            else:
                x = block(x, cos, sin, self.gain)
        return self.lm_head(self.norm(x))


@torch.no_grad()
def negative_identity(model):
    # Retained for CSV compatibility. For a quadratic FFN this is a weight
    # diagnostic, NOT the actual linearized FFN Jacobian.
    return [float((b.mlp[2].weight.float() * b.mlp[0].weight.float().T).sum()
                  / (2 * b.norm2.weight.numel())) for b in model.blocks]
