"""Round 60: NSR, repeater attention, SGELU, affine-free hidden LayerNorm.
Default PyTorch initialization; packed QKV preserves original RNG draws.
"""
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("round60", "round60_no_hidden_norm", "round60_baseline", "round60_nsr")


def repeater_layers(layers, coverage=.125):
    if not 0 <= coverage <= 1 or layers < 1:
        raise ValueError('Invalid repeater coverage or layer count')
    count = max(1, round(layers * coverage))
    return {i * layers // count for i in range(count)}


def score_mod(score, b, h, q_idx, kv_idx):
    d = q_idx - kv_idx
    return score - .4 * (d - 1).abs() - .35 * (d == 0)


def causal(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def rope(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class PackedQKV(nn.Module):
    def __init__(self, d):
        super().__init__()
        # Preserve RNG draws of three separate nn.Linear modules.
        modules = [nn.Linear(d, d) for _ in range(3)]
        self.weight = nn.Parameter(torch.cat([m.weight.detach() for m in modules]))
        self.bias = nn.Parameter(torch.cat([m.bias.detach() for m in modules]))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Attention(nn.Module):
    def __init__(self, d, heads, repeat):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.repeat = repeat
        self.qkv = PackedQKV(d)
        self.out = nn.Linear(d, d)

    def forward(self, x, cos, sin, bias, block_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B,T,3,self.heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if self.repeat:
            if block_mask is not None and torch.compiler.is_compiling():
                from torch.nn.attention.flex_attention import flex_attention
                y = flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
            y = y + F.pad(v[:, :, :-1, :], (0, 0, 1, 0))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1,2).reshape(B,T,D))


class Block(nn.Module):
    def __init__(self, d, heads, repeat, nsr, modified, hidden_norm):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, repeat)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.nsr, self.modified, self.hidden_norm = nsr, modified, hidden_norm

    def forward(self, x, cos, sin, bias, block_mask):
        x = x + self.attn(self.norm1(x), cos, sin, bias, block_mask)
        z = self.norm2(x)
        u = self.mlp[0](z)
        h = F.gelu(u)
        if self.modified:
            h = h - .5*u
        if self.hidden_norm:
            h = F.layer_norm(h, (h.shape[-1],), eps=1e-5)
        x = x + self.mlp[2](h)
        if self.nsr:
            x = torch.add(x, z, alpha=-.25)
        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size, d=320, layers=6, heads=5, context=256,
                 variant='round60', coverage=.125, init='matched'):
        super().__init__()
        assert d % heads == 0 and (d//heads)%2 == 0
        if variant not in VARIANTS:
            raise ValueError(variant)
        if init not in ('matched', 'round43'):
            raise ValueError(init)
        modified = variant in ('round60','round60_no_hidden_norm')
        self.context = context
        self.repeaters = repeater_layers(layers, coverage) if modified else set()
        self.token_emb = nn.Embedding(vocab_size,d)
        self.blocks = nn.ModuleList([Block(d,heads,i in self.repeaters,
            i == 0 and variant != 'round60_baseline',modified,variant=='round60') for i in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d,vocab_size,bias=False)
        if init == "round43":
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding, PackedQKV)):
                    nn.init.normal_(m.weight, std=.02)
                    if getattr(m, "bias", None) is not None:
                        nn.init.zeros_(m.bias)
        hd = d//heads
        pos = torch.arange(context)
        inv_freq = 1. / (10000 ** (torch.arange(0,hd,2).float()/hd))
        angles = torch.outer(pos, inv_freq)
        self.register_buffer('cos',angles.cos(),persistent=False)
        self.register_buffer('sin',angles.sin(),persistent=False)
        dist=pos[:,None]-pos[None,:]
        bias=(-.4*(dist-1).abs().float()-.35*(dist==0).float()).masked_fill(dist<0,-torch.inf)
        self.register_buffer('bias',bias,persistent=False)
        self.block_mask=None

    def set_backend(self, backend, device):
        self.block_mask = None
        if backend == "flex" and self.repeaters:
            from torch.nn.attention.flex_attention import create_block_mask
            self.block_mask=create_block_mask(causal,B=None,H=None,Q_LEN=self.context,
                                               KV_LEN=self.context,device=str(device))

    def forward(self, ids):
        t=ids.shape[1]
        assert t <= self.context
        if self.block_mask is not None and torch.compiler.is_compiling():
            assert t == self.context, 'Flex benchmark uses fixed context'
        x=self.token_emb(ids)
        for block in self.blocks:
            x=block(x,self.cos[:t],self.sin[:t],self.bias[:t,:t],self.block_mask)
        return self.lm_head(self.norm(x))


@torch.no_grad()
def negative_identity(model):
    # Original beta CSV diagnostic; not the actual SGELU Jacobian.
    return [float((b.mlp[2].weight.float() * b.mlp[0].weight.float().T).sum()
                  / (2 * b.norm2.weight.numel())) for b in model.blocks]
