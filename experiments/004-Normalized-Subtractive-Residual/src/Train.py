import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from tokenizers import Tokenizer

from Model import Transformer, VARIANTS, negative_identity
from RunProtocol import comparable_config

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / 'src/vocab.json'
SEEDS = (5, 12, 23, 42, 71)
CONTEXT = 256
BATCH = 32
TRAIN_STORIES = 100_000
HELDOUT_STORIES = 2_048  # per split
LR = 3e-4


@dataclass(frozen=True)
class Scale:
    width: int
    layers: int
    heads: int
    microbatch: int
    steps: int
    eval_every: int


SCALES = {
    '1M': Scale(96, 2, 3, 32, 512, 32),
    '10M': Scale(320, 6, 5, 16, 2048, 64),
    '30M': Scale(512, 8, 8, 8, 4096, 128),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    from datasets import Dataset, concatenate_datasets, load_dataset

    key = f'v1-{digest(VOCAB)[:16]}-{TRAIN_STORIES}-{HELDOUT_STORIES}'
    parent = ROOT / 'data'
    target = parent / key
    parent.mkdir(exist_ok=True)
    if not target.exists():
        tokenizer = Tokenizer.from_file(str(VOCAB))
        eos = tokenizer.token_to_id('[EOS]')
        assert eos is not None and tokenizer.get_vocab_size() <= 65536
        # Reuse a local Arrow snapshot read-only; otherwise use the Hub loader.
        import datasets.config
        cache = Path(datasets.config.HF_DATASETS_CACHE) / 'roneneldan___tiny_stories'
        snapshots = sorted(cache.glob('default/*/*/tiny_stories-validation.arrow'))
        if snapshots:
            folder = snapshots[-1].parent
            ds = {s: concatenate_datasets([Dataset.from_file(str(f)) for f in
                       sorted(folder.glob(f'tiny_stories-{s}*.arrow'))])
                  for s in ('train', 'validation')}
        else:
            ds = load_dataset('roneneldan/TinyStories')
        seen = set()
        # Stage under data so the published cache inherits the project's Windows ACL.
        folder = parent / f'.{key}-{uuid.uuid4().hex}.building'
        folder.mkdir()
        try:
            counts = {}
            for split in ('train', 'validation', 'test'):
                source = ds['train' if split == 'train' else 'validation']
                limit = TRAIN_STORIES if split == 'train' else HELDOUT_STORIES
                count = 0
                with (folder / f'{split}.bin').open('wb') as stream:
                    for start in range(0, len(source), 512):
                        stories = []
                        for i, story in enumerate(source[start:start + 512]['text'], start):
                            if split == 'train' and i >= limit:
                                break
                            fingerprint = hashlib.sha256(' '.join(story.split()).encode()).digest()
                            if fingerprint in seen:
                                continue
                            seen.add(fingerprint)
                            stories.append(story)
                            count += 1
                            if count == limit:
                                break
                        for enc in tokenizer.encode_batch(stories):
                            stream.write(np.asarray(enc.ids + [eos], dtype='<u2').tobytes())
                        if count == limit or (split == 'train' and start + 512 >= limit):
                            break
                if split != 'train' and count != limit:
                    raise ValueError('Insufficient distinct held-out stories')
                counts[split] = count
            meta = dict(stories=counts, tokenizer=digest(VOCAB),
                        source={s: ds[s]._fingerprint for s in ds},
                        hashes={s: digest(folder / f'{s}.bin') for s in counts})
            (folder / 'manifest.json').write_text(json.dumps(meta, indent=2))
            folder.rename(target)
        except BaseException:
            shutil.rmtree(folder)
            raise
    meta = json.loads((target / 'manifest.json').read_text())
    for split, expected in meta['hashes'].items():
        if digest(target / f'{split}.bin') != expected:
            raise ValueError(f'Damaged token cache: {split}')
    return {s: np.memmap(target / f'{s}.bin', mode='r', dtype='<u2') for s in meta['hashes']}, meta


def save_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def batch(tokens, starts, device):
    window = tokens[starts[:, None] + np.arange(CONTEXT + 1)]
    ids = torch.from_numpy(window.astype(np.int64)).to(device)
    return ids[:, :-1], ids[:, 1:]


def scores(model, x, y, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.reshape(-1))
    return loss, (logits.detach().argmax(-1) == y).float().mean()


@torch.no_grad()
def evaluate(model, tokens, micro, device, quick):
    model.eval()
    # Disjoint target tokens; every scale and seed sees the same examples.
    starts = np.arange(0, len(tokens) - CONTEXT, CONTEXT)
    if quick:
        starts = starts[:32]
    total = np.zeros(2)
    for offset in range(0, len(starts), micro):
        ix = starts[offset:offset + micro]
        loss, acc = scores(model, *batch(tokens, ix, device), device)
        total += np.array([loss.item(), acc.item()]) * len(ix)
    model.train()
    return total / len(starts)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def train(scale, variant, seed, tokens, manifest, mode, root, device, init='matched'):
    cfg = SCALES[scale]
    quick = mode != 'train'
    steps = 8 if quick else cfg.steps
    interval = 4 if quick else cfg.eval_every
    vocab = Tokenizer.from_file(str(VOCAB)).get_vocab_size()
    path = root / mode / scale / variant / f'seed_{seed}'
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Transformer(vocab, cfg.width, cfg.layers, cfg.heads, CONTEXT, variant)
    if init == 'round43':
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(module.weight, std=.02)
                if getattr(module, 'bias', None) is not None:
                    torch.nn.init.zeros_(module.bias)
    initial_hash = hashlib.sha256()
    for p in model.parameters():
        initial_hash.update(p.detach().numpy().tobytes())
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=device.type == 'cuda')
    config = dict(scale=scale, variant=variant, seed=seed, dimensions=asdict(cfg), steps=steps,
                  interval=interval, context=CONTEXT, batch=BATCH, lr=LR, mode=mode,
                  parameters=params, initial_weights=initial_hash.hexdigest(), data=manifest,
                  code=[digest(Path(__file__)), digest(Path(__file__).with_name('Model.py'))],
                  torch=str(torch.__version__), device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                  precision='bf16' if device.type == 'cuda' else 'fp32')
    if init == 'round43':
        config['initialization'] = init
    config_file = path / 'config.json'
    if variant in ('xsa', 'xsa_nsr'):
        for reference in ('baseline', 'nsr', 'xsa'):
            other = path.parents[1] / reference / path.name / 'config.json'
            if other.exists():
                expected = dict(config, variant=reference)
                if comparable_config(json.loads(other.read_text())) != comparable_config(expected):
                    raise ValueError(f'Unmatched XSA comparison settings: {other}')
    if config_file.exists():
        if comparable_config(json.loads(config_file.read_text())) != comparable_config(config):
            raise ValueError(f'Existing run has different settings in {path}. Choose another --output.')
    else:
        config_file.write_text(json.dumps(config, indent=2))
    if (path / 'final.csv').exists():
        print(f'Already finished {path}', flush=True)
        return
    checkpoint = path / 'checkpoint.pt'
    history, betas = [], []
    start, elapsed, training, peak = 0, 0., 0., 0.
    steady_time, steady_steps = 0., 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history, betas = state['history'], state['betas']
        start, elapsed, training, peak, steady_time, steady_steps = state['progress']
        del state
    # A zero learning rate primes AdamW too; discard its temporary moments.
    warm_opt = torch.optim.AdamW(model.parameters(), lr=0., fused=device.type == 'cuda')
    warm_ix = np.arange(cfg.microbatch)
    for _ in range(2):
        warm_loss, _ = scores(model, *batch(tokens['train'], warm_ix, device), device)
        warm_loss.backward()
        warm_opt.step()
        opt.zero_grad(set_to_none=True)
    del warm_opt, warm_loss
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    synchronize(device)
    origin = time.perf_counter() - elapsed
    if not history:
        val, acc = evaluate(model, tokens['validation'], cfg.microbatch, device, quick)
        history.append(dict(step=0, tokens=0, wall_s=time.perf_counter()-origin, train_s=0,
                            train_loss=None, train_acc=None, val_loss=val, val_acc=acc))
        betas.extend(dict(step=0, layer=i, beta=b) for i,b in enumerate(negative_identity(model), 1))
    losses = torch.zeros(2, device=device)
    count = 0
    for step in range(start + 1, steps + 1):
        synchronize(device)
        tick = time.perf_counter()
        # Counter-based sampling makes restart and order independent of evaluation.
        rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
        ix = rng.integers(len(tokens['train']) - CONTEXT, size=BATCH)
        warmup = max(1, steps // 20)
        factor = min(step / warmup, 1.) if step <= warmup else (
            .1 + .45 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))))
        opt.param_groups[0]['lr'] = LR * factor
        opt.zero_grad(set_to_none=True)
        for offset in range(0, BATCH, cfg.microbatch):
            indices = ix[offset:offset + cfg.microbatch]
            loss, acc = scores(model, *batch(tokens['train'], indices, device), device)
            weight = len(indices) / BATCH
            (loss * weight).backward()
            losses += torch.stack([loss.detach(), acc]) * weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        synchronize(device)
        duration = time.perf_counter() - tick
        training += duration
        if step > start + 2:
            steady_time += duration
            steady_steps += 1
        count += 1
        if step % interval and step != steps:
            continue
        train_loss, train_acc = (losses / count).tolist()
        losses.zero_()
        count = 0
        val, acc = evaluate(model, tokens['validation'], cfg.microbatch, device, quick)
        betas.extend(dict(step=step, layer=i, beta=b) for i,b in enumerate(negative_identity(model), 1))
        if device.type == 'cuda':
            peak = max(peak, torch.cuda.max_memory_allocated()/2**20)
        elapsed = time.perf_counter() - origin
        history.append(dict(step=step, tokens=step*BATCH*CONTEXT, wall_s=elapsed, train_s=training,
                            train_loss=train_loss, train_acc=train_acc, val_loss=val, val_acc=acc))
        # Atomic checkpoint owns the histories; CSVs can be regenerated after interruption.
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history, betas=betas,
                     progress=(step, elapsed, training, peak, steady_time, steady_steps))
        torch.save(state, checkpoint.with_suffix('.tmp'))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        save_csv(path / 'history.csv', history)
        save_csv(path / 'beta.csv', betas)
        print(f'{scale} {variant} seed {seed} step {step}/{steps} val {val:.4f}', flush=True)
    save_csv(path / 'history.csv', history)
    save_csv(path / 'beta.csv', betas)
    wall = time.perf_counter() - origin
    test, accuracy = evaluate(model, tokens['test'], cfg.microbatch, device, quick)
    n = steps * BATCH * CONTEXT
    # Dense MAC = 2 FLOPs; factor 3 for forward + backward, causal attention triangle.
    dense = params - vocab * cfg.width - sum(p.numel() for name,p in model.named_parameters()
                                              if 'bias' in name or 'norm' in name and 'weight' in name)
    nsr_cost = 3*cfg.width if variant in ('nsr', 'xsa_nsr') else 0
    # Approximate XSA vector arithmetic: seven forward FLOPs per channel for
    # normalization and projection, with the same 3x training convention as dense MACs.
    xsa_cost = 21*cfg.width*cfg.layers if variant in ('xsa', 'xsa_nsr') else 0
    flops = n * (6*dense + 6*(CONTEXT+1)*cfg.width*cfg.layers + nsr_cost + xsa_cost)
    save_csv(path / 'final.csv', [dict(scale=scale, variant=variant, seed=seed, parameters=params,
             tokens=n, test_loss=test, test_ppl=math.exp(test), test_acc=accuracy,
             val_loss=history[-1]['val_loss'], wall_s=wall, train_s=training,
             mean_step_s=training/steps, steady_step_s=steady_time/steady_steps if steady_steps else None,
             tokens_s=steady_steps*BATCH*CONTEXT/steady_time if steady_time else None,
             peak_mib=peak, estimated_flops=flops)])


def run_one(scale, variant, seed, mode, output, init='matched'):
    # A fresh process gives each run its own CUDA context and allocator peaks.
    directory = output / mode / scale / variant / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / '.run.lock'), timeout=0):
        with FileLock(str(ROOT / '.data.lock')):
            tokens, manifest = prepare()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('This CUDA experiment requires BF16 support.')
        train(scale, variant, seed, tokens, manifest, mode, output, device, init)


def main():
    parser = argparse.ArgumentParser(description='Paired TinyStories NSR experiments')
    parser.add_argument('--mode', choices=['verify', 'benchmark', 'train'], default='train')
    parser.add_argument('--scale', nargs='+', choices=SCALES, default=list(SCALES))
    parser.add_argument('--variant', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--seed', type=int, nargs='+')
    parser.add_argument('--init', choices=['matched', 'round43'], default='matched')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    for scale in sorted(set(args.scale), key=list(SCALES).index):
        for i, seed in enumerate(args.seed or (SEEDS if args.mode == 'train' else SEEDS[:1])):
            variants = args.variant if i % 2 == 0 else args.variant[::-1]
            for variant in variants:
                child = multiprocessing.get_context('spawn').Process(
                    target=run_one, args=(scale, variant, seed, args.mode, args.output, args.init))
                child.start()
                child.join()
                if child.exitcode:
                    raise SystemExit(child.exitcode)


if __name__ == '__main__':
    main()
