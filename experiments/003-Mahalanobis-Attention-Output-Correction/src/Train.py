import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from Model import Transformer, VARIANTS, ALPHA
from Results import create_metrics, evaluate, record_evaluation, run_directory, save_comparison, save_run, write_json


SEEDS = [5, 12, 23, 42, 71]

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
D = 192
LAYERS = 4
HEADS = 4
CONTEXT = 256
BATCH_SIZE = 32
MICROBATCH_SIZE = 32
FULL_COV_MICROBATCH_SIZE = 1
STEPS = 5000
LR = 3e-4
EVAL_INTERVAL = 250
EVAL_BATCHES = 20

DATASET = 'roneneldan/TinyStories'
TRAIN_SPLIT = 'train[:100000]'
VAL_SPLIT = 'validation[:2000]'
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / 'results'
TOKENIZER_PATH = ROOT / 'src' / 'vocab.json'


def artifact_hashes():
    paths = [ROOT / 'src' / name for name in ('Model.py', 'Train.py', 'Results.py')]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [*paths, TOKENIZER_PATH]}


def load_tokens():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    eos_id = tokenizer.token_to_id('[EOS]')
    if eos_id is None:
        raise ValueError('The tokenizer must contain [EOS].')

    def tokenize(split):
        tokens = []
        for example in load_dataset(DATASET, split=split):
            tokens.extend(tokenizer.encode(example['text']).ids)
            tokens.append(eos_id)
        return torch.tensor(tokens, dtype=torch.long)

    print('Loading and tokenizing TinyStories once for the entire sweep...')
    train_tokens = tokenize(TRAIN_SPLIT)
    val_tokens = tokenize(VAL_SPLIT)
    print(f'Train tokens: {len(train_tokens):,} | Val tokens: {len(val_tokens):,}')
    return train_tokens, val_tokens, tokenizer.get_vocab_size()


def get_batch(tokens, generator):
    ix = torch.randint(0, len(tokens) - CONTEXT, (BATCH_SIZE,), generator=generator)
    positions = ix[:, None] + torch.arange(CONTEXT)
    return tokens[positions].to(DEVICE), tokens[positions + 1].to(DEVICE)


def forward_loss(model, x, y):
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=DEVICE == 'cuda'):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    return logits, loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(seed)


def synchronize():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


def train_run(variant, seed, train_tokens, val_tokens, vocab_size):
    set_seed(seed)
    train_generator = torch.Generator().manual_seed(seed)
    run_dir = run_directory(RESULTS_DIR, variant, seed)
    run_dir.mkdir(parents=True, exist_ok=False)

    model = Transformer(vocab_size=vocab_size, d=D, layers=LAYERS, heads=HEADS,
                        context=CONTEXT, variant=variant, alpha=ALPHA).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    microbatch_size = FULL_COV_MICROBATCH_SIZE if variant == 'full-covariance-mahalanobis' else MICROBATCH_SIZE

    config = {
        'artifact_hashes': artifact_hashes(),
        'variant': variant, 'alpha': ALPHA, 'seed': seed, 'device': DEVICE,
        'device_name': torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu',
        'torch_version': str(torch.__version__),
        'd': D, 'layers': LAYERS, 'heads': HEADS, 'context': CONTEXT,
        'vocab_size': vocab_size, 'parameters': sum(p.numel() for p in model.parameters()),
        'batch_size': BATCH_SIZE, 'microbatch_size': microbatch_size, 'steps': STEPS,
        'learning_rate': LR, 'weight_decay': 0.01, 'gradient_clip': 1.0,
        'amp': DEVICE == 'cuda', 'eval_interval': EVAL_INTERVAL, 'eval_batches': EVAL_BATCHES,
        'dataset': DATASET, 'train_split': TRAIN_SPLIT, 'val_split': VAL_SPLIT,
        'train_tokens': len(train_tokens), 'val_tokens': len(val_tokens),
    }
    metrics = create_metrics(config)
    write_json(run_dir / 'metrics.json', metrics)
    print(f"{variant} | Seed {seed} | Parameters: {config['parameters']:,} | Microbatch: {microbatch_size}")

    model.train()
    synchronize()
    started = time.perf_counter()
    interval_started = started
    training_seconds = 0.0
    interval_loss = 0.0
    interval_steps = 0
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    for step in range(1, STEPS + 1):
        x, y = get_batch(train_tokens, train_generator)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for start in range(0, BATCH_SIZE, microbatch_size):
            mx = x[start:start + microbatch_size]
            my = y[start:start + microbatch_size]
            _, loss = forward_loss(model, mx, my)
            fraction = mx.size(0) / BATCH_SIZE
            scaler.scale(loss * fraction).backward()
            total_loss += loss.detach().float().item() * fraction

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        interval_loss += total_loss
        interval_steps += 1

        if step % EVAL_INTERVAL != 0 and step != STEPS:
            continue

        synchronize()
        interval_seconds = time.perf_counter() - interval_started
        training_seconds += interval_seconds
        val_loss, val_accuracy = evaluate(model, val_tokens, seed, get_batch, forward_loss, EVAL_BATCHES, microbatch_size)
        synchronize()
        elapsed_seconds = time.perf_counter() - started
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2 if DEVICE == 'cuda' else None
        record = record_evaluation(
            metrics, step, interval_loss / interval_steps, val_loss, val_accuracy,
            elapsed_seconds, training_seconds, interval_seconds, interval_steps,
            BATCH_SIZE, CONTEXT, peak_memory,
        )
        write_json(run_dir / 'metrics.json', metrics)
        print(
            f"  Step {step:5d}/{STEPS} | Train: {record['train_loss']:.4f} | "
            f"Val: {val_loss:.4f} | Accuracy: {val_accuracy:.2%} | "
            f"TPS: {record['training_tokens_per_second']:,.0f}"
        )
        interval_loss, interval_steps = 0.0, 0
        synchronize()
        interval_started = time.perf_counter()

    torch.save(model.state_dict(), run_dir / 'model.pt')
    metrics['status'] = 'completed'
    metrics['summary']['elapsed_seconds'] = round(time.perf_counter() - started, 3)
    save_run(metrics, run_dir)
    return metrics


def main():
    if not VARIANTS or not SEEDS:
        raise ValueError('VARIANTS and SEEDS must not be empty.')
    if len(set(VARIANTS)) != len(VARIANTS) or len(set(SEEDS)) != len(SEEDS):
        raise ValueError('VARIANTS and SEEDS must not contain duplicates.')
    if 'baseline' not in VARIANTS:
        raise ValueError("Add 'baseline' to VARIANTS in Model.py before running.")
    if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in SEEDS):
        raise ValueError('Seeds must be integers between 0 and 2**32 - 1.')
    if not isinstance(ALPHA, (int, float)) or not math.isfinite(ALPHA):
        raise ValueError('ALPHA must be finite.')
    if min(STEPS, BATCH_SIZE, CONTEXT, EVAL_INTERVAL, EVAL_BATCHES, MICROBATCH_SIZE, FULL_COV_MICROBATCH_SIZE) < 1:
        raise ValueError('Training settings must be positive.')
    if CONTEXT > 0 and (D % HEADS != 0 or (D // HEADS) % 2 != 0):
        raise ValueError('The model dimension per head must be even for RoPE.')

    # Completed runs can be reused; never silently overwrite partial runs.
    current_hashes = artifact_hashes()
    runs = []
    pending = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = run_directory(RESULTS_DIR, variant, seed)
            if not run_dir.exists():
                pending.append((variant, seed))
                continue
            path = run_dir / 'metrics.json'
            if not path.exists():
                raise FileExistsError(f'Existing directory without metrics: {run_dir}')
            with path.open(encoding='utf-8') as f:
                old = json.load(f)
            if old.get('status') != 'completed':
                raise FileExistsError(f'Incomplete run: {run_dir}. Remove it before restarting that seed.')
            cfg = old['config']
            if cfg.get('artifact_hashes') != current_hashes:
                raise ValueError(f'Existing run has different or unverified code/tokenizer: {run_dir}')
            checks = {'variant': variant, 'seed': seed, 'alpha': ALPHA, 'd': D,
                      'layers': LAYERS, 'heads': HEADS, 'context': CONTEXT,
                      'batch_size': BATCH_SIZE, 'steps': STEPS, 'learning_rate': LR,
                      'eval_batches': EVAL_BATCHES, 'eval_interval': EVAL_INTERVAL,
                      'dataset': DATASET, 'train_split': TRAIN_SPLIT, 'val_split': VAL_SPLIT}
            if any(cfg.get(key) != value for key, value in checks.items()):
                raise ValueError(f'Existing run uses different settings: {run_dir}')
            runs.append(old)
            print(f'Skipping completed run: {variant} | Seed {seed}')

    if not pending:
        save_comparison(runs, RESULTS_DIR)
        print('All runs already completed.')
        return

    train_tokens, val_tokens, vocab_size = load_tokens()
    if min(len(train_tokens), len(val_tokens)) <= CONTEXT:
        raise ValueError('Both token streams must be longer than CONTEXT.')

    total = len(VARIANTS) * len(SEEDS)
    for variant, seed in pending:
        print(f'\nRun {len(runs) + 1}/{total}')
        runs.append(train_run(variant, seed, train_tokens, val_tokens, vocab_size))
        save_comparison(runs, RESULTS_DIR)
    print(f'\nCompleted {total} runs. Results: {RESULTS_DIR}')


if __name__ == '__main__':
    main()
