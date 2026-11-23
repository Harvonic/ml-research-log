import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def run_directory(results_dir, variant, seed):
    return Path(results_dir) / variant / f'seed_{seed}'


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_metrics(config):
    return {
        'status': 'running',
        'config': config,
        'summary': {},
        'history': [],
    }


@torch.no_grad()
def evaluate(model, tokens, seed, get_batch, forward_loss, batches, microbatch_size):
    # Use the same fixed validation windows at every checkpoint and across variants.
    generator = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    total_tokens = 0
    try:
        for _ in range(batches):
            x, y = get_batch(tokens, generator)
            for start in range(0, x.size(0), microbatch_size):
                mx = x[start:start + microbatch_size]
                my = y[start:start + microbatch_size]
                logits, loss = forward_loss(model, mx, my)
                total_loss += loss.item() * my.numel()
                correct += (logits.argmax(dim=-1) == my).sum().item()
                total_tokens += my.numel()
    finally:
        model.train(was_training)
    return total_loss / total_tokens, correct / total_tokens


def record_evaluation(metrics, step, train_loss, val_loss, val_accuracy,
                      elapsed_seconds, training_seconds, interval_seconds,
                      interval_steps, batch_size, context, peak_memory_mb):
    if not all(math.isfinite(x) for x in (train_loss, val_loss, val_accuracy)):
        raise RuntimeError(f'Non-finite metric at step {step}.')

    history = metrics['history']
    best = min(history, key=lambda x: x['val_loss']) if history else None
    best_loss = min(val_loss, best['val_loss']) if best else val_loss
    best_step = step if best is None or val_loss < best['val_loss'] else best['step']
    tokens_seen = step * batch_size * context

    record = {
        'step': step,
        'train_loss': round(train_loss, 6),
        'val_loss': round(val_loss, 6),
        'val_accuracy': round(val_accuracy, 6),
        'val_perplexity': round(math.exp(val_loss), 4) if val_loss < 50 else None,
        'elapsed_seconds': round(elapsed_seconds, 3),
        'training_seconds': round(training_seconds, 3),
        'training_tokens_per_second': round(interval_steps * batch_size * context / max(interval_seconds, 1e-9), 2),
        'tokens_seen': tokens_seen,
        'peak_gpu_memory_mb': round(peak_memory_mb, 2) if peak_memory_mb is not None else None,
    }
    history.append(record)
    metrics['summary'] = {
        'completed_steps': step,
        'final_train_loss': record['train_loss'],
        'final_val_loss': record['val_loss'],
        'best_val_loss': round(best_loss, 6),
        'best_step': best_step,
        'final_val_accuracy': record['val_accuracy'],
        'final_val_perplexity': record['val_perplexity'],
        'elapsed_seconds': record['elapsed_seconds'],
        'training_seconds': record['training_seconds'],
        'training_tokens_per_second': round(tokens_seen / max(training_seconds, 1e-9), 2),
        'tokens_seen': tokens_seen,
        'peak_gpu_memory_mb': record['peak_gpu_memory_mb'],
    }
    return record


def plot_run(metrics, run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    history = metrics['history']
    if not history:
        return

    steps = [r['step'] for r in history]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, [r['train_loss'] for r in history], label='Train loss')
    plt.plot(steps, [r['val_loss'] for r in history], label='Validation loss')
    plt.xlabel('Optimizer step')
    plt.ylabel('Cross-entropy loss')
    plt.title(f"{metrics['config']['variant']} | Seed {metrics['config']['seed']}")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(run_dir / 'loss.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(steps, [100 * r['val_accuracy'] for r in history])
    plt.xlabel('Optimizer step')
    plt.ylabel('Validation token accuracy (%)')
    plt.ylim(0, 100)
    plt.title(f"{metrics['config']['variant']} | Seed {metrics['config']['seed']}")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(run_dir / 'accuracy.png', dpi=150)
    plt.close()


def save_run(metrics, run_dir):
    run_dir = Path(run_dir)
    write_json(run_dir / 'metrics.json', metrics)
    write_csv(run_dir / 'history.csv', metrics['history'])
    plot_run(metrics, run_dir)


def save_comparison(runs, results_dir):
    comparison_dir = Path(results_dir) / 'comparison'
    comparison_dir.mkdir(parents=True, exist_ok=True)
    completed = [r for r in runs if r['status'] == 'completed']
    if not completed:
        return

    rows = []
    by_variant = defaultdict(list)
    for run in completed:
        cfg = run['config']
        row = {'variant': cfg['variant'], 'seed': cfg['seed'], **run['summary']}
        rows.append(row)
        by_variant[cfg['variant']].append(run)
    write_csv(comparison_dir / 'per_seed.csv', rows)

    summaries = []
    for variant, group in by_variant.items():
        summary = {'variant': variant, 'completed_seeds': len(group)}
        for field in ('final_val_loss', 'best_val_loss', 'final_val_accuracy',
                      'final_val_perplexity', 'training_tokens_per_second',
                      'training_seconds', 'elapsed_seconds', 'peak_gpu_memory_mb'):
            values = [r['summary'][field] for r in group if r['summary'].get(field) is not None]
            summary[f'mean_{field}'] = round(statistics.mean(values), 6) if values else None
            summary[f'std_{field}'] = round(statistics.stdev(values), 6) if len(values) > 1 else 0 if values else None
        summaries.append(summary)
    write_csv(comparison_dir / 'per_variant.csv', summaries)

    for key, ylabel, filename, factor in (
        ('val_loss', 'Validation cross-entropy', 'validation_loss.png', 1),
        ('val_accuracy', 'Validation token accuracy (%)', 'validation_accuracy.png', 100),
    ):
        plt.figure(figsize=(10, 6))
        for variant, group in by_variant.items():
            step_values = defaultdict(list)
            for run in group:
                for record in run['history']:
                    step_values[record['step']].append(factor * record[key])
            steps = sorted(step_values)
            means = [statistics.mean(step_values[s]) for s in steps]
            plt.plot(steps, means, label=f'{variant} (n={len(group)})')
            if len(group) > 1:
                stds = [statistics.stdev(step_values[s]) if len(step_values[s]) > 1 else 0 for s in steps]
                plt.fill_between(steps, [m - s for m, s in zip(means, stds)],
                                 [m + s for m, s in zip(means, stds)], alpha=0.12)
        plt.xlabel('Optimizer step')
        plt.ylabel(ylabel)
        plt.title('TinyStories: attention variants')
        if key == 'val_accuracy':
            plt.ylim(0, 100)
        plt.grid(alpha=0.2)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(comparison_dir / filename, dpi=150)
        plt.close()

    for field, ylabel, filename, factor in (
        ('final_val_loss', 'Final validation cross-entropy', 'final_loss.png', 1),
        ('final_val_accuracy', 'Final validation token accuracy (%)', 'final_accuracy.png', 100),
        ('training_tokens_per_second', 'Training tokens per second', 'training_speed.png', 1),
    ):
        names = list(by_variant)
        means = [statistics.mean(r['summary'][field] * factor for r in by_variant[name]) for name in names]
        plt.figure(figsize=(10, max(4, len(names) * 0.6)))
        plt.barh(names, means)
        plt.xlabel(ylabel)
        plt.title('Mean across completed seeds')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(comparison_dir / filename, dpi=150)
        plt.close()
