"""Regenerate report assets from saved metrics; no training or evaluation.

Run from any directory: python src/BuildReport.py
Then compile src/report.tex with LaTeX (for example, tectonic -o . src/report.tex).
"""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'src' / 'report_assets'
REFERENCE = ROOT / 'results' / 'report_reference'
SEEDS = [5, 12, 23, 42, 71]
NAMES = ['baseline', 'mahalanobis', 'pre-softmax-mahalanobis',
         'xsa', 'xsa-mahalanobis', 'mahalanobis-xsa']
LABELS = ['Baseline', 'M', 'Pre-M', 'XSA (prior)', r'XSA $\to$ M', r'M $\to$ XSA']
COLORS = ['#555555', '#c08732', '#a6a6a6', '#2471a3', '#218c70', '#7d5a9e']
inputs = {}


def read(path):
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(data).hexdigest()
    run = json.loads(data)
    assert run['status'] == 'completed'
    assert run['summary']['completed_steps'] == 5000
    return run


def paired(a, b):
    delta = [a[s]['summary']['final_val_loss'] - b[s]['summary']['final_val_loss'] for s in SEEDS]
    mean = st.mean(delta)
    # Student t(4), 97.5th percentile; descriptive, unadjusted interval.
    half = 2.7764451051977987 * st.stdev(delta) / math.sqrt(len(delta))
    return dict(mean=mean, low=mean-half, high=mean+half,
                wins=sum(d < 0 for d in delta), deltas=delta)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    groups = {name: {s: read(ROOT / 'results' / name / f'seed_{s}' / 'metrics.json')
                     for s in SEEDS} for name in NAMES if name != 'xsa'}
    groups['xsa'] = {s: read(REFERENCE / 'xsa-lam=1' / f'seed_{s}' / 'metrics.json') for s in SEEDS}
    old_baseline = {s: read(REFERENCE / 'xsa-lam=0' / f'seed_{s}' / 'metrics.json') for s in SEEDS}
    fields = ['d', 'layers', 'heads', 'context', 'vocab_size', 'parameters', 'batch_size',
              'steps', 'learning_rate', 'weight_decay', 'gradient_clip', 'amp', 'eval_interval',
              'eval_batches', 'dataset', 'train_split', 'val_split', 'train_tokens', 'val_tokens',
              'torch_version', 'device_name']
    for group in [*groups.values(), old_baseline]:
        for s, run in group.items():
            assert run['config']['seed'] == s
            for field in fields:
                assert run['config'][field] == groups['baseline'][s]['config'][field], field
    assert hashlib.sha256((REFERENCE / 'tokenizer.json').read_bytes()).digest() == hashlib.sha256((ROOT / 'src/vocab.json').read_bytes()).digest()
    assert all(r['config']['lam'] == 1 for r in groups['xsa'].values())
    assert all(r['config']['alpha'] == 0.1 for n, g in groups.items() if n != 'xsa' for r in g.values())

    stats = {}
    table = []
    for name, label in zip(NAMES, LABELS):
        runs = groups[name]
        summary = {field: dict(mean=st.mean(r['summary'][field] for r in runs.values()),
                               sd=st.stdev(r['summary'][field] for r in runs.values()))
                   for field in ['final_val_loss', 'final_val_accuracy', 'final_val_perplexity',
                                 'training_seconds', 'training_tokens_per_second']}
        stats[name] = summary
        loss = summary['final_val_loss']; acc = summary['final_val_accuracy']['mean']*100
        seconds = summary['training_seconds']['mean']
        table.append(f"{label} & ${loss['mean']:.5f} \\pm {loss['sd']:.5f}$ & {acc:.3f} & {seconds:.1f} \\\\")
    header = (r'\begin{tabular}{@{}lrrr@{}}' + '\n' + r'\toprule' + '\n'
              + r'Variant & Loss (mean $\pm$ SD) & Acc. (\%) & Train (s)\\' + '\n'
              + r'\midrule' + '\n')
    (ASSETS / 'results_table.tex').write_text(header + '\n'.join(table)
        + '\n' + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n', encoding='utf-8')

    comparisons = {f'{n}_vs_baseline': paired(groups[n], groups['baseline']) for n in NAMES if n != 'baseline'}
    comparisons.update({f'{n}_vs_xsa': paired(groups[n], groups['xsa']) for n in NAMES[-2:]})
    comparisons['current_vs_prior_baseline'] = paired(groups['baseline'], old_baseline)
    comparisons['order_difference'] = paired(groups['xsa-mahalanobis'], groups['mahalanobis-xsa'])
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.35, 1.85), layout='constrained')
    for i, s in enumerate(SEEDS):
        ds = [comparisons[n+'_vs_xsa']['deltas'][i] for n in NAMES[-2:]]
        ax.plot([0, 1], ds, 'o-', lw=.8, ms=3, label=f'Seed {s}')
    ax.axhline(0, color='black', lw=.7, ls='--')
    ax.set_xticks([0, 1], LABELS[-2:]); ax.set_ylabel('Loss difference vs. prior XSA')
    ax.grid(axis='y', alpha=.2); ax.legend(ncol=3, fontsize=6, loc='lower left')
    fig.savefig(ASSETS / 'paired_loss.pdf'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.35, 2.05), layout='constrained')
    for name, label, color in zip(NAMES, LABELS, COLORS):
        histories = [{h['step']: h['val_loss'] for h in groups[name][s]['history']} for s in SEEDS]
        steps = sorted(set.intersection(*(set(h) for h in histories)))
        ax.plot(steps, [st.mean(h[t] for h in histories) for t in steps],
                label=label, color=color, lw=1.1, ls='--' if name == 'xsa' else '-')
    ax.set_xlim(2500, 5000); ax.set_ylim(2.30, 2.75)
    ax.set_xlabel('Training step'); ax.set_ylabel('Mean validation loss')
    ax.grid(alpha=.2); ax.legend(fontsize=6, ncol=2)
    fig.savefig(ASSETS / 'learning_curves.pdf'); plt.close(fig)

    output = ROOT / 'results' / 'analysis' / 'report_statistics.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(seeds=SEEDS, summaries=stats, paired=comparisons,
        reference_commit=json.loads((REFERENCE/'manifest.json').read_text())['commit'],
        input_sha256=inputs), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(comparisons, indent=2))
    print('Report tables, figures and statistics regenerated; no model runs performed.')


if __name__ == '__main__':
    main()
