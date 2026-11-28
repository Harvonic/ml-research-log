import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from RunProtocol import comparable_config


ROOT = Path(__file__).resolve().parents[1] / 'results'
COLORS = {'baseline': '#396994', 'nsr': '#c35532', 'xsa': '#378354', 'xsa_nsr': '#8051a1'}
ROUND43 = ('round43', 'round43_no_bias')
COLORS.update(round43='#007f86', round43_no_bias='#ab7621')
COLORS.update(round60='#785426', round60_no_hidden_norm='#607738',
              round60_baseline='#547e90', round60_nsr='#ac4965')
THRESHOLDS = (6., 5., 4., 3.5, 3., 2.5)
SCALE_ORDER = ['1M', '10M', '30M', '200M']


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def curves(data, ax, x, y, variant):
    groups = [s.dropna(subset=[y]) for _, s in data.groupby('seed')]
    left = max(s[x].min() for s in groups)
    right = min(s[x].max() for s in groups)
    if left > right:
        return
    grid = np.unique(np.concatenate([s[x] for s in groups]))
    grid = grid[(grid >= left) & (grid <= right)]
    values = np.array([np.interp(grid, s[x], s[y]) for s in groups])
    mean = values.mean(axis=0)
    ax.plot(grid, mean, color=COLORS[variant], label=f'{variant} (n={len(groups)})', marker='.' if len(grid)<5 else None)
    if len(groups) > 1:
        sd = values.std(axis=0, ddof=1)
        ax.fill_between(grid, mean-sd, mean+sd, color=COLORS[variant], alpha=.17)


def plots(scale, summary, history, beta, folder):
    folder.mkdir(parents=True, exist_ok=True)
    variants = [v for v in COLORS if v in set(summary.variant)]
    positions = range(len(variants))
    for x, label in [('tokens', 'Training tokens'), ('wall_s', 'Elapsed wall time (s)')]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, title in zip(axes, ['train_loss','val_loss'], ['Training', 'Validation']):
            for v, group in history.groupby('variant'):
                curves(group, ax, x, metric, v)
            ax.set(xlabel=label, ylabel='Cross entropy (nats/token)', title=f'{scale} · {title}')
            ax.legend()
        save(fig, folder / f'loss_vs_{x}.png')
    for name, metrics in [('test', [('test_loss','Test loss'), ('test_ppl','Test perplexity'), ('test_acc','Next-token accuracy')]),
                          ('hardware',[('tokens_s','Steady tokens/s'), ('peak_mib','Peak allocated MiB')])]:
        fig, axes = plt.subplots(1, len(metrics), figsize=(4*len(metrics), 4))
        for ax, (metric, label) in zip(axes, metrics):
            wide = summary.pivot(index='seed', columns='variant', values=metric).reindex(columns=variants)
            for seed, row in wide.iterrows():
                ax.plot(positions, row, color='0.75', zorder=1)
                for j, v in enumerate(variants):
                    if pd.notna(row[v]):
                        ax.scatter(j, row[v], color=COLORS[v], zorder=2)
                        ax.annotate(str(seed), (j,row[v]), xytext=(4,2), textcoords='offset points', fontsize=7)
            ax.set(xticks=positions, xticklabels=variants, xlim=(-.35,len(variants)-.65), title=label)
        fig.suptitle(f'{scale} · individual seeds')
        save(fig, folder / f'{name}_by_seed.png')
    diagnostic = beta.variant.map(dict.fromkeys(ROUND43, 'quadratic_weight_trace')).fillna('beta')
    diagnostic[beta.variant.isin(('round60', 'round60_no_hidden_norm'))] = 'sgelu_weight_trace'
    for prefix, group in beta.groupby(diagnostic):
        label = 'Learned FFN coefficient ' + chr(946) if prefix == 'beta' else 'FFN weight trace / (2d)'
        diagnostic_plots(scale, group, folder, label, prefix)


def diagnostic_plots(scale, beta, folder, label, prefix):
    variants = [v for v in COLORS if v in set(beta.variant)]
    fig, axes = plt.subplots(1, len(variants), figsize=(5*len(variants),4), sharey=True, squeeze=False)
    for ax,v in zip(axes[0], variants):
        b = beta[beta.variant == v]
        for layer, g in b.groupby('layer'):
            means = g.groupby('step')[['tokens','beta']].mean()
            ax.plot(means.tokens, means.beta, label=str(layer))
        ax.axhline(0, lw=.6, color='grey')
        ax.set(title=v, xlabel='Training tokens', ylabel=label)
        if len(b):
            ax.legend(title='Layer', ncol=2, fontsize=7)
    save(fig, folder/f'{prefix}_vs_tokens.png')
    fig, ax = plt.subplots(figsize=(6,4))
    for v,g in beta.groupby('variant'):
        for step,style in [(0,'--'),(g.step.max(),'-')]:
            value = g[g.step == step].groupby('layer').beta.mean()
            ax.plot(value.index, value, style, marker='o', color=COLORS[v], label=f'{v} · step {step}')
    ax.set(xlabel='Transformer layer (1-based)', ylabel=label, title=scale)
    ax.legend()
    save(fig, folder/f'{prefix}_by_layer.png')


def round43_reference_hash(cfg):
    if cfg['original_layout_initial_hash']:
        return cfg['original_layout_initial_hash']
    # Older alternate-init runs saved only the packed weight hash.
    import torch
    from tokenizers import Tokenizer
    from TrainOptimized import Transformer, VOCAB, initial_hash
    dims = cfg['dimensions']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        model = Transformer(Tokenizer.from_file(str(VOCAB)).get_vocab_size(), dims['width'],
                            dims['layers'], dims['heads'], cfg['context'], cfg['variant'],
                            init=cfg['initialization'])
    if initial_hash(model) != cfg['initial_weights']:
        raise ValueError('Cannot verify the recorded Round 43 initial weights')
    return initial_hash(model, original_layout=True)


def report(root):
    finals, histories, betas, hits = [], [], [], []
    protocols = {}
    for file in sorted(root.glob('*/*/seed_*/final.csv')):
        path = file.parent
        cfg = comparable_config(json.loads((path/'config.json').read_text()))
        scale, v, seed = (cfg[k] for k in ('scale','variant','seed'))
        optimized = v in ROUND43
        family = v if optimized or v.startswith('round60') else 'original'
        excluded = {'variant', 'seed', 'initial_weights'}
        if optimized or v.startswith('round60'):
            excluded.update(('original_layout_initial_hash', 'packed_initial_weights',
                             'backend_preflight_failures', 'backend_actual'))
        family_protocol = {k:val for k,val in cfg.items() if k not in excluded}
        # Source hashes and architecture settings must match within each family.
        checks = {(scale, family, 'protocol'): family_protocol,
                  (scale, seed, family, 'init'): cfg['initial_weights']}
        shared_keys = ('dimensions', 'steps', 'interval', 'context', 'batch', 'lr', 'mode',
                       'data', 'precision', 'device', 'torch')
        shared = {k:cfg[k] for k in shared_keys}
        shared['initialization'] = cfg.get('initialization', 'matched')
        # Reconstruct the count including the LN biases omitted by RMSNorm.
        dims = cfg['dimensions']
        shared['original_parameters'] = cfg['parameters'] + (
            dims['width'] * (2 * dims['layers'] + 1) if optimized else 0)
        checks[(scale, 'shared')] = shared
        checks[(scale, seed, 'shared_init')] = (
            round43_reference_hash(cfg) if optimized else cfg['initial_weights'])
        for key, value in checks.items():
            if protocols.setdefault(key, value) != value:
                raise ValueError(f'Incompatible runs ({key}): {path}')
        ids = dict(scale=scale, variant=v, seed=seed)
        h = pd.read_csv(path/'history.csv').assign(**ids)
        histories.append(h)
        b = pd.read_csv(path/'beta.csv').merge(h[['step','tokens']], on='step').assign(**ids)
        betas.append(b)
        finals.append(pd.read_csv(file))
        for threshold in THRESHOLDS:
            crossing = h[h.val_loss <= threshold]
            hit = crossing.iloc[0] if len(crossing) else {}
            hits.append(dict(**ids, threshold=threshold, reached=bool(len(crossing)), tokens=hit.get('tokens'),
                             wall_s=hit.get('wall_s'), train_s=hit.get('train_s')))
    if not finals:
        raise SystemExit(f'No completed runs under {root}')
    final, history, beta = map(pd.concat, (finals, histories, betas))
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    history['train_ppl'] = np.exp(history.train_loss)
    history['val_ppl'] = np.exp(history.val_loss)
    history.to_csv(out/'learning_curves.csv', index=False)
    final.to_csv(out/'runs.csv', index=False)
    pd.DataFrame(hits).to_csv(out/'validation_thresholds.csv', index=False)
    metrics = ['test_loss','test_ppl','test_acc','val_loss','tokens_s','mean_step_s','peak_mib','wall_s','estimated_flops']
    final.groupby(['scale','variant'])[metrics].agg(['count','mean','std']).to_csv(out/'variant_summary.csv')
    pairs, xsa_pairs, optimized_pairs = [], [], []
    for scale in SCALE_ORDER:
        f = final[final.scale == scale]
        if f.empty:
            continue
        h = history[history.scale == scale]
        plots(scale, f, h, beta[beta.scale == scale], out/scale)
        for seed,g in f.groupby('seed'):
            g = g.set_index('variant')
            for candidate in ROUND43:
                if candidate not in g.index:
                    continue
                for ref in ('baseline', 'nsr'):
                    if ref not in g.index:
                        continue
                    curves_pair = [h[(h.seed == seed) & (h.variant == v)] for v in (ref, candidate)]
                    end = min(s.wall_s.max() for s in curves_pair)
                    gain_at_time = np.nan
                    if end >= max(s.wall_s.min() for s in curves_pair):
                        old, new = [np.interp(end, s.wall_s, s.val_loss) for s in curves_pair]
                        gain_at_time = 100 * (1 - new / old)
                    optimized_pairs.append(dict(scale=scale, seed=seed, variant=candidate, reference=ref,
                        backend=g.at[candidate,'backend'], parameters=g.at[candidate,'parameters'],
                        test_loss_gain_pct=100*(1-g.at[candidate,'test_loss']/g.at[ref,'test_loss']),
                        test_accuracy_gain_pp=100*(g.at[candidate,'test_acc']-g.at[ref,'test_acc']),
                        common_wall_s=end, equal_wall_val_gain_pct=gain_at_time))
            if {'xsa', 'xsa_nsr'}.issubset(g.index):
                gain = g.at['xsa','test_loss'] - g.at['xsa_nsr','test_loss']
                row = dict(scale=scale, seed=seed, nsr_gain_with_xsa_nats=gain,
                           nsr_gain_with_xsa_pct=100*gain/g.at['xsa','test_loss'])
                if {'baseline', 'nsr'}.issubset(g.index):
                    alone = g.at['baseline','test_loss'] - g.at['nsr','test_loss']
                    row.update(nsr_gain_without_xsa_nats=alone, interaction_gain_nats=gain-alone)
                x, combined = [h[(h.seed == seed) & (h.variant == v)] for v in ('xsa', 'xsa_nsr')]
                end = min(x.wall_s.max(), combined.wall_s.max())
                if end >= max(x.wall_s.min(), combined.wall_s.min()):
                    base, both = [np.interp(end, s.wall_s, s.val_loss) for s in (x, combined)]
                    row.update(common_wall_s=end, equal_wall_val_gain_pct=100*(base-both)/base)
                xsa_pairs.append(row)
            if not {'baseline', 'nsr'}.issubset(g.index):
                continue
            pair = dict(scale=scale, seed=seed)
            for m in metrics:
                diff = g.at['nsr',m] - g.at['baseline',m]
                pair[m+'_delta'] = diff
                direction = 1 if m in ('test_acc','tokens_s') else -1
                pair[m+'_gain_pct'] = direction * 100 * diff / g.at['baseline',m] if g.at['baseline',m] else np.nan
            curves_by_v = [h[(h.seed == seed) & (h.variant == v)] for v in ('baseline', 'nsr')]
            end = min(s.wall_s.max() for s in curves_by_v)
            start = max(s.wall_s.min() for s in curves_by_v)
            if end >= start:
                base, nsr = [np.interp(end, s.wall_s, s.val_loss) for s in curves_by_v]
                pair.update(common_wall_s=end, baseline_wall_val=base, nsr_wall_val=nsr,
                            equal_wall_val_gain_pct=100*(base-nsr)/base)
            pairs.append(pair)
    paired = pd.DataFrame(pairs)
    if xsa_pairs:
        pd.DataFrame(xsa_pairs).to_csv(out/'xsa_comparisons.csv', index=False)
    if not paired.empty:
        paired.to_csv(out/'paired_seeds.csv', index=False)
        numeric = [c for c in paired if c.endswith(('_delta','_pct'))]
        paired.groupby('scale')[numeric].agg(['count','mean','std']).to_csv(out/'paired_summary.csv')
        fig, ax = plt.subplots(figsize=(7,4))
        for i,m in enumerate(['test_loss_gain_pct','equal_wall_val_gain_pct']):
            if m not in paired:
                continue
            stats = paired.groupby('scale')[m].agg(['mean','std']).reindex([s for s in SCALE_ORDER if s in set(paired.scale)])
            ax.errorbar(np.arange(len(stats))+.08*i, stats['mean'], yerr=stats['std'].fillna(0),
                        fmt='o-', capsize=4, label=['Test loss at equal tokens','Validation loss at equal wall time'][i])
            ax.set_xticks(range(len(stats)), stats.index)
        ax.axhline(0,color='grey',lw=.8)
        ax.set(ylabel='Paired loss reduction (%)', xlabel='Model scale')
        ax.legend()
        save(fig,out/'improvement_by_scale.png')
    lines = [f'# {root.name.capitalize()} results']
    if not paired.empty:
        lines.extend(['', 'Positive loss reduction favors NSR. Wall-time comparisons interpolate validation loss within both observed curves.', '',
             '| Scale | Pairs | Test loss reduction | Equal-time validation loss reduction |',
             '|---|---:|---:|---:|'])
    for scale in SCALE_ORDER:
        if paired.empty:
            break
        g = paired[paired.scale == scale]
        if len(g):
            wall = g.get('equal_wall_val_gain_pct', pd.Series(dtype=float)).mean()
            lines.append(f"| {scale} | {len(g)} | {g.test_loss_gain_pct.mean():+.2f}% | {wall:+.2f}% |")
    lines.extend(['', '| Scale | Variant | Seeds | Test loss | Test PPL | Test accuracy | Tokens/s | Peak MiB |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for scale in SCALE_ORDER:
        for variant, group in final[final.scale == scale].groupby('variant'):
            loss = f'{group.test_loss.mean():.4f}'
            if len(group) > 1:
                loss += f' ± {group.test_loss.std():.4f}'
            lines.append(f'| {scale} | {variant} | {len(group)} | {loss} | {group.test_ppl.mean():.2f} | '
                         f'{group.test_acc.mean():.2%} | {group.tokens_s.mean():,.0f} | {group.peak_mib.mean():,.0f} |')
    if optimized_pairs:
        comparisons = pd.DataFrame(optimized_pairs)
        comparisons.to_csv(out/'round43_comparisons.csv', index=False)
        lines.extend(['', '### Matched Round 43 comparisons', '',
                      'Positive values favor the complete Round 43 architecture. Timings exclude setup and compilation.',
                      '', '| Scale | Variant | Reference | Pairs | Backend | Test loss reduction | Accuracy gain (pp) | Equal-time validation loss reduction |',
                      '|---|---|---|---:|---|---:|---:|---:|'])
        for (scale, variant, ref), g in comparisons.groupby(['scale', 'variant', 'reference']):
            engines = ', '.join(sorted(g.backend.unique()))
            lines.append(f'| {scale} | {variant} | {ref} | {len(g)} | {engines} | '
                         f'{g.test_loss_gain_pct.mean():+.2f}% | {g.test_accuracy_gain_pp.mean():+.2f} | '
                         f'{g.equal_wall_val_gain_pct.mean():+.2f}% |')
        lines.extend(['', 'Quadratic FFN plots show a weight-trace diagnostic. GELU plots show the learned linear coefficient.'])
    if xsa_pairs:
        lines.extend(['', '### Effect of adding NSR to XSA', '',
                      '| Scale | Seed | Test loss reduction | Equal-time validation loss reduction | Interaction (nats/token) |',
                      '|---|---:|---:|---:|---:|'])
        for row in xsa_pairs:
            interaction = row.get('interaction_gain_nats')
            value = f'{interaction:+.5f}' if interaction is not None else '?'
            wall = row.get('equal_wall_val_gain_pct')
            time_gain = f'{wall:+.2f}%' if wall is not None else '?'
            lines.append(f"| {row['scale']} | {row['seed']} | {row['nsr_gain_with_xsa_pct']:+.2f}% | {time_gain} | {value} |")
        lines.extend(['', 'Positive interaction means NSR reduced test loss more with XSA than with standard attention.'])
    if root.name != 'train':
        lines.extend(['', 'Short hardware and pipeline checks only. These numbers do not establish a training benefit.'])
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'train')
    report(parser.parse_args().root)
