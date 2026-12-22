"""Figures and summary tables from results.json, averaged over the bootstraps.

    python make_figures.py --results ../results --figures ../figures
"""
import argparse
import json
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from run_experiments import HYBRID, NO_LSH, N_HASHES  # noqa: E402

METRICS = ['frac', 'pc', 'pq', 'f1_star', 'f1', 'f1_one_to_one', 'lsh_seconds',
           'seconds_per_comparison', 'n_test']
PC_TARGET = 0.95

# Short names for the figure legend.
MAIN_METHODS = {
    'MSMP+ (baseline, no rules)': 'MSMP+, no rules',
    'MSMP+ (baseline) + rules': 'MSMP+',
    'Title words + rules': 'Title words',
    'Model-code 3-shingles (map A) + rules': 'Model-code 3-shingles',
    HYBRID: 'Hybrid (proposed)',
}
# Fixed colour per method; markers and line styles keep the methods apart in grey print.
STYLE = {
    'MSMP+ (baseline, no rules)': dict(color='#666666', ls='--', marker='x'),
    'MSMP+ (baseline) + rules': dict(color='#257de0', marker='o'),
    'Title words + rules': dict(color='#f47230', marker='s'),
    'Model-code 3-shingles (map A) + rules': dict(color='#6a4ce2', marker='v'),
    HYBRID: dict(color='#ec4647', marker='D', lw=1.8),
}
PANELS = [('pc', 'Pair completeness (PC)'), ('pq', 'Pair quality (PQ)'),
          ('f1_star', 'F1*'), ('f1_one_to_one', 'F1 (after classification)')]


def aggregate(rows):
    """Mean and standard deviation per (method, r) over the bootstraps."""
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for metric in METRICS:
            values[(row['method'], row['r'])][metric].append(row[metric])
    mean = {key: {m: float(np.mean(v)) for m, v in d.items()} for key, d in values.items()}
    sd = {key: {m: float(np.std(v)) for m, v in d.items()} for key, d in values.items()}
    return mean, sd


def settings_of(mean, method):
    return sorted(r for (m, r) in mean if m == method)


def plot_main_comparison(mean, path):
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif'})
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.55))
    for ax, (metric, label) in zip(axes.ravel(), PANELS):
        for method, short_name in MAIN_METHODS.items():
            points = sorted((mean[(method, r)]['frac'], mean[(method, r)][metric])
                            for r in settings_of(mean, method))
            x, y = np.array(points).T
            style = {'lw': 1.1, 'ms': 2.6, **STYLE[method]}
            ax.plot(x[x > 0], y[x > 0], label=short_name, **style)
        if metric == 'f1_one_to_one':
            no_lsh = mean[(NO_LSH, 0)]
            ax.plot(no_lsh['frac'], no_lsh[metric], marker='*', color='#191919', ms=6, ls='',
                    label='No LSH')
        ax.set_xscale('log')
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('Fraction of comparisons')
        ax.set_ylabel(label)
        ax.grid(alpha=0.25, lw=0.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=6.3,
               handlelength=2.0, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=200)
    plt.close(fig)


def smallest_fraction_reaching(mean, method, pc_target=PC_TARGET):
    reaching = [r for r in settings_of(mean, method) if mean[(method, r)]['pc'] >= pc_target]
    return min(reaching, key=lambda r: mean[(method, r)]['frac']) if reaching else None


def summary(mean, sd):
    """One record per method with the numbers the paper reports."""
    out = {}
    methods = list(dict.fromkeys(m for (m, _) in mean))
    for method in methods:
        rs = settings_of(mean, method)
        best_f1_star = max(rs, key=lambda r: mean[(method, r)]['f1_star'])
        r95 = smallest_fraction_reaching(mean, method)
        out[method] = {
            'best_f1_star': {'r': best_f1_star, **mean[(method, best_f1_star)]},
            'max_pc': max(mean[(method, r)]['pc'] for r in rs),
            'pc95': None if r95 is None else {
                'r': r95, **mean[(method, r95)],
                'f1_one_to_one_sd': sd[(method, r95)]['f1_one_to_one']},
        }
    return out


def markdown_tables(mean, sd, summ):
    lines = ['| Method | best F1* (frac, PC, PQ) | max PC | min frac with PC>=0.95 | '
             'F1 / F1 1-to-1 there | ',
             '|---|---|---|---|---|']
    for method, s in summ.items():
        b = s['best_f1_star']
        p = s['pc95']
        reach = f"{p['frac']:.4f} (r={p['r']})" if p else 'never'
        f1 = (f"{p['f1']:.3f} / {p['f1_one_to_one']:.3f} (±{p['f1_one_to_one_sd']:.3f})"
              if p else '-')
        lines.append(f"| {method} | {b['f1_star']:.3f} ({b['frac']:.4f}, {b['pc']:.2f}, "
                     f"{b['pq']:.2f}) | {s['max_pc']:.3f} | {reach} | {f1} |")
    per_r = ['| r | b | frac | PC | PQ | F1* | F1 | F1 1-to-1 |', '|---|---|---|---|---|---|---|---|']
    for r in settings_of(mean, HYBRID):
        d = mean[(HYBRID, r)]
        per_r.append(f"| {r} | {N_HASHES // r} | {d['frac']:.4f} | {d['pc']:.3f} | {d['pq']:.3f} | "
                     f"{d['f1_star']:.3f} | {d['f1']:.3f} | {d['f1_one_to_one']:.3f} |")
    return '\n'.join(lines) + '\n', '\n'.join(per_r) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='../results')
    parser.add_argument('--figures', default='../figures')
    args = parser.parse_args()

    with open(f'{args.results}/results.json') as f:
        rows = json.load(f)
    mean, sd = aggregate(rows)
    plot_main_comparison(mean, f'{args.figures}/main_comparison')
    summ = summary(mean, sd)
    with open(f'{args.results}/summary.json', 'w') as f:
        json.dump({'summary': summ,
                   'per_r': {m: {r: mean[(m, r)] for r in settings_of(mean, m)}
                             for m in dict.fromkeys(m for (m, _) in mean)}}, f, indent=1)
    table, per_r = markdown_tables(mean, sd, summ)
    with open(f'{args.results}/summary_table.md', 'w') as f:
        f.write(table)
    with open(f'{args.results}/hybrid_by_r.md', 'w') as f:
        f.write(per_r)
    print(table)
    print(per_r)


if __name__ == '__main__':
    main()
