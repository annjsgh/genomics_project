"""Compare Additive and GEARS on identical eligible test combinations per seed.

Run: python additive/compare_additive.py --seeds 1 2 3 4 5
Reads per-condition results, never the full combo_seen2 subgroup average.
Tables and figures are saved beside this script. No training is performed.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SEEDS = [1, 2, 3, 4, 5]
REFERENCE_SEEDS = [1, 2, 3, 4, 5]
MSE = 'mse_top20_de_non_dropout'
PEARSON = 'pearson_delta_top20_de_non_dropout'
METRICS = [MSE, 'normalized_mse', PEARSON]
LABELS = {'combo_seen2': '2/2 Seen', 'combo_seen1': '1/2 Seen', 'combo_seen0': '0/2 Seen'}
COLORS = {'gears': '#C53E50', 'additive': '#27968D'}


def read_conditions(results, model, seed):
    path = results / f'{model}_seed{seed}' / 'per_condition_metrics.csv'
    frame = pd.read_csv(path)
    required = ['dataset', 'model', 'seed', 'category', 'condition', MSE, PEARSON]
    if not set(required).issubset(frame.columns):
        raise ValueError(f'Missing required columns: {path}')
    if frame[required].isna().any().any() or frame.condition.duplicated().any():
        raise ValueError(f'Missing values or duplicate conditions: {path}')
    if not (frame['seed'].eq(seed) & frame['model'].eq(model) & frame.dataset.eq('norman')).all():
        raise ValueError(f'Dataset/model/seed mismatch: {path}')
    if not np.isfinite(frame[[MSE, PEARSON]]).all().all() or frame[MSE].lt(0).any():
        raise ValueError(f'Invalid metric values: {path}')
    return frame.set_index('condition')


def check_truth(results, seed, conditions):
    """Check saved gene order and true means when both runs contain them."""
    paths = [results / f'{model}_seed{seed}' / 'condition_means.npz'
             for model in ('additive', 'gears')]
    if not all(path.exists() for path in paths):
        return 'not_checked: condition_means.npz missing'
    with np.load(paths[0]) as a, np.load(paths[1]) as g:
        if not np.array_equal(a['gene_names'], g['gene_names']):
            raise ValueError(f'Seed {seed}: saved gene order differs')
        arrays = []
        for data in (a, g):
            index = {p: i for i, p in enumerate(data['conditions'])}
            if len(index) != len(data['conditions']):
                raise ValueError(f'Seed {seed}: duplicated saved mean conditions')
            arrays.append(data['truth_mean'][[index[p] for p in conditions]])
        if not np.allclose(*arrays, rtol=1e-5, atol=1e-5):
            raise ValueError(f'Seed {seed}: true expression means differ between runs')
    return 'passed'


def normalization_reference(results, seeds):
    frames = []
    for seed in seeds:
        path = results / f'no_perturb_seed{seed}' / 'subgroup_metrics.csv'
        data = pd.read_csv(path)
        if (data.category.duplicated().any() or
                not (data['seed'].eq(seed) & data['model'].eq('no_perturb')).all()):
            raise ValueError(f'Invalid reference categories/model/seed: {path}')
        if not np.isfinite(data[MSE]).all() or data[MSE].le(0).any():
            raise ValueError(f'Invalid No-Perturb reference: {path}')
        frames.append(data)
    return pd.concat(frames).groupby('category')[MSE].mean()


def compare_seed(results, seed, reference):
    additive = read_conditions(results, 'additive', seed)
    gears = read_conditions(results, 'gears', seed)
    # The Additive output defines the eligible set. Never silently shrink it
    # by an inner join if the GEARS result is missing a required combination.
    if not additive.index.isin(gears.index).all():
        raise ValueError(f'Seed {seed}: GEARS is missing eligible Additive conditions')
    if not additive.category.isin(LABELS).all():
        raise ValueError(f'Seed {seed}: unsupported Additive category')
    if any(len(p.split('+')) != 2 or 'ctrl' in p.split('+') for p in additive.index):
        raise ValueError(f'Seed {seed}: Additive contains non-double perturbations')
    coverage_path = results / f'additive_seed{seed}' / 'coverage.csv'
    if coverage_path.exists():
        coverage = pd.read_csv(coverage_path)
        eligible = coverage.eligible.astype(str).str.lower().eq('true')
        if set(coverage.loc[eligible, 'condition']) != set(additive.index):
            raise ValueError(f'Seed {seed}: Additive results disagree with eligible coverage')
    selected = gears.loc[additive.index]
    if not selected.category.equals(additive.category):
        raise ValueError(f'Seed {seed}: category assignments differ')
    truth_check = check_truth(results, seed, additive.index)

    paired = additive[['category']].copy()
    paired['seed'] = seed
    paired['no_perturb_mean_mse'] = paired.category.map(reference)
    if paired.no_perturb_mean_mse.isna().any():
        raise ValueError(f'Seed {seed}: missing normalization reference')
    for name, frame in [('additive', additive), ('gears', selected)]:
        paired[f'{name}_{MSE}'] = frame[MSE]
        paired[f'{name}_{PEARSON}'] = frame[PEARSON]
        paired[f'{name}_normalized_mse'] = frame[MSE] / paired.no_perturb_mean_mse
    for metric in METRICS:
        paired[f'additive_minus_gears_{metric}'] = paired[f'additive_{metric}'] - paired[f'gears_{metric}']
    paired = paired.reset_index()
    rows = []
    for category, group in paired.groupby('category', sort=False):
        row = dict(seed=seed, category=category, n_matched=len(group),
                   n_gears_full_category=int(gears.category.eq(category).sum()),
                   no_perturb_mean_mse=float(reference[category]))
        for model in ('additive', 'gears'):
            for metric in METRICS:
                row[f'{model}_{metric}'] = group[f'{model}_{metric}'].mean()
        rows.append(row)
    return paired, pd.DataFrame(rows), dict(seed=seed, n_matched=len(additive), truth_check=truth_check)


def statistics(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
    half = float(t.ppf(0.975, len(values)-1) * sd / np.sqrt(len(values))) if len(values) > 1 else np.nan
    return dict(mean=mean, sd=sd, ci95_lower=mean-half, ci95_upper=mean+half)


def summarize(each_seed):
    """One equally weighted mean per seed; cells/pairs are not split replicates."""
    rows = []
    for category, group in each_seed.groupby('category', sort=False):
        for metric in METRICS:
            row = dict(category=category, label=LABELS[category], metric=metric,
                       better='higher' if metric == PEARSON else 'lower', n_splits=len(group),
                       n_matched_min=int(group.n_matched.min()), n_matched_max=int(group.n_matched.max()))
            for model in ('additive', 'gears'):
                row.update({f'{model}_{key}': value for key, value in statistics(group[f'{model}_{metric}']).items()})
            improvement = group[f'additive_{metric}'] - group[f'gears_{metric}']
            if metric != PEARSON:
                improvement = -improvement
            row.update({f'paired_improvement_{key}': value for key, value in statistics(improvement).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(each_seed, output):
    categories = [c for c in LABELS if each_seed.category.eq(c).any()]
    with plt.rc_context({'font.size': 10}):
        fig, axes = plt.subplots(len(categories), 2, figsize=(9, 4 * len(categories) + 1), squeeze=False)
        for row, category in enumerate(categories):
            group = each_seed.loc[each_seed.category == category]
            for col, metric in enumerate(['normalized_mse', PEARSON]):
                ax = axes[row, col]
                # Each grey line is one matched seed, not one cell/combination.
                for _, split in group.iterrows():
                    values = [split[f'{model}_{metric}'] for model in ('gears', 'additive')]
                    ax.plot([0, 1], values, color='#BBBBBB', linewidth=1, alpha=0.7, zorder=1)
                    ax.scatter([0, 1], values, c=[COLORS['gears'], COLORS['additive']], s=28, alpha=0.6, zorder=2)
                for x, model in enumerate(('gears', 'additive')):
                    stats = statistics(group[f'{model}_{metric}'])
                    half = stats['ci95_upper'] - stats['mean']
                    ax.errorbar(x + 0.10, stats['mean'], yerr=half if np.isfinite(half) else None,
                                fmt='D', color=COLORS[model], capsize=4, markersize=7, zorder=3)
                if metric == 'normalized_mse':
                    ax.axhline(1, color='#377EB8', linestyle='--', linewidth=1, label='Shared No-Perturb reference')
                    ax.set_ylabel('Normalized Top 20 DE MSE (lower is better)')
                    ax.set_ylim(bottom=0)
                    ax.legend(fontsize=8, loc='upper right', frameon=False)
                else:
                    ax.set_ylabel('Pearson of Top 20 DE expression changes\n(higher is better)')
                ax.set_xticks([0, 1], ['GEARS', 'Additive'])
                ax.set_xlim(-0.35, 1.4)
                ax.set_title(f'{LABELS[category]} | same {group.n_matched.min()}–{group.n_matched.max()} pairs per seed')
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'Norman | matched test combinations | {each_seed.seed.nunique()} random split(s)')
        fig.text(0.5, 0.025, 'Lines: paired seed means. Diamonds: mean ± 95% t interval across seeds.\n'
                 'Top 20 DE metrics use the same non-dropout gene selection.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.10, 1, 0.94))
        fig.savefig(output / 'compare_additive.png', dpi=300, bbox_inches='tight')
        fig.savefig(output / 'compare_additive.svg', bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--reference-seeds', type=int, nargs='+', default=REFERENCE_SEEDS)
    parser.add_argument('--results-dir', type=Path, default=HERE.parent / 'results' / 'norman')
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.reference_seeds)) != len(args.reference_seeds):
        parser.error('Seed lists must not contain duplicates')
    reference = normalization_reference(args.results_dir, args.reference_seeds)
    pairs, splits, audit = [], [], []
    for seed in args.seeds:
        matched, means, info = compare_seed(args.results_dir, seed, reference)
        if means.empty:
            raise ValueError(f'Seed {seed}: no eligible combinations to compare')
        pairs.append(matched)
        splits.append(means)
        audit.append(info)
    paired, each_seed = pd.concat(pairs, ignore_index=True), pd.concat(splits, ignore_index=True)
    summary = summarize(each_seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.output_dir / 'matched_conditions.csv', index=False)
    each_seed.to_csv(args.output_dir / 'comparison_each_seed.csv', index=False)
    summary.to_csv(args.output_dir / 'comparison_summary.csv', index=False)
    info = dict(seeds=args.seeds, reference_seeds=args.reference_seeds, checks=audit,
                no_perturb_reference=reference.to_dict(),
                selection='All Additive eligible test combinations, matched exactly in GEARS per-condition results',
                normalization='Same category No-Perturb mean across reference seeds for both models',
                aggregation='Equal condition weights within seed/category; equal seed weights across splits',
                paired_improvement='Positive means Additive is better: GEARS-Additive for MSE, Additive-GEARS for Pearson',
                uncertainty='Sample SD and 95% t intervals across seed means, undefined for one seed. '
                            'Random splits may overlap; conditions/cells are not independent split replicates.',
                scope='Only eligible combinations, not the complete combo_seen2 or unseen-gene groups. '
                      'Missing historical training settings are not reconstructed.')
    (args.output_dir / 'comparison_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    plot_comparison(each_seed, args.output_dir)
    print(each_seed[['seed', 'category', 'n_matched', 'n_gears_full_category',
                     'gears_normalized_mse', 'additive_normalized_mse']].to_string(index=False))
    print(summary[['category', 'metric', 'n_splits', 'gears_mean', 'additive_mean',
                   'paired_improvement_mean']].to_string(index=False))
    print('Saved comparison to', args.output_dir)


if __name__ == '__main__':
    main()
