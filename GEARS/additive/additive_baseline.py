"""Additive baseline: training single A + training single B - training control.

Run: python additive_baseline.py --seeds 1 2
Normalization uses the original Figure 2f No-Perturb reference (seeds 1..5).
Only saved data are read; no model is trained. Existing additive outputs are updated.
"""
import argparse
import json
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t
from sklearn.metrics import r2_score

BASE = Path(__file__).resolve().parent.parent
SEEDS = [1, 2, 3, 4, 5]
REFERENCE_SEEDS = [1, 2, 3, 4, 5]  # Keep the denominator used in the original figure.
METRIC = 'mse_top20_de_non_dropout'
CATEGORIES = ('combo_seen2', 'combo_seen1', 'combo_seen0')
LABELS = dict(zip(CATEGORIES, ('2/2 Seen', '1/2 Seen', '0/2 Seen')))
METRICS = ['mse', 'pearson', 'mse_de', 'pearson_de', 'pearson_delta', 'r2_delta',
           METRIC, 'pearson_delta_top20_de_non_dropout', 'r2_delta_top20_de_non_dropout']


def training_singles(gene, train):
    return [p for p in (f'{gene}+ctrl', f'ctrl+{gene}') if p in train]


def expression_mean(adata, conditions, labels, chunk_size=256):
    """Read selected cells in sparse blocks instead of densifying the dataset."""
    indices = np.flatnonzero(np.isin(conditions, labels))
    if not len(indices):
        raise ValueError(f'No cells for {labels}')
    total = np.zeros(adata.n_vars, dtype=np.float64)
    for start in range(0, len(indices), chunk_size):
        total += np.asarray(adata[indices[start:start + chunk_size], :].X.sum(axis=0)).ravel()
    return total / len(indices)


def additive_prediction(a, b, control):
    return a + b - control  # Original processed expression scale, no clipping.


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0  # GEARS uses zero for undefined Pearson correlation.
    return float(pearsonr(a, b).statistic)


def evaluate_means(pred, truth, ctrl, de, nd):
    dp, dt = pred - ctrl, truth - ctrl
    return dict(mse=float(np.mean((pred-truth)**2)), pearson=correlation(pred, truth),
                mse_de=float(np.mean((pred[de]-truth[de])**2)),
                pearson_de=correlation(pred[de], truth[de]),
                pearson_delta=correlation(dp, dt), r2_delta=float(r2_score(dt, dp)),
                mse_top20_de_non_dropout=float(np.mean((dp[nd]-dt[nd])**2)),
                pearson_delta_top20_de_non_dropout=correlation(dp[nd], dt[nd]),
                r2_delta_top20_de_non_dropout=float(r2_score(dt[nd], dp[nd])) if len(nd) > 1 else np.nan)


def normalization_reference(results, seeds):
    frames = []
    for seed in seeds:
        path = results / f'no_perturb_seed{seed}' / 'subgroup_metrics.csv'
        frame = pd.read_csv(path).set_index('category').loc[list(CATEGORIES)]
        if frame.index.duplicated().any() or not frame['seed'].eq(seed).all():
            raise ValueError(f'Invalid No-Perturb categories/seed: {path}')
        if not np.isfinite(frame[METRIC]).all() or (frame[METRIC] <= 0).any():
            raise ValueError(f'Invalid No-Perturb MSE: {path}')
        frames.append(frame)
    return pd.concat(frames).groupby('category')[METRIC].mean()


def category_means(frame, model, seed, coverage, reference):
    rows = []
    for category in CATEGORIES:
        subset = frame.loc[frame.category == category]
        rows.append(dict(dataset='norman', model=model, seed=seed, category=category,
                         n_conditions=len(subset),
                         n_test_combinations=int(coverage.category.eq(category).sum()),
                         no_perturb_mean_mse=reference[category],
                         **{key: subset[key].mean() for key in METRICS if key in frame}))
    result = pd.DataFrame(rows)
    result['normalized_mse'] = result[METRIC] / result.no_perturb_mean_mse
    return result


def run_seed(adata, seed, data_root, results, output, reference, mean):
    split_file = data_root / 'splits' / f'norman_simulation_{seed}_0.75.pkl'
    with split_file.open('rb') as f:
        splits = pickle.load(f)
    with split_file.with_name(split_file.stem + '_subgroup.pkl').open('rb') as f:
        subgroups = pickle.load(f)['test_subgroup']
    train, val, test = (set(splits[key]) for key in ('train', 'val', 'test'))
    if train & val or train & test or val & test:
        raise ValueError(f'Seed {seed}: overlapping split conditions')
    if 'ctrl' not in train:
        raise ValueError(f'Seed {seed}: control must be in training')
    category_of = {p: c for c, perts in subgroups.items() for p in perts}
    coverage = []
    for condition in sorted(test):
        genes = condition.split('+')
        if len(genes) != 2 or 'ctrl' in genes:
            continue
        a, b = (training_singles(gene, train) for gene in genes)
        missing = [gene for gene, singles in zip(genes, (a, b)) if not singles]
        coverage.append(dict(condition=condition, category=category_of[condition],
                             eligible=not missing, missing_training_singles=';'.join(missing),
                             single_a=';'.join(a), single_b=';'.join(b)))
    coverage = pd.DataFrame(coverage, columns=['condition', 'category', 'eligible',
                                             'missing_training_singles', 'single_a', 'single_b'])
    ctrl = mean(['ctrl'])
    full_ids = dict(adata.obs[['condition', 'condition_name']].values)
    gene_index = dict(zip(adata.var_names, range(adata.n_vars)))
    records, preds, truths = [], [], []
    for row in coverage.loc[coverage.eligible.astype(bool)].itertuples():
        pred = additive_prediction(mean(row.single_a.split(';')), mean(row.single_b.split(';')), ctrl)
        truth = mean([row.condition])
        full = full_ids[row.condition]
        de = [gene_index[g] for g in adata.uns['rank_genes_groups_cov_all'][full][:20]]
        nd = [gene_index[g] for g in adata.uns['top_non_dropout_de_20'][full]]
        records.append(dict(dataset='norman', model='additive', seed=seed,
                            condition=row.condition, category=row.category,
                            **evaluate_means(pred, truth, ctrl, de, nd)))
        preds.append(pred)
        truths.append(truth)
    frame = pd.DataFrame(records, columns=['dataset', 'model', 'seed', 'condition', 'category'] + METRICS)
    frame['no_perturb_mean_mse'] = frame.category.map(reference)
    frame['normalized_mse'] = frame[METRIC] / frame.no_perturb_mean_mse
    additive = category_means(frame, 'additive', seed, coverage, reference)

    # Restrict existing models to exactly the same eligible test combinations.
    matched = [additive]
    for model in ('gears', 'set_transformer', 'no_perturb'):
        path = results / f'{model}_seed{seed}' / 'per_condition_metrics.csv'
        if not path.exists():
            continue
        existing = pd.read_csv(path)
        subset = existing.loc[existing.condition.isin(frame.condition)].copy()
        if existing.condition.duplicated().any() or set(subset.condition) != set(frame.condition):
            raise ValueError(f'{model}, seed {seed}: missing/duplicate eligible conditions')
        if not existing['seed'].eq(seed).all() or not existing['model'].eq(model).all():
            raise ValueError(f'{model}, seed {seed}: incorrect result labels')
        if not subset.category.eq(subset.condition.map(frame.set_index('condition').category)).all():
            raise ValueError(f'{model}, seed {seed}: different category assignments')
        matched.append(category_means(subset, model, seed, coverage, reference))
    matched = pd.concat(matched, ignore_index=True)

    folder = output / f'additive_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(folder / 'coverage.csv', index=False)
    frame.to_csv(folder / 'per_condition_metrics.csv', index=False)
    additive.to_csv(folder / 'subgroup_metrics.csv', index=False)
    matched.to_csv(folder / 'matched_comparison.csv', index=False)
    np.savez_compressed(folder / 'condition_means.npz',
                        conditions=frame.condition.to_numpy(dtype=str),
                        gene_names=np.asarray(adata.var.gene_name, dtype=str),
                        pred_mean=np.asarray(preds).reshape(-1, adata.n_vars),
                        truth_mean=np.asarray(truths).reshape(-1, adata.n_vars), control_mean=ctrl)
    info = dict(seed=seed, formula='mean(A) + mean(B) - mean(ctrl)',
                n_eligible=len(frame), n_test_combinations=len(coverage),
                comparison_scope='Only combinations with both single perturbations in training')
    (folder / 'run_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f'Seed {seed}: {len(frame)}/{len(coverage)} eligible test combinations', flush=True)
    return additive, matched


def summarize(each_seed):
    """Equal split weights; zero-coverage splits are missing, not zero error."""
    rows = []
    for (model, category), group in each_seed.groupby(['model', 'category'], sort=False):
        values = group.loc[group.n_conditions > 0, 'normalized_mse'].dropna().to_numpy(dtype=float)
        n = len(values)
        mean = float(values.mean()) if n else np.nan
        sd = float(values.std(ddof=1)) if n > 1 else np.nan
        half = float(t.ppf(0.975, n-1) * sd / np.sqrt(n)) if n > 1 else np.nan
        row = dict(model=model, category=category, label=LABELS[category], n_splits=n,
                   normalized_mse_mean=mean, normalized_mse_sd=sd,
                   ci95_lower=mean-half, ci95_upper=mean+half,
                   no_change_mean_mse=group.no_perturb_mean_mse.iloc[0])
        for key in METRICS:
            if key in group:
                row[key + '_mean'] = group.loc[group.n_conditions > 0, key].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--reference-seeds', type=int, nargs='+', default=REFERENCE_SEEDS)
    parser.add_argument('--data-path', type=Path, default=BASE / 'demo' / 'data')
    parser.add_argument('--results-dir', type=Path, default=BASE / 'results' / 'norman')
    parser.add_argument('--output-dir', type=Path, help='Output root; default: results-dir')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.reference_seeds)) != len(args.reference_seeds):
        parser.error('Seed lists must not contain duplicates')
    reference = normalization_reference(args.results_dir, args.reference_seeds)
    output = args.output_dir or args.results_dir
    adata = ad.read_h5ad(args.data_path / 'norman' / 'perturb_processed.h5ad', backed='r')
    per_seed, paired = [], []
    try:
        conditions = np.asarray(adata.obs.condition).astype(str)
        cache = {}

        def mean(labels):
            key = tuple(sorted(labels))
            if key not in cache:
                cache[key] = expression_mean(adata, conditions, list(key))
            return cache[key]

        for seed in args.seeds:
            additive, matched = run_seed(adata, seed, args.data_path / 'norman',
                                        args.results_dir, output, reference, mean)
            per_seed.append(additive)
            paired.append(matched)
    finally:
        adata.file.close()
    each_seed = pd.concat(per_seed, ignore_index=True)
    paired = pd.concat(paired, ignore_index=True)
    summary = summarize(each_seed)
    each_seed.to_csv(output / 'additive_normalized_each_seed.csv', index=False)
    summary.to_csv(output / 'additive_summary.csv', index=False)
    paired.to_csv(output / 'additive_matched_each_seed.csv', index=False)
    summarize(paired).to_csv(output / 'additive_matched_summary.csv', index=False)
    (output / 'additive_run_info.json').write_text(json.dumps(dict(
        seeds=args.seeds, reference_seeds=args.reference_seeds,
        normalization='Category MSE / mean No-Perturb category MSE across reference seeds',
        aggregation='Equal seed weights; unavailable categories remain NaN, not zero',
    ), indent=2), encoding='utf-8')
    print(summary[['category', 'n_splits', 'normalized_mse_mean', 'normalized_mse_sd']].to_string(index=False))
    print('Saved additive results to', output)


if __name__ == '__main__':
    main()
