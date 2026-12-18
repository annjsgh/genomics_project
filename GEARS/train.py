"""GEARS Figure 2 local experiment script (Norman only).

Extends the authors' training settings in GEARS_misc/paper/fig2_train.py:
- Supports GEARS and No-Perturb modes.
- Saves weights and test metrics locally without W&B.
- Uses the same simulation split for a given seed.
- Also saves condition-level and subgroup summaries for plotting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gears import GEARS, PertData
from gears.inference import (
    compute_metrics,
    deeper_analysis,
    evaluate,
    non_dropout_analysis,
)

# --------------------------------------------------
# 1. Set dataset and paths
# --------------------------------------------------
DATASET = 'norman'
DATA_PATH = Path('D:/columbia/Genomics/project_g/GEARS/demo/data')
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / 'results'

# --------------------------------------------------
# 2. Parse experiment arguments (seed / GPU / model / batch size)
# --------------------------------------------------
# python train.py --model gears --seed 1 --go_num_workers 4

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--test_batch_size', type=int, default=128)
    parser.add_argument('--go_num_workers', type=int, default=4)
    parser.add_argument('--model', type=str, default='gears',
                        choices=['gears', 'no_perturb'])
    args = parser.parse_args()
    if args.go_num_workers < 1:
        parser.error('--go_num_workers must be positive')

    # Reject incorrect data paths rather than silently using another location.
    if not DATA_PATH.is_dir():
        raise FileNotFoundError(f'Norman data directory does not exist: {DATA_PATH}')

    # Save each seed/model separately to avoid overwriting results.
    run_dir = OUTPUT_PATH / DATASET / f'{args.model}_seed{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)

    # GEARS uses 15 epochs as in paper Figure 2; No-Perturb requires no training.
    epochs = 0 if args.model == 'no_perturb' else 15
    no_perturb = args.model == 'no_perturb'
    device = f'cuda:{args.device}'

    # --------------------------------------------------
    # 3. Load Norman and generate the requested split
    # --------------------------------------------------
    # Match the authors' Figure 2 script: default_pert_graph=False for Norman.
    pert_data = PertData(str(DATA_PATH), default_pert_graph=False)
    pert_data.load(data_name=DATASET)
    pert_data.prepare_split(split='simulation', seed=args.seed)
    pert_data.get_dataloader(batch_size=args.batch_size,
                             test_batch_size=args.test_batch_size)

    # --------------------------------------------------
    # 4. Initialize and run the model
    # --------------------------------------------------
    # weight_bias_track=False：Disable W&B and run locally.
    gears_model = GEARS(
        pert_data,
        device=device,
        weight_bias_track=False,
    )
    gears_model.model_initialize(hidden_size=64, no_perturb=no_perturb,
                                 go_num_workers=args.go_num_workers)
    gears_model.train(epochs=epochs)

    # --------------------------------------------------
    # 5. Save trained GEARS weights
    # --------------------------------------------------
    # No-Perturb has no learned perturbation parameters, so no checkpoint is saved.
    if not no_perturb:
        checkpoint_dir = run_dir / 'checkpoint'
        gears_model.save_model(str(checkpoint_dir))

    # --------------------------------------------------
    # 6. Run official test evaluation and save metrics
    # --------------------------------------------------
    # train() prints test metrics; evaluate again here to save them locally.
    # Use the validation-selected best_model rather than the final-epoch model.
    test_res = evaluate(
        gears_model.dataloader['test_loader'],
        gears_model.best_model,
        gears_model.config['uncertainty'],
        device,
    )
    overall, per_pert = compute_metrics(test_res)
    deep = deeper_analysis(gears_model.adata, test_res)
    non_dropout = non_dropout_analysis(gears_model.adata, test_res)

    # Map each test condition to its generalization group (combo_seen0/1/2, etc.).
    subgroups = gears_model.subgroup['test_subgroup']
    category_of = {
        pert: category
        for category, perts in subgroups.items()
        for pert in perts
    }

    records = []
    for pert, base_metrics in per_pert.items():
        record = {
            'dataset': DATASET,
            'model': args.model,
            'seed': args.seed,
            'category': category_of.get(pert, 'other'),
            'condition': pert,
        }
        record.update(base_metrics)
        record.update(deep.get(pert, {}))
        record.update(non_dropout.get(pert, {}))
        records.append(record)

    # Each row contains one test condition and all its official evaluation metrics.
    per_condition_df = pd.DataFrame.from_records(records)
    per_condition_df.to_csv(run_dir / 'per_condition_metrics.csv', index=False)

    # --------------------------------------------------
    # 7. Aggregate test metrics by subgroup
    # --------------------------------------------------
    # Weight perturbation conditions equally, matching official train() subgroup aggregation.
    # Do not pool all single cells into one overall MSE calculation.
    metric_names = [
        'mse', 'pearson', 'mse_de', 'pearson_de',
        'pearson_delta',
        'frac_opposite_direction_top20_non_dropout',
        'frac_sigma_below_1_non_dropout',
        'mse_top20_de_non_dropout',
        # Also save Top20 DE expression-change Pearson for later analysis (not the Figure 2f primary metric):
        'pearson_delta_top20_de_non_dropout',
    ]
    summary_rows = []
    for category, perturbations in subgroups.items():
        subset = per_condition_df[
            per_condition_df['condition'].isin(perturbations)
        ]
        row = {
            'dataset': DATASET,
            'model': args.model,
            'seed': args.seed,
            'category': category,
            'n_conditions': len(subset),
        }
        for metric in metric_names:
            if metric in subset.columns:
                row[metric] = float(np.mean(subset[metric].to_numpy(dtype=float)))
        summary_rows.append(row)

    # Focus on mse_top20_de_non_dropout, the MSE metric used in Figure 2f.
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(run_dir / 'subgroup_metrics.csv', index=False)

    # --------------------------------------------------
    # 8. Save mean predicted and observed expression per perturbation condition
    # --------------------------------------------------
    # Reuse these means for expression plots and additional metrics without repeated inference.
    # Save condition means only, not all single-cell predictions.
    conditions = np.unique(test_res['pert_cat'])
    pred_mean = np.stack([
        test_res['pred'][test_res['pert_cat'] == p].mean(axis=0)
        for p in conditions
    ])
    truth_mean = np.stack([
        test_res['truth'][test_res['pert_cat'] == p].mean(axis=0)
        for p in conditions
    ])
    np.savez_compressed(
        run_dir / 'condition_means.npz',
        conditions=conditions,
        gene_names=np.asarray(gears_model.gene_list, dtype=str),
        pred_mean=pred_mean,
        truth_mean=truth_mean,
    )

    # --------------------------------------------------
    # 9. Record settings to check comparability across seeds
    # --------------------------------------------------
    with open(run_dir / 'run_info.json', 'w', encoding='utf-8') as f:
        json.dump({
            'dataset': DATASET,
            'model': args.model,
            'seed': args.seed,
            'split': 'simulation',
            'epochs': epochs,
            'hidden_size': 64,
            'batch_size': args.batch_size,
            'go_num_workers': args.go_num_workers,
            'default_pert_graph': False,
            'device': device,
            'data_dir': str(DATA_PATH),
            'overall_test_metrics': {k: float(v) for k, v in overall.items()},
        }, f, indent=2)

    print('\nLocal results saved to:', run_dir)
    print('\nTop20 DE MSE by test group:')
    print(summary_df[['category', 'n_conditions',
                      'mse_top20_de_non_dropout']].to_string(index=False))


if __name__ == '__main__':
    main()
