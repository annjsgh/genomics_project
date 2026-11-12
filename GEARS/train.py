"""GEARS Figure 2 本地实验脚本（仅支持 Norman 数据集）。

基于作者 GEARS_misc/paper/fig2_train.py 的训练设置扩展：
- 支持 GEARS / No-Perturb 两种模式；
- 不使用 W&B，模型权重及测试指标保存在本地；
- 相同 seed 对应相同的 simulation 数据划分；
- 额外保存按扰动条件和按 subgroup 汇总的结果，便于后续绘图。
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
# 1. 固定数据集和路径
# --------------------------------------------------
DATASET = 'norman'
DATA_PATH = Path('D:/columbia/Genomics/project_g/GEARS/demo/data')
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / 'results'

# --------------------------------------------------
# 2. 解析实验参数（seed / GPU / 模型类型 / batch size）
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

    # 防止数据目录写错后静默使用其他位置。
    if not DATA_PATH.is_dir():
        raise FileNotFoundError(f'Norman 数据目录不存在：{DATA_PATH}')

    # 不同 seed / 不同模型分开保存，避免覆盖已有结果。
    run_dir = OUTPUT_PATH / DATASET / f'{args.model}_seed{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)

    # GEARS 使用论文 Figure 2 中的 15 epochs；No-Perturb 无需训练。
    epochs = 0 if args.model == 'no_perturb' else 15
    no_perturb = args.model == 'no_perturb'
    device = f'cuda:{args.device}'

    # --------------------------------------------------
    # 3. 加载 Norman 数据并生成指定随机划分
    # --------------------------------------------------
    # 与作者 Figure 2 脚本保持一致：Norman 的 default_pert_graph=False。
    pert_data = PertData(str(DATA_PATH), default_pert_graph=False)
    pert_data.load(data_name=DATASET)
    pert_data.prepare_split(split='simulation', seed=args.seed)
    pert_data.get_dataloader(batch_size=args.batch_size,
                             test_batch_size=args.test_batch_size)

    # --------------------------------------------------
    # 4. 初始化并运行模型
    # --------------------------------------------------
    # weight_bias_track=False：关闭 W&B，完全在本地运行。
    gears_model = GEARS(
        pert_data,
        device=device,
        weight_bias_track=False,
    )
    gears_model.model_initialize(hidden_size=64, no_perturb=no_perturb,
                                 go_num_workers=args.go_num_workers)
    gears_model.train(epochs=epochs)

    # --------------------------------------------------
    # 5. 保存 GEARS 训练权重
    # --------------------------------------------------
    # No-Perturb 没有学习到的扰动预测参数，因此不保存 checkpoint。
    if not no_perturb:
        checkpoint_dir = run_dir / 'checkpoint'
        gears_model.save_model(str(checkpoint_dir))

    # --------------------------------------------------
    # 6. 在测试集上重新调用官方评价函数，并保存指标
    # --------------------------------------------------
    # train() 会打印测试指标；这里再执行一次评估，将结果保存到本地文件。
    # 注意使用验证集选出的 best_model，而不是最后一个 epoch 的模型。
    test_res = evaluate(
        gears_model.dataloader['test_loader'],
        gears_model.best_model,
        gears_model.config['uncertainty'],
        device,
    )
    overall, per_pert = compute_metrics(test_res)
    deep = deeper_analysis(gears_model.adata, test_res)
    non_dropout = non_dropout_analysis(gears_model.adata, test_res)

    # 将每个测试扰动条件映射到其泛化类别（combo_seen0/1/2 等）。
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

    # 每一行对应一个测试扰动条件，并保留它的全部官方评价指标。
    per_condition_df = pd.DataFrame.from_records(records)
    per_condition_df.to_csv(run_dir / 'per_condition_metrics.csv', index=False)

    # --------------------------------------------------
    # 7. 按 subgroup 汇总测试指标
    # --------------------------------------------------
    # 按扰动条件等权平均，与官方 train() 中 subgroup 汇总方式一致；
    # 不是将全部单细胞直接混合后计算一次整体 MSE。
    metric_names = [
        'mse', 'pearson', 'mse_de', 'pearson_de',
        'pearson_delta',
        'frac_opposite_direction_top20_non_dropout',
        'frac_sigma_below_1_non_dropout',
        'mse_top20_de_non_dropout',
        # 额外保存 Top 20 DE 的表达变化 Pearson，供后续研究使用（非 Figure 2f 主指标）：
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

    # 重点关注 mse_top20_de_non_dropout：Figure 2f 采用的 MSE 指标。
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(run_dir / 'subgroup_metrics.csv', index=False)

    # --------------------------------------------------
    # 8. 保存每个扰动条件的平均预测和真实表达向量
    # --------------------------------------------------
    # 后续可用来绘制表达变化图、计算额外指标，减少重复推理。
    # 注意这里只保存各条件的均值，并非所有单细胞级别的预测。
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
    # 9. 记录实验参数，方便核对不同 seed 的可比性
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

    print('\n本地结果已保存至:', run_dir)
    print('\n各测试类别的 Top 20 DE MSE:')
    print(summary_df[['category', 'n_conditions',
                      'mse_top20_de_non_dropout']].to_string(index=False))


if __name__ == '__main__':
    main()
