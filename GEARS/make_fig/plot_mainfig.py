"""从本地 GEARS + No-Perturb 实验结果复现 Figure 2f 风格的图。

将文件放在 GEARS/demo/ 目录，运行：python plot_fig2f_local.py
需要的 CSV：results/norman/{gears,no_perturb}_seed{1,2,3}/subgroup_metrics.csv
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results' / 'norman'
SEEDS = (1, 2, 3, 4, 5)
MODELS = ('gears', 'no_perturb')
METRIC = 'mse_top20_de_non_dropout'
CATEGORIES = ('combo_seen2', 'combo_seen1', 'combo_seen0')
DISPLAY_NAMES = {'combo_seen2': '2/2 Seen',
                 'combo_seen1': '1/2 Seen',
                 'combo_seen0': '0/2 Seen'}


def main():
    # 1. 读取subgroup_metrics.csv
    frames = []
    for seed in SEEDS:
        for model in MODELS:
            path = RESULTS_DIR / f'{model}_seed{seed}' / 'subgroup_metrics.csv'
            if not path.is_file():
                raise FileNotFoundError(f'缺少结果文件：{path}')
            df = pd.read_csv(path)
            if not {'category', METRIC}.issubset(df.columns):
                raise ValueError(f'{path} 缺少 category 或 {METRIC} 列')
            df = df.loc[df['category'].isin(CATEGORIES), ['category', METRIC]].copy()
            if len(df) != len(CATEGORIES) or df['category'].duplicated().any():
                raise ValueError(f'{path} 中三类双基因结果缺失或重复')
            if not np.isfinite(df[METRIC].to_numpy(dtype=float)).all():
                raise ValueError(f'{path} 中的 MSE 存在 NaN 或无穷大')
            df['seed'] = seed
            df['model'] = model
            frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    # 2. 与原论文 Fig2f.ipynb 一致：每个类别共享 No-Perturb 跨 seed 平均 MSE
    no_change_mean = (raw.loc[raw['model'] == 'no_perturb']
                        .groupby('category')[METRIC].mean())
    if (no_change_mean <= 0).any():
        raise ValueError('No-Perturb MSE 必须为正，才能计算归一化误差')
    raw['no_perturb_mean_mse'] = raw['category'].map(no_change_mean)
    raw['normalized_mse'] = raw[METRIC] / raw['no_perturb_mean_mse']
    raw = raw.sort_values(['category', 'model', 'seed'])
    raw.to_csv(RESULTS_DIR / 'fig2f_normalized_each_seed.csv', index=False)

    # 3. 汇总 3 个 GEARS split 的均值、标准差及 95% t 置信区间
    gears = raw.loc[raw['model'] == 'gears']
    rows = []
    for category in CATEGORIES:
        values = gears.loc[gears['category'] == category, 'normalized_mse'].to_numpy()
        n = len(values)
        mean = float(values.mean())
        sd = float(values.std(ddof=1)) if n > 1 else float('nan')
        ci_half = float(t.ppf(0.975, df=n - 1) * sd / np.sqrt(n)) if n > 1 else float('nan')
        rows.append({'category': category, 'label': DISPLAY_NAMES[category],
                     'n_splits': n, 'normalized_mse_mean': mean,
                     'normalized_mse_sd': sd,
                     'ci95_lower': mean - ci_half, 'ci95_upper': mean + ci_half,
                     'no_change_mean_mse': float(no_change_mean[category])})
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / 'fig2f_summary.csv', index=False)

    # 4. Figure 2f 风格的简化图：GEARS 均值±95%CI、各 seed 点、No-Perturb=1
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CATEGORIES))
    y = summary['normalized_mse_mean'].to_numpy()

    yerr = (
        summary['ci95_upper']
        - summary['normalized_mse_mean']
    ).to_numpy()

    # 统一颜色
    GEARS_COLOR = "#C53E50"      # 橙色：GEARS
    BASELINE_COLOR = '#377EB8'   # 蓝色：No-Perturb

    # GEARS：均值和 95% 置信区间
    ax.errorbar(
        x, y,
        yerr=yerr,
        fmt='o',
        color=GEARS_COLOR,
        ecolor=GEARS_COLOR,
        capsize=5,
        markersize=8,
        linewidth=1.5,
        label='GEARS (mean ± 95% CI)'
    )

    # Individual splits：与 GEARS 使用相同颜色
    for i, category in enumerate(CATEGORIES):
        values = gears.loc[
            gears['category'] == category,
            'normalized_mse'
        ].to_numpy()

        ax.scatter(
            np.full(len(values), x[i] + 0.10),
            values,
            color=GEARS_COLOR,
            alpha=0.45,
            s=28,
            label='Individual splits' if i == 0 else None
        )

    # No-Perturb：蓝色虚线
    ax.axhline(
        1,
        color=BASELINE_COLOR,
        linestyle='--',
        linewidth=1.5,
        label='No-Perturb (reference)'
    )

    # 坐标轴
    ax.set_xticks(
        x,
        [DISPLAY_NAMES[c] for c in CATEGORIES]
    )

    ax.set_xlabel('Generalization category')
    ax.set_ylabel('Normalized MSE of Top 20 DE Genes')
    ax.set_title('Norman | GEARS vs No-Perturb | 3 random splits')

    ax.spines[['top', 'right']].set_visible(False)

    # 将图例放到整个图形的下方，避免遮挡数据
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False
    )

    # 为底部图例留出空间
    fig.subplots_adjust(bottom=0.25)

    # 保存
    fig.savefig(
        RESULTS_DIR / 'fig2f_gears_only.png',
        dpi=300,
        bbox_inches='tight'
    )

    fig.savefig(
        RESULTS_DIR / 'fig2f_gears_only.svg',
        bbox_inches='tight'
    )

    plt.show()


    print('\n按类别的最终结果（GEARS）：')
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\n图及 CSV 已保存到：{RESULTS_DIR}')


if __name__ == '__main__':
    main()
