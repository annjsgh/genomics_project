"""Matched test-double metrics and bar charts; historical results are read-only references."""
from experiment_data import HERE, SEEDS, METHODS, FUSIONS, lcd
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCOPES = {"combo_seen2":"2/2 Seen","all_test_pairs":"All test doubles",
          "combo_seen1":"1/2 Seen","combo_seen0":"0/2 Seen","additive_subset":"Additive-eligible test doubles"}
FEATURE_NAMES = {"state_only":"State only","genept_depmap":"GenePT + DepMap",
                 "genept":"GenePT","depmap":"DepMap"}
METHOD_NAMES = {"kernel_ridge":"RBF Kernel Ridge","mlp":"MLP"}
SCORES = lcd.existing_eval.SCORES


def names():
    result = {"additive_gears":"Additive + GEARS","residual_mlp":"Original MLP residual",
              "residual_kernel_ridge":"Original RBF residual","mlp_state":"Original MLP + State (joint training)"}
    for fusion in ["state_only",*FUSIONS]:
        for method in METHODS:
            result[f"{method}__{fusion}"] = f"{METHOD_NAMES[method]} + State | {FEATURE_NAMES[fusion]}"
    for fusion in FUSIONS:
        for method in METHODS:
            result[f"historical32__{method}__{fusion}"] = f"Historical PCA32 {METHOD_NAMES[method]} | {FEATURE_NAMES[fusion]} (no state)"
    return result


def report(run):
    out = run / "report_results"
    data = pd.read_csv(out/"per_condition_metrics.csv")
    labels = names()
    if data.duplicated(["model","seed","condition"]).any() or not np.isfinite(data[SCORES]).all().all():
        raise ValueError("Invalid or duplicate evaluation rows")
    old = pd.read_csv(lcd.LEGACY/"report_results/per_condition_metrics.csv")
    old_each = pd.read_csv(lcd.LEGACY/"report_results/comparison_each_seed.csv")
    rows, counts = [], []
    for seed in SEEDS:
        base = data.loc[data.model.eq("additive_gears") & data.seed.eq(seed)]
        pairs = set(base.condition)
        cat = base.set_index("condition").category.to_dict()
        if pairs!=set(old.loc[old.seed.eq(seed)&old.model.eq("additive_gears"),"condition"]):
            raise ValueError("Original test double scope changed")
        scopes = dict(all_test_pairs=pairs,additive_subset=set(old.loc[old.seed.eq(seed)&old.model.eq("additive"),"condition"]),
                      **{c:{p for p in pairs if cat[p]==c} for c in ["combo_seen2","combo_seen1","combo_seen0"]})
        counts.append(dict(seed=seed,**{s:len(p) for s,p in scopes.items()}))
        for model in labels:
            frame = data.loc[data.seed.eq(seed)&data.model.eq(model)]
            if set(frame.condition)!=pairs or frame.set_index("condition").category.to_dict()!=cat:
                raise ValueError(f"Unmatched test pairs/categories: {model}/seed{seed}")
            for scope,expected in scopes.items():
                part = frame.loc[frame.condition.isin(expected)]
                rows.append(dict(scope=scope,seed=seed,model=model,complete=bool(expected),
                    n_conditions=len(part),n_expected=len(expected),**part[SCORES].mean().to_dict()))
    each = pd.DataFrame(rows)
    denominator = old_each.loc[old_each.model.eq("no_change"),["scope","seed","mse_top20_de_non_dropout"]].rename(
        columns={"mse_top20_de_non_dropout":"no_change_mse"})
    each = each.merge(denominator,on=["scope","seed"],how="left",validate="many_to_one")
    if not each.no_change_mse.gt(0).all():
        raise ValueError("Missing matched No-change reference")
    each["normalized_mse"] = each.mse_top20_de_non_dropout / each.no_change_mse
    summary = each.groupby(["scope","model"])[SCORES+["normalized_mse"]].agg(["mean","std"])
    summary.columns = [f"{m}_{s}" for m,s in summary.columns]
    summary = summary.join(each.groupby(["scope","model"]).agg(n_seeds=("seed","nunique"),
        n_conditions_min=("n_conditions","min"),n_conditions_max=("n_conditions","max"))).reset_index()
    summary["label"] = summary.model.map(labels)
    each.to_csv(out/"comparison_each_seed.csv",index=False)
    summary.to_csv(out/"comparison_summary.csv",index=False)
    pd.DataFrame(counts).to_csv(out/"split_counts.csv",index=False)
    focus = summary.loc[summary.scope.eq("combo_seen2")].set_index("model").loc[list(labels)].reset_index()
    focus.to_csv(out/"focus_seen2.csv",index=False)
    each.loc[each.scope.eq("combo_seen2")].to_csv(out/"focus_seen2_each_seed.csv",index=False)
    comparisons = []
    for scope in SCOPES:
        for fusion in FUSIONS:
            for method in METHODS:
                model = f"{method}__{fusion}"
                refs = [f"{method}__state_only","additive_gears","mlp_state",
                        "residual_kernel_ridge" if method=="kernel_ridge" else "residual_mlp",
                        f"historical32__{method}__{fusion}"]
                candidate = each.loc[each.scope.eq(scope)&each.model.eq(model)].set_index("seed")
                for reference in refs:
                    baseline = each.loc[each.scope.eq(scope)&each.model.eq(reference)].set_index("seed")
                    delta = candidate.mse_top20_de_non_dropout-baseline.mse_top20_de_non_dropout
                    comparisons.append(dict(scope=scope,model=model,reference=reference,
                        mse_absolute_change=float(delta.mean()),relative_reduction_percent=float(
                            100*(1-candidate.mse_top20_de_non_dropout.mean()/baseline.mse_top20_de_non_dropout.mean())),
                        improved_splits=int(delta.lt(0).sum()),total_splits=len(delta)))
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(out/"paired_comparisons.csv",index=False)
    comparisons.loc[comparisons.scope.eq("combo_seen2")].to_csv(out/"paired_seen2_comparisons.csv",index=False)
    pd.DataFrame([dict(model=m,label=n,kind="historical_reference" if m.startswith("historical32") or "__" not in m
                      else "reused_matched_reference" if m=="kernel_ridge__state_only" else "new_readout")
                  for m,n in labels.items()]).to_csv(out/"method_catalog.csv",index=False)
    plot(summary,out)
    print(focus[["label","mse_top20_de_non_dropout_mean","mse_mean",
        "pearson_delta_top20_de_non_dropout_mean","r2_delta_top20_de_non_dropout_mean"]].to_string(index=False),flush=True)


def plot(summary,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False})
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    colors = ["#24988C","#999999","#D29A4A","#9467BD","#557CAD"]
    metrics = [("normalized_mse","Normalized top-20 DE MSE"),
               ("pearson_delta_top20_de_non_dropout","Top20 DE Pearson r"),
               ("r2_delta_top20_de_non_dropout","Top20 DE R\u00b2")]
    for scope in ["combo_seen2","all_test_pairs","additive_subset"]:
        for method in METHODS:
            models = ["additive_gears"]+[f"{method}__{f}" for f in ["state_only",*FUSIONS]]
            labels = ["Additive +\nGEARS","State only","GenePT +\nDepMap","GenePT","DepMap"]
            frame = summary.loc[summary.scope.eq(scope)].set_index("model").loc[models]
            fig,axes = plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
            for ax,(metric,ylabel) in zip(axes,metrics):
                ax.bar(range(len(models)),frame[metric+"_mean"],yerr=frame[metric+"_std"],
                       width=.65,capsize=3,color=colors)
                ax.set_xticks(range(len(models)),labels,fontsize=8)
                ax.set_ylabel(ylabel)
                ax.set_axisbelow(True)
                ax.grid(axis="y",alpha=.15)
                if metric=="normalized_mse":
                    ax.axhline(1,color="#6685CA",linestyle="--",linewidth=1)
                    ax.set_ylim(bottom=0)
            fig.suptitle(f"Norman | {SCOPES[scope]} | {METHOD_NAMES[method]} + Additive State | mean \u00b1 sample SD")
            for suffix in ["png","pdf"]:
                fig.savefig(figures/f"{method}_{scope}.{suffix}",dpi=260,bbox_inches="tight")
            plt.close(fig)
