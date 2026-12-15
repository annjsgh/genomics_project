"""Matched evaluation and plots, with 2/2 Seen as the primary reporting scope."""
from features import HERE, lcd
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCOPES={"combo_seen2":"2/2 Seen", "all_test_pairs":"All test doubles",
        "combo_seen1":"1/2 Seen", "combo_seen0":"0/2 Seen", "additive_subset":"Additive-eligible test doubles"}
NAMES={"additive_gears":"Additive + GEARS", "residual_mlp":"Original MLP residual",
       "mlp_state":"MLP + Additive State", "iterative_residual":"Iterative residual",
       "residual_ridge":"Original Ridge", "residual_kernel_ridge":"Original RBF Kernel Ridge",
       "ridge_state":"Ridge + Additive State", "kernel_ridge_state":"RBF Kernel Ridge + Additive State",
       "ridge_pair":"Ridge / same frozen pair only", "kernel_ridge_pair":"RBF / same frozen pair only"}
SCORES=lcd.existing_eval.SCORES


def report():
    out=HERE/"report_results"
    data=pd.read_csv(out/"per_condition_metrics.csv")
    if data.duplicated(["model","seed","condition"]).any() or not np.isfinite(data[SCORES]).all().all():
        raise ValueError("Duplicate or nonfinite scores")
    if not data.condition.map(lcd.existing.is_pair).all():
        raise ValueError("Only test doubles may be compared")
    old=pd.read_csv(lcd.LEGACY/"report_results/per_condition_metrics.csv")
    old_each=pd.read_csv(lcd.LEGACY/"report_results/comparison_each_seed.csv")
    rows,counts=[],[]
    for seed in range(1,6):
        base=data.loc[data.seed.eq(seed)&data.model.eq("additive_gears")]
        pairs=set(base.condition)
        cat=base.set_index("condition").category.to_dict()
        if pairs!=set(old.loc[old.seed.eq(seed)&old.model.eq("additive_gears"),"condition"]):
            raise ValueError("Original test split changed")
        eligible=set(old.loc[old.seed.eq(seed)&old.model.eq("additive"),"condition"])
        scopes=dict(all_test_pairs=pairs,additive_subset=eligible,
                    **{c:{p for p in pairs if cat[p]==c} for c in ["combo_seen2","combo_seen1","combo_seen0"]})
        counts.append(dict(seed=seed,**{s:len(p) for s,p in scopes.items()}))
        for model in NAMES:
            frame=data.loc[data.seed.eq(seed)&data.model.eq(model)]
            if set(frame.condition)!=pairs or frame.set_index("condition").category.to_dict()!=cat:
                raise ValueError("Methods use different test pairs or categories")
            for scope,expected in scopes.items():
                part=frame.loc[frame.condition.isin(expected)]
                rows.append(dict(scope=scope,seed=seed,model=model,complete=bool(expected),
                    n_conditions=len(part),n_expected=len(expected),**part[SCORES].mean().to_dict()))
    each=pd.DataFrame(rows)
    denominator=old_each.loc[old_each.model.eq("no_change"),["scope","seed","mse_top20_de_non_dropout"]].rename(
        columns={"mse_top20_de_non_dropout":"no_change_mse"})
    each=each.merge(denominator,on=["scope","seed"],validate="many_to_one",how="left")
    if not each.no_change_mse.gt(0).all():
        raise ValueError("Missing matched No-change denominator")
    each["normalized_mse"]=each.mse_top20_de_non_dropout/each.no_change_mse
    summary=each.groupby(["scope","model"])[SCORES+["normalized_mse"]].agg(["mean","std"])
    summary.columns=[f"{m}_{s}" for m,s in summary.columns]
    summary=summary.join(each.groupby(["scope","model"]).agg(n_seeds=("seed","nunique"),
        n_conditions_min=("n_conditions","min"),n_conditions_max=("n_conditions","max"))).reset_index()
    summary["label"]=summary.model.map(NAMES)
    each.to_csv(out/"comparison_each_seed.csv",index=False)
    summary.to_csv(out/"comparison_summary.csv",index=False)
    pd.DataFrame(counts).to_csv(out/"split_counts.csv",index=False)
    focus=summary.loc[summary.scope.eq("combo_seen2")].set_index("model").loc[list(NAMES)].reset_index()
    focus.to_csv(out/"focus_seen2.csv",index=False)
    each.loc[each.scope.eq("combo_seen2")].to_csv(out/"focus_seen2_each_seed.csv",index=False)
    comparisons=[]
    for model,matched in [("ridge_state","ridge_pair"),("kernel_ridge_state","kernel_ridge_pair")]:
        for reference in ["additive_gears","mlp_state",matched,
                          "residual_ridge" if model=="ridge_state" else "residual_kernel_ridge"]:
            candidate=each.loc[each.scope.eq("combo_seen2")&each.model.eq(model)].set_index("seed")
            baseline=each.loc[each.scope.eq("combo_seen2")&each.model.eq(reference)].set_index("seed")
            diff=candidate.mse_top20_de_non_dropout-baseline.mse_top20_de_non_dropout
            comparisons.append(dict(model=model,reference=reference,
                mse_absolute_change=float(diff.mean()),
                relative_reduction_percent=float(100*(1-candidate.mse_top20_de_non_dropout.mean()/baseline.mse_top20_de_non_dropout.mean())),
                improved_splits=int(diff.lt(0).sum()),total_splits=len(diff)))
    pd.DataFrame(comparisons).to_csv(out/"paired_seen2_comparisons.csv",index=False)
    pd.DataFrame([dict(model=m,label=n,kind="new_readout" if m.endswith(("_state","_pair")) and m not in ["mlp_state"] else "reused_reference")
                  for m,n in NAMES.items()]).to_csv(out/"method_catalog.csv",index=False)
    plot(summary,out)
    print(focus[["label","mse_top20_de_non_dropout_mean","mse_mean",
        "pearson_delta_top20_de_non_dropout_mean","r2_delta_top20_de_non_dropout_mean"]].to_string(index=False),flush=True)


def plot(summary,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False})
    models=["additive_gears","mlp_state","residual_ridge","residual_kernel_ridge","ridge_state","kernel_ridge_state"]
    labels=["Additive +\nGEARS","MLP +\nState","Original\nRidge","Original\nRBF","Ridge +\nState","RBF +\nState"]
    colors=["#24988C","#D59B47","#999999","#67A9CF","#9467BD","#557CAD"]
    metrics=[("normalized_mse","Normalized top-20 DE MSE"),
             ("pearson_delta_top20_de_non_dropout","Top20 DE Pearson r"),
             ("r2_delta_top20_de_non_dropout","Top20 DE R\u00b2")]
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    for scope in ["combo_seen2","all_test_pairs","additive_subset"]:
        frame=summary.loc[summary.scope.eq(scope)].set_index("model").loc[models]
        fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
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
        fig.suptitle(f"Norman | {SCOPES[scope]} | mean \u00b1 sample SD")
        for suffix in ["png","pdf"]:
            fig.savefig(figures/f"{scope}.{suffix}",dpi=260,bbox_inches="tight")
        plt.close(fig)
