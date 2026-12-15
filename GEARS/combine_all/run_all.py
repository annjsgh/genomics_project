"""Five-split external-embedding residual readouts on unchanged frozen additive states."""
import sys
sys.dont_write_bytecode = True
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiment_data import HERE, LCD, SEEDS, METHODS, FUSIONS, frozen, classical, lcd
from experiment_data import assert_locked, external_features, extract, snapshot
from learn import fit_mlp, predict


def evaluate(run, dimensions):
    assert_locked(run)
    records = []
    nd = lcd.existing_eval.metric_metadata()
    for seed in SEEDS:
        bundle = frozen.encoder_for(seed)
        views = external_features(seed, *dimensions)
        data, truth, category = lcd.existing_eval.test_data(seed)
        inputs = extract(data, bundle, views)
        np.savez_compressed(run / f"features/seed{seed}/test.npz", conditions=data["conditions"], **inputs)
        for fusion in ["state_only", *FUSIONS]:
            for method in METHODS:
                model = f"{method}__{fusion}"
                root = run / f"results/{model}/seed{seed}"
                with threadpool_limits(limits=4):
                    residual = predict(root, inputs[fusion])
                prediction = data["base_prediction"] + residual
                rows = [dict(model=model, seed=seed, condition=p, category=category[p],
                    **lcd.existing_eval.score(prediction[i], truth[i], data["metric_control_mean"], nd[p]))
                    for i,p in enumerate(data["conditions"])]
                records.extend(rows)
                scores = pd.DataFrame(rows)
                scores.to_csv(root / "per_condition_metrics.csv", index=False)
                scores.groupby("category")[lcd.existing_eval.SCORES].mean().join(
                    scores.groupby("category").size().rename("n_conditions")).to_csv(root / "subgroup_metrics.csv")
                np.savez_compressed(root / "condition_means.npz", conditions=data["conditions"],
                    gene_names=data["gene_names"], base_prediction=data["base_prediction"],
                    pred_mean=prediction, predicted_residual=residual, truth_mean=truth,
                    control_mean=data["metric_control_mean"])
                lcd.dump(root / "evaluation.json", dict(status="complete", n_test_pairs=len(rows),
                    selection_locked_before_test=True, test_metrics=scores[lcd.existing_eval.SCORES].mean().to_dict()))
        print(f"TEST seed{seed}: eight heads, {len(truth)} test doubles", flush=True)
    # Read historical test metrics only after every current training decision is fixed.
    references = [(lcd.LEGACY / "report_results/per_condition_metrics.csv",
                   ["additive_gears", "residual_mlp", "residual_kernel_ridge"]),
                  (LCD / "report_results/per_condition_metrics.csv", ["mlp_state"])]
    for path, names in references:
        frame = pd.read_csv(path)
        records.extend(frame.loc[frame.model.isin(names)].to_dict("records"))
    old = pd.read_csv(HERE.parent / "new_embeddings/experiments/pca_32/report_results/per_condition_metrics.csv")
    for fusion in FUSIONS:
        for method in METHODS:
            previous = f"gears_{fusion}__{method}"
            part = old.loc[old.model.eq(previous)].copy()
            if part.empty:
                raise ValueError(f"Missing historical external-feature reference: {previous}")
            part["model"] = f"historical32__{method}__{fusion}"
            records.extend(part.to_dict("records"))
    pd.DataFrame(records)[["model","seed","condition","category"] + lcd.existing_eval.SCORES].to_csv(
        run / "report_results/per_condition_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--genept-dim", type=int, default=32)
    parser.add_argument("--depmap-dim", type=int, default=32)
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-residual", type=float, default=.01)
    parser.add_argument("--train-seed", type=int, default=0)
    args = parser.parse_args()
    name = args.run_name or f"pca_g{args.genept_dim}_d{args.depmap_dim}"
    if Path(name).name != name or name in [".", ".."]:
        raise ValueError("Run name must be a single directory name")
    run = HERE / "experiments" / name
    run.mkdir(parents=True, exist_ok=True)
    out = run / "report_results"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    config = dict(seeds=SEEDS, methods=METHODS, fusions=["state_only", *FUSIONS],
        genept_dim=args.genept_dim, depmap_dim=args.depmap_dim,
        mlp=dict(hidden_dim=64, hidden_layers=2, zero_output=True, epochs=args.epochs,
            patience=args.patience, minimum_epochs=20, batch_size=args.batch_size, lr=args.lr,
            weight_decay=.01, lambda_residual=args.lambda_residual, train_seed=args.train_seed,
            cosine_schedule=True, gradient_clip=1.),
        rbf_alpha=frozen.ALPHAS["kernel_ridge"], rbf_gamma_factors=frozen.GAMMA_FACTORS,
        inputs="frozen [z0,p_AB] plus symmetric sum/product/absolute-difference of external tokens with availability flag",
        reference_encoder="unchanged existing LCD MLP-state selection per split",
        target="unchanged cached truth_mean minus Additive+GEARS base_prediction",
        selection="validation all-gene residual MSE; zero correction included",
        frozen_gears=True, frozen_encoder=True, frozen_interaction_projection=True,
        state_only_rbf="reuse exact previous RBF-state checkpoint",
        state_only_mlp="new matched frozen-feature MLP; historical joint MLP-state also reported")
    record_path = run / "experiment.json"
    if record_path.exists():
        if not args.resume:
            raise FileExistsError("Experiment exists; use --resume")
        record = lcd.read_json(record_path)
        if record["config"] != config:
            raise ValueError("Resume configuration changed")
        lcd.verify_sources(record["source_hashes"])
        if record.get("selection_locked"):
            evaluate(run, (args.genept_dim, args.depmap_dim))
            from reporting import report
            report(run)
            return
    else:
        record = dict(config=config, selection_locked=False,
                      source_hashes=snapshot(args.genept_dim,args.depmap_dim))
        lcd.dump(record_path,record)
    selected, locked = [], {}
    for seed in SEEDS:
        train, val, manifest = lcd.training_data(seed)
        bundle = frozen.encoder_for(seed)
        views = external_features(seed,args.genept_dim,args.depmap_dim)
        tx, vx = extract(train,bundle,views), extract(val,bundle,views)
        de = lcd.val_de_indices(val["conditions"])
        feature_dir = run / f"features/seed{seed}"
        feature_dir.mkdir(parents=True,exist_ok=True)
        for part,data,inputs in [("train",train,tx),("val",val,vx)]:
            np.savez_compressed(feature_dir / f"{part}.npz",conditions=data["conditions"],**inputs)
        lcd.dump(feature_dir / "source.json", dict(
            state={k:v for k,v in bundle.items() if k!="model"},
            external={v:dict(path=views[v]["path"],sha256=lcd.digest(views[v]["path"]),
                dimension=views[v]["embeddings"].shape[1],n_available=int(views[v]["available"].sum()),
                n_fit_genes=len(views[v]["fit_genes"])) for v in views}))
        for path in feature_dir.iterdir():
            if path.name!="test.npz":
                locked[str(path.relative_to(run))] = lcd.digest(path)
        for fusion in ["state_only",*FUSIONS]:
            for method in METHODS:
                model = f"{method}__{fusion}"
                root = run / f"results/{model}/seed{seed}"
                root.mkdir(parents=True,exist_ok=True)
                if (root/"run_info.json").exists():
                    info = lcd.read_json(root/"run_info.json")
                    if lcd.digest(root/info["checkpoint"])!=info["checkpoint_sha256"]:
                        raise ValueError("Saved checkpoint changed")
                elif method=="kernel_ridge" and fusion=="state_only":
                    source = LCD / f"RBF_and_ridge/results/kernel_ridge_state/seed{seed}"
                    for file in ["checkpoint.pkl","training_history.csv","train.log"]:
                        shutil.copyfile(source/file,root/file)
                    info = lcd.read_json(source/"run_info.json")
                    info.update(checkpoint="checkpoint.pkl",reused=True,reused_from=str(source))
                elif method=="kernel_ridge":
                    with threadpool_limits(limits=4):
                        info = classical.fit(root,method,tx[fusion],train["residual"],vx[fusion],val["residual"],de)
                    info.update(checkpoint="checkpoint.pkl",reused=False)
                else:
                    info = fit_mlp(root,tx[fusion],train["residual"],vx[fusion],val["residual"],args)
                    info.update(reused=False)
                info.update(seed=seed,model=model,fusion=fusion,status="trained",method=method,
                    source_encoder=bundle["checkpoint"],source_encoder_sha256=bundle["checkpoint_sha256"],
                    latent_dim=bundle["config"]["latent_dim"],fit_file_hashes=manifest["fit_file_hashes"],
                    n_train_pairs=len(train["conditions"]),n_val_pairs=len(val["conditions"]),
                    test_labels_accessed_during_fit=False,frozen_gears=True,frozen_encoder=True,
                    frozen_interaction_projection=True,external_fit_training_genes_only=True)
                info["checkpoint_sha256"] = lcd.digest(root/info["checkpoint"])
                lcd.dump(root/"run_info.json",info)
                selected.append(dict(model=model,seed=seed,method=method,fusion=fusion,
                    latent_dim=info["latent_dim"],input_dim=info["input_dim"],reused=info["reused"],
                    best_candidate=info.get("best_candidate",f"epoch={info.get('best_epoch')}"),
                    val_mse=info["best_val_residual_mse"],elapsed_seconds=info["elapsed_seconds"]))
                for file in [info["checkpoint"],"training_history.csv","train.log","run_info.json"]:
                    locked[str((root/file).relative_to(run))] = lcd.digest(root/file)
                print(f"FIT {model}/seed{seed}: val={info['best_val_residual_mse']:.8f}; reused={info['reused']}",flush=True)
    selection_path = out/"selection_summary.csv"
    pd.DataFrame(selected).to_csv(selection_path,index=False)
    locked[str(selection_path.relative_to(run))] = lcd.digest(selection_path)
    lcd.verify_sources(record["source_hashes"])
    record.update(selection_locked=True,n_readouts=len(selected),locked_artifacts=locked,
                  newly_fitted_readouts=sum(not r["reused"] for r in selected))
    lcd.dump(record_path,record)
    evaluate(run,(args.genept_dim,args.depmap_dim))
    from reporting import report
    report(run)
    lcd.verify_sources(record["source_hashes"])
    print("DONE:",out,flush=True)


if __name__=="__main__":
    main()
