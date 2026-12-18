"""Check the published reporting cohorts, formulas, aliases, and Markdown values."""
import numpy as np
import pandas as pd

import unified_reporting as U


def verify():
    report = U.load_report()
    p, e = report.per_condition, report.each_seed
    counts = report.counts.pivot(index="seed", columns="scope", values="n_pairs")
    assert counts.all_test_pairs.tolist() == [71, 80, 74, 74, 77]
    assert counts.combo_seen2.tolist() == [19, 16, 19, 18, 18]
    assert counts.additive_subset.tolist() == [15, 15, 9, 12, 13]
    assert counts[["combo_seen0", "combo_seen1", "combo_seen2"]].sum(axis=1).equals(counts.all_test_pairs)
    assert not p.duplicated(["model", "seed", "pair"]).any()
    assert p.pair.map(U.pair_key).equals(p.pair)

    # All complete methods have exactly the same double test cohort, not a
    # method-specific intersection. Only observed Additive is intentionally partial.
    for seed in U.SEEDS:
        cohort = set(p.loc[p.seed.eq(seed) & p.model.eq("no_change"), "pair"])
        for model, f in p.loc[p.seed.eq(seed)].groupby("model"):
            if model == "additive":
                assert set(f.pair) < cohort
            else:
                assert set(f.pair) == cohort
        expected = e.loc[e.seed.eq(seed) & e.scope.eq("all_test_pairs") & e.GI.eq("All")]
        assert expected.n_expected.eq(len(cohort)).all()

    complete = e.loc[e.complete]
    assert complete.n_conditions.eq(complete.n_expected).all()
    np.testing.assert_array_equal(
        complete.loc[complete.model.eq("no_change"), U.NMSE],
        np.ones(complete.model.eq("no_change").sum()),
    )
    np.testing.assert_allclose(complete[U.NMSE], complete[U.RAW] / complete.no_change_mse,
                               rtol=1e-14, atol=0)
    assert e.loc[~e.complete, list(U.METRICS)].isna().all().all()

    # Independently reconstruct all-test/GI denominators and condition means.
    nc = p.loc[p.model.eq("no_change"), ["seed", "pair", U.RAW]].rename(columns={U.RAW: "nc"})
    paired = p.merge(nc, on=["seed", "pair"], validate="many_to_one")
    for gi in ("All", *U.GI_CLASSES):
        f = paired if gi == "All" else paired.loc[paired.GI.eq(gi)]
        direct = f.groupby(["seed", "model"])[[U.RAW, "nc"]].mean()
        saved = complete.loc[complete.scope.eq("all_test_pairs") & complete.GI.eq(gi)].set_index(["seed", "model"])
        direct = direct.loc[saved.index]
        np.testing.assert_allclose(saved[U.NMSE], direct[U.RAW] / direct.nc, rtol=1e-14, atol=0)

    # Official Seen2 and strict observed-single eligibility must stay distinct.
    for gi in ("Synergy", "Suppression"):
        all_ss = report.recovery_each_seed.query("scope == 'all_test_pairs' and GI == @gi")
        seen_ss = report.recovery_each_seed.query("scope == 'combo_seen2' and GI == @gi")
        cols = ["seed", "model", "n_pairs", "hits", "recovery_pct"]
        pd.testing.assert_frame_equal(all_ss[cols].reset_index(drop=True), seen_ss[cols].reset_index(drop=True))
    for alias, canonical in U.ALIASES.items():
        for scope in ("all_test_pairs", "combo_seen2"):
            v = report.values([alias, canonical], scope)
            np.testing.assert_array_equal(v[alias], v[canonical])

    doc = (U.ROOT.parent / "all_experiment.md").read_text(encoding="utf-8")
    for model in U.EXPERIMENTS:
        for scope in ("all_test_pairs", "combo_seen2"):
            row = report.row(model, scope)
            if row[U.NMSE + "_count"]:
                value = f"{row[U.NMSE + '_mean']:.5f} ± {row[U.NMSE + '_std']:.5f}"
                assert value in doc, (model, scope, value)
    print(f"Verified {p.model.nunique()} canonical methods, {len(p):,} condition predictions, 5 official splits.")
    print("Double cohorts, matched normalization, GI groups, Seen2, recovery, aliases and Markdown: PASS")


if __name__ == "__main__":
    verify()
