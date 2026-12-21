"""Consistency of the tracked predictions and result tables."""
import re

import numpy as np
import pandas as pd
import pytest

PROB_COLS = ["p_normal", "p_smoke", "p_fire"]


def prediction_files(root):
    return sorted((root / "outputs" / "preds").glob("*/seed*/*.csv"))


def test_there_are_predictions(root):
    assert len(prediction_files(root)) >= 20


@pytest.mark.parametrize("subset", ["val", "test"])
def test_predictions_cover_their_subset(root, manifest, subset):
    for path in prediction_files(root):
        split, sub = path.stem.rsplit("_", 1)
        if sub != subset:
            continue
        pr = pd.read_csv(path)
        expected = manifest.loc[manifest[split] == subset, ["file", "label"]]
        assert set(pr["file"]) == set(expected["file"]), path
        labels = pr.set_index("file")["label"]
        assert (labels.loc[expected["file"]].to_numpy() == expected["label"].to_numpy()).all(), path


def test_probabilities_are_valid(root):
    for path in prediction_files(root):
        p = pd.read_csv(path)[PROB_COLS].to_numpy()
        assert (p >= 0).all() and (p <= 1).all(), path
        assert np.allclose(p.sum(axis=1), 1, atol=1e-3), path


def test_main_results_match_predictions(root):
    from evaluate import macro_f1
    res = pd.read_csv(root / "outputs" / "tables" / "results_main.csv")
    for r in res.itertuples():
        paths = sorted((root / "outputs" / "preds" / r.model).glob(f"seed*/{r.split}_test.csv"))
        assert len(paths) == r.seeds, (r.model, r.split)
        f1s = []
        for path in paths:
            pr = pd.read_csv(path)
            f1s.append(macro_f1(pr["label"].to_numpy(), pr[PROB_COLS].to_numpy().argmax(1)))
            assert round(f1s[-1], 4) == pytest.approx(getattr(r, f"f1_{path.parent.name}"), abs=1e-4), path
        assert round(np.mean(f1s), 4) == pytest.approx(r.macro_f1, abs=1e-4), (r.model, r.split)
        assert r.ci_lo <= r.macro_f1 <= r.ci_hi


def test_per_class_f1_average_to_the_main_macro_f1(root):
    main = pd.read_csv(root / "outputs" / "tables" / "results_main.csv").set_index(["model", "split"])
    pc = pd.read_csv(root / "outputs" / "tables" / "results_per_class.csv")
    classes = pc[pc["class"] != "macro"]
    assert set(classes["class"]) == {"normal", "smoke", "fire"}
    for (model, split), part in classes.groupby(["model", "split"]):
        assert len(part) == 3, (model, split)
        assert part["f1"].mean() == pytest.approx(main.loc[(model, split), "macro_f1"], abs=1e-3), (model, split)
        for _, r in part.iterrows():
            assert r["recall"] == pytest.approx(main.loc[(model, split), f"recall_{r['class']}"], abs=1e-4), (model, split)
    macro = pc[pc["class"] == "macro"].set_index(["model", "split"])["f1"]
    assert len(macro) == len(main)
    for key, value in macro.items():
        assert value == pytest.approx(main.loc[key, "macro_f1"], abs=1e-4), key


def test_readme_quotes_the_group_aware_results(root):
    readme = (root / "README.md").read_text(encoding="utf-8")
    res = pd.read_csv(root / "outputs" / "tables" / "results_main.csv")
    for r in res[res["split"] == "split_grouped"].itertuples():
        assert f"{r.macro_f1:.3f}" in readme, f"README does not quote {r.model}: {r.macro_f1:.3f}"


def test_leakage_table_shows_the_grouped_split_is_cleanest(root):
    leak = pd.read_csv(root / "outputs" / "tables" / "split_leakage.csv")
    non_dark = leak[leak["test_subset"] == "non-dark"].set_index("split")["le_10"]
    assert non_dark["split_grouped"] < 0.05 < non_dark["split_official"]


def test_pr_auc_table_matches_main_models_and_bounds(root):
    main = pd.read_csv(root / "outputs" / "tables" / "results_main.csv")
    pr = pd.read_csv(root / "outputs" / "tables" / "results_pr_auc.csv")
    assert set(zip(pr["model"], pr["split"])) == set(zip(main["model"], main["split"]))
    for col in ("ap_normal", "ap_smoke", "ap_fire", "macro_pr_auc"):
        assert (pr[col] >= 0).all() and (pr[col] <= 1).all(), col
    mean_ap = pr[["ap_normal", "ap_smoke", "ap_fire"]].mean(axis=1)
    assert np.allclose(mean_ap, pr["macro_pr_auc"], atol=1e-3)


def test_false_alarms_fire90_table_is_valid(root):
    fa90 = pd.read_csv(root / "outputs" / "tables" / "results_false_alarms_fire90.csv")
    assert len(fa90) > 0 and not fa90.isna().any().any()
    for col in ("val_fire_recall", "alarm_rate", "ci_lo", "ci_hi"):
        assert (fa90[col] >= 0).all() and (fa90[col] <= 1).all(), col


def test_tables_have_no_missing_core_values(root):
    for name in ("results_main.csv", "results_paired.csv", "results_false_alarms.csv"):
        table = pd.read_csv(root / "outputs" / "tables" / name)
        assert len(table) > 0 and not table.isna().all(axis=1).any(), name
        assert not re.search(r"nan", table.to_csv()), name
