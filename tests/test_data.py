"""Consistency of the tracked metadata: labels, groups and splits."""
import numpy as np
import pandas as pd

from conftest import SPLITS


def test_class_counts_match_dfire_readme(manifest):
    assert len(manifest) == 21527
    assert manifest["label"].value_counts().to_dict() == {0: 9838, 1: 5867, 2: 5822}


def test_files_are_unique(manifest):
    assert manifest["file"].is_unique


def test_every_image_is_in_exactly_one_subset(manifest):
    for split in SPLITS:
        assert set(manifest[split]) == {"train", "val", "test"}, split


def test_grouped_split_keeps_every_group_together(manifest):
    assert (manifest.groupby("group_id")["split_grouped"].nunique() == 1).all()


def test_official_and_random_splits_cut_through_groups(manifest):
    # the leakage this project is about: near-duplicate groups span subsets in the leaky splits
    for split in ("split_official", "split_random"):
        assert (manifest.groupby("group_id")[split].nunique() > 1).sum() > 100, split


def test_group_size_column_is_consistent(manifest):
    sizes = manifest.groupby("group_id")["file"].transform("size")
    assert (sizes == manifest["group_size"]).all()


def test_large_groups_are_in_training(manifest):
    assert (manifest.loc[manifest["group_size"] > 500, "split_grouped"] == "train").all()


def test_box_size_only_for_fire_and_smoke(manifest):
    side = manifest["label_box_side"]
    assert side[manifest["label"] == 0].isna().all()
    assert side[manifest["label"] > 0].between(0, 1).all()


def test_official_test_folder_is_official_test_split(manifest):
    in_test_folder = manifest["file"].str.startswith("test/")
    assert ((manifest["split_official"] == "test") == in_test_folder).all()


def test_hard_negatives_are_grouped_test_normals(root, manifest):
    hard = pd.read_csv(root / "metadata" / "hard_negatives.csv")
    allowed = set(manifest.loc[(manifest["split_grouped"] == "test") & (manifest["label"] == 0), "file"])
    assert set(hard["file"]) <= allowed
    assert (hard[["cloud", "fog", "sunset"]].sum(axis=1) >= 1).all()


def test_label_check_verdicts(root):
    check = pd.read_csv(root / "metadata" / "label_check.csv")
    assert len(check) == 126
    assert set(check["verdict"]) <= {"label_error", "model_error", "unsure"}
    assert np.isclose(check["p_pred"].min(), 0.95, atol=0.01) or check["p_pred"].min() >= 0.95
