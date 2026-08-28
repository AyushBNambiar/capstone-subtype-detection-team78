import json

import numpy as np
import pandas as pd
import pytest

from app import data


def _result_fixture():
    """A miniature stand-in for mc_dropout_true_holdout_result.json.

    Four samples covering every case the UI must render: a correct confident
    cvPTC, a correct confident fvPTC, an incorrect flagged call, and a
    correct flagged call.
    """
    return {
        "n_mc_passes": 50,
        "sanity_check_standard_inference": {
            "mcc": 0.5831, "auc": 0.8097, "acc": 0.8478,
        },
        "full_set_mc_dropout": {
            "mcc": 0.5591, "auc": 0.8595, "acc": 0.8370,
            "recall": 0.6522, "precision": 0.6818,
            "confusion_matrix": [[62, 7], [8, 15]],
        },
        "uncertainty_threshold": 0.1,
        "n_confident": 2,
        "n_flagged": 2,
        "frac_flagged": 0.5,
        "confident_subset_metrics": {
            "n": 2, "mcc": 0.7379, "auc": 0.9356, "acc": 0.94,
            "recall": 0.8333, "precision": 0.7143,
            "confusion_matrix": [[42, 2], [1, 5]],
        },
        "flagged_subset_metrics": {
            "n": 2, "mcc": 0.3977, "auc": 0.6941, "acc": 0.7143,
            "recall": 0.5882, "precision": 0.6667,
            "confusion_matrix": [[20, 5], [7, 10]],
        },
        "per_sample": [
            {"idx": 0, "true_label": 0, "pred_label": 0,
             "pred_proba_fvptc": 0.009, "uncertainty": 0.030, "confident": True},
            {"idx": 1, "true_label": 1, "pred_label": 1,
             "pred_proba_fvptc": 0.916, "uncertainty": 0.089, "confident": True},
            {"idx": 2, "true_label": 1, "pred_label": 0,
             "pred_proba_fvptc": 0.097, "uncertainty": 0.143, "confident": False},
            {"idx": 3, "true_label": 0, "pred_label": 0,
             "pred_proba_fvptc": 0.250, "uncertainty": 0.260, "confident": False},
        ],
    }


@pytest.fixture
def result_path(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(_result_fixture()))
    return path


def test_load_results_returns_none_when_file_missing(tmp_path):
    assert data.load_results(tmp_path / "nope.json") is None


def test_load_predictions_returns_none_when_file_missing(tmp_path):
    assert data.load_predictions(tmp_path / "nope.json") is None


def test_predictions_frame_has_one_row_per_sample(result_path):
    df = data.load_predictions(result_path)
    assert len(df) == 4
    assert list(df["sample_index"]) == [0, 1, 2, 3]


def test_predictions_frame_maps_labels_to_subtype_names(result_path):
    df = data.load_predictions(result_path)
    assert list(df["true_subtype"]) == ["cvPTC", "fvPTC", "fvPTC", "cvPTC"]
    assert list(df["pred_subtype"]) == ["cvPTC", "fvPTC", "cvPTC", "cvPTC"]


def test_predictions_frame_marks_correctness(result_path):
    df = data.load_predictions(result_path)
    assert list(df["correct"]) == [True, True, False, True]


def test_predictions_frame_carries_confidence(result_path):
    df = data.load_predictions(result_path)
    assert list(df["is_confident"]) == [True, True, False, False]
    assert df.loc[0, "uncertainty"] == pytest.approx(0.030)


def test_sample_choices_are_label_value_pairs_without_the_answer(result_path):
    df = data.load_predictions(result_path)
    choices = data.sample_choices(df)
    assert choices[0] == ("Sample #0", 0)
    assert choices[3] == ("Sample #3", 3)
    # The ground truth must not leak into the dropdown label.
    for label, _ in choices:
        assert "cvPTC" not in label and "fvPTC" not in label


def test_get_sample_returns_the_requested_row(result_path):
    df = data.load_predictions(result_path)
    row = data.get_sample(df, 2)
    assert row["sample_index"] == 2
    assert row["true_subtype"] == "fvPTC"
    assert row["pred_subtype"] == "cvPTC"


def test_get_sample_raises_for_unknown_index(result_path):
    df = data.load_predictions(result_path)
    with pytest.raises(KeyError):
        data.get_sample(df, 99)


def test_cohort_metrics_exposes_both_prediction_paths(result_path):
    result = data.load_results(result_path)
    metrics = data.cohort_metrics(result)
    assert metrics["mc_dropout"]["mcc"] == pytest.approx(0.5591)
    assert metrics["standard"]["mcc"] == pytest.approx(0.5831)
    assert metrics["uncertainty_threshold"] == pytest.approx(0.1)
    assert metrics["n_flagged"] == 2


def test_real_repo_data_loads_with_all_92_samples():
    """Guards the committed file's shape, not just the fixture's."""
    df = data.load_predictions()
    assert df is not None, f"expected {data.RESULT_JSON} to exist"
    assert len(df) == 92
    assert set(df["true_label"]) == {0, 1}
    assert int((df["true_label"] == 1).sum()) == 23
    assert int((df["true_label"] == 0).sum()) == 69


@pytest.fixture
def ig_dir(tmp_path):
    """A miniature ig_full_92 directory.

    Six positions, of which four are 'real' probes -- enough to check
    ordering by absolute value, sign handling, and the probe-id mapping.
    """
    d = tmp_path / "ig"
    d.mkdir()

    ig = np.array([0.0, -0.5, 0.1, 0.9, 0.0, -0.3], dtype=np.float32)
    np.save(d / "ig_sample7.npy", ig)

    pd.DataFrame({
        "probe_index": [3, 1, 5, 2],
        "probe_id": ["cg000003", "cg000001", "cg000005", "cg000002"],
        "mean_abs_ig": [0.9, 0.5, 0.3, 0.1],
        "is_real_probe": [True, True, True, True],
    }).to_csv(d / "probe_ranking_by_mean_abs_ig.csv", index=False)

    (d / "escalation_ladder_results_full92.json").write_text(json.dumps([
        {"idx": 7, "tier": "doubled", "rel_err": 0.0421, "n_points": 101},
        {"idx": 8, "tier": "standard", "rel_err": 0.0170, "n_points": 51},
    ]))
    return d


def test_load_probe_ids_maps_index_to_cg_id(ig_dir):
    ids = data.load_probe_ids(ig_dir)
    assert ids.loc[3] == "cg000003"
    assert ids.loc[5] == "cg000005"


def test_load_ig_array_reads_the_right_sample(ig_dir):
    ig = data.load_ig_array(7, ig_dir)
    assert ig.shape == (6,)
    assert ig[3] == pytest.approx(0.9)


def test_top_probes_returns_k_rows_ordered_by_absolute_attribution(ig_dir):
    df = data.top_probes_for_sample(7, 3, ig_dir)
    assert len(df) == 3
    assert list(df["probe_id"]) == ["cg000003", "cg000001", "cg000005"]
    assert list(df["abs_ig"]) == pytest.approx([0.9, 0.5, 0.3])


def test_top_probes_keeps_the_sign_and_labels_direction(ig_dir):
    df = data.top_probes_for_sample(7, 3, ig_dir)
    assert list(df["ig_value"]) == pytest.approx([0.9, -0.5, -0.3])
    assert list(df["direction"]) == [
        "toward fvPTC", "toward cvPTC", "toward cvPTC",
    ]


def test_top_probes_caps_k_at_the_number_of_attributed_positions(ig_dir):
    df = data.top_probes_for_sample(7, 50, ig_dir)
    assert len(df) == 6


def test_load_escalation_tiers_is_keyed_by_sample_index(ig_dir):
    tiers = data.load_escalation_tiers(ig_dir)
    assert tiers[7]["tier"] == "doubled"
    assert tiers[7]["rel_err"] == pytest.approx(0.0421)


def test_real_ig_data_has_an_entry_for_every_sample():
    """Guards the committed IG directory, not just the fixture."""
    tiers = data.load_escalation_tiers()
    assert len(tiers) == 92
    assert set(tiers) == set(range(92))

    df = data.top_probes_for_sample(0, 10)
    assert len(df) == 10
    assert df["probe_id"].str.startswith(("cg", "ch.")).all()
    assert (df["abs_ig"].diff().dropna() <= 0).all()

    # Sample 22's top-15 includes legitimate Illumina non-CpG probes
    # (ch.3.1226245F, ch.6.115952F), so the prefix check above must accept
    # both real prefixes rather than assuming every probe starts with "cg".
    df22 = data.top_probes_for_sample(22, 15)
    assert df22["probe_id"].str.startswith(("cg", "ch.")).all()
    assert any(pid.startswith("ch.") for pid in df22["probe_id"])


# --- Calibration bands and cohort position -------------------------------

def test_wilson_interval_matches_known_values():
    """0/10 and 5/10 are standard textbook Wilson 95% intervals."""
    lo, hi = data.wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-4)
    assert hi == pytest.approx(0.2775, abs=1e-3)

    lo, hi = data.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)


def test_wilson_interval_brackets_the_point_estimate():
    for k, n in ((3, 18), (13, 19), (19, 19)):
        lo, hi = data.wilson_interval(k, n)
        assert lo <= k / n <= hi


def test_wilson_interval_widens_as_support_shrinks():
    wide = data.wilson_interval(2, 3)
    narrow = data.wilson_interval(60, 90)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_wilson_interval_stays_inside_zero_one():
    for k, n in ((0, 5), (5, 5), (1, 92)):
        lo, hi = data.wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_probability_bands_cover_every_sample_exactly_once(result_path):
    df = data.load_predictions(result_path)
    bands = data.probability_bands(df, n_bins=2)
    assert bands["n"].sum() == len(df)


def test_probability_bands_are_roughly_equal_sized_on_real_data():
    df = data.load_predictions()
    bands = data.probability_bands(df, n_bins=5)
    assert len(bands) == 5
    assert bands["n"].sum() == 92
    assert bands["n"].max() - bands["n"].min() <= 1


def test_probability_bands_report_accuracy_with_an_interval():
    bands = data.probability_bands(data.load_predictions(), n_bins=5)
    for _, b in bands.iterrows():
        assert b["n_correct"] <= b["n"]
        assert b["accuracy"] == pytest.approx(b["n_correct"] / b["n"])
        assert b["ci_lo"] <= b["accuracy"] <= b["ci_hi"]


def test_band_for_sample_returns_the_band_containing_its_probability():
    df = data.load_predictions()
    row = data.get_sample(df, 22)
    band = data.band_for_sample(df, 22, n_bins=5)
    assert band["p_min"] <= row["prob_fvptc"] <= band["p_max"]
    assert band["n"] >= 1


def test_band_for_sample_puts_the_lowest_scoring_sample_in_the_lowest_band():
    df = data.load_predictions()
    lowest = int(df.loc[df.prob_fvptc.idxmin(), "sample_index"])
    band = data.band_for_sample(df, lowest, n_bins=5)
    assert band["band"] == 0


def test_cohort_position_ranks_the_sample_among_all_92():
    df = data.load_predictions()
    pos = data.cohort_position(df, 22)
    assert pos["n"] == 92
    assert 1 <= pos["uncertainty_rank"] <= 92
    assert 1 <= pos["prob_rank"] <= 92


def test_cohort_position_ranks_the_least_uncertain_sample_first():
    df = data.load_predictions()
    calmest = int(df.loc[df.uncertainty.idxmin(), "sample_index"])
    assert data.cohort_position(df, calmest)["uncertainty_rank"] == 1


# -- Image branch ------------------------------------------------------


def _write_image_fold_npz(results_dir, stage, fold, rows):
    """rows: list of (case_id, y_true, y_pred, y_proba) tuples for one fold."""
    case_ids = np.array([r[0] for r in rows])
    y_true = np.array([r[1] for r in rows])
    y_pred = np.array([r[2] for r in rows])
    y_proba = np.array([r[3] for r in rows], dtype=np.float32)
    np.savez(
        results_dir / f"image_{stage}_fold{fold}_results.npz",
        y_true=y_true, y_pred=y_pred, y_proba=y_proba, case_ids=case_ids,
    )


@pytest.fixture
def image_results_dir(tmp_path):
    summary = {"mcc_mean": 0.43, "mcc_std": 0.13, "auc_mean": 0.80, "auc_std": 0.08}
    (tmp_path / "image_stage10_cv_summary.json").write_text(json.dumps(summary))

    # Two cases, tile-level majority vote should recover both truths.
    _write_image_fold_npz(tmp_path, "stage10", 0, [
        ("TCGA-AA-0001", 0, 0, 0.1), ("TCGA-AA-0001", 0, 0, 0.2),
        ("TCGA-AA-0001", 0, 1, 0.6),  # outvoted -> case predicted cvPTC
    ])
    _write_image_fold_npz(tmp_path, "stage10", 1, [
        ("TCGA-BB-0002", 1, 1, 0.9), ("TCGA-BB-0002", 1, 1, 0.8),
    ])
    for fold in (2, 3, 4):
        _write_image_fold_npz(tmp_path, "stage10", fold, [])
    return tmp_path


def test_load_image_cv_summary_returns_none_when_missing(tmp_path):
    assert data.load_image_cv_summary("stage10", tmp_path) is None


def test_load_image_cv_summary_reads_the_summary(image_results_dir):
    summary = data.load_image_cv_summary("stage10", image_results_dir)
    assert summary["mcc_mean"] == pytest.approx(0.43)


def test_image_case_level_metrics_returns_none_when_a_fold_is_missing(tmp_path):
    _write_image_fold_npz(tmp_path, "stage10", 0, [("TCGA-AA-0001", 0, 0, 0.1)])
    # folds 1-4 absent
    assert data.image_case_level_metrics("stage10", tmp_path) is None


def test_image_case_level_metrics_aggregates_by_majority_vote(image_results_dir):
    metrics = data.image_case_level_metrics("stage10", image_results_dir)
    assert metrics["n_cases"] == 2
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["cv_recall"] == pytest.approx(1.0)
    assert metrics["fv_recall"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


def test_image_branch_metrics_skips_stages_with_no_artifacts(image_results_dir):
    metrics = data.image_branch_metrics(image_results_dir)
    assert set(metrics) == {"stage10"}
    assert metrics["stage10"]["case_level"]["n_cases"] == 2


def test_image_branch_metrics_empty_dir_returns_empty_dict(tmp_path):
    assert data.image_branch_metrics(tmp_path) == {}


def test_load_image_case_predictions_returns_none_when_a_fold_is_missing(tmp_path):
    _write_image_fold_npz(tmp_path, "stage10", 0, [("TCGA-AA-0001", 0, 0, 0.1)])
    assert data.load_image_case_predictions("stage10", tmp_path) is None


def test_load_image_case_predictions_one_row_per_case(image_results_dir):
    df = data.load_image_case_predictions("stage10", image_results_dir)
    assert len(df) == 2
    assert set(df["case_id"]) == {"TCGA-AA-0001", "TCGA-BB-0002"}


def test_load_image_case_predictions_prob_is_vote_fraction_not_mean_proba(image_results_dir):
    df = data.load_image_case_predictions("stage10", image_results_dir)
    row = data.get_case(df, "TCGA-AA-0001")
    # 2 tiles predicted cvPTC (0), 1 predicted fvPTC (1) -> vote fraction 1/3
    assert row["prob_fvptc"] == pytest.approx(1 / 3)
    assert row["pred_label"] == 0
    assert row["pred_subtype"] == "cvPTC"
    assert row["true_subtype"] == "cvPTC"
    assert bool(row["correct"]) is True
    assert row["n_tiles"] == 3
    # 2 of 3 tiles agree with the case verdict (cvPTC)
    assert row["tile_agreement"] == pytest.approx(2 / 3)


def test_image_case_choices_hide_the_case_id_in_the_label(image_results_dir):
    df = data.load_image_case_predictions("stage10", image_results_dir)
    choices = data.image_case_choices(df)
    assert choices[0][0] == "Case #0"
    assert choices[0][1] in set(df["case_id"])
    for label, _ in choices:
        assert "TCGA" not in label


def test_get_case_raises_for_unknown_case_id(image_results_dir):
    df = data.load_image_case_predictions("stage10", image_results_dir)
    with pytest.raises(KeyError):
        data.get_case(df, "TCGA-ZZ-9999")


def test_image_cohort_position_ranks_the_lowest_probability_case_first():
    df = pd.DataFrame({
        "case_id": ["A", "B", "C"],
        "prob_fvptc": [0.1, 0.5, 0.9],
    })
    assert data.image_cohort_position(df, "A")["prob_rank"] == 1
    assert data.image_cohort_position(df, "C")["prob_rank"] == 3
    assert data.image_cohort_position(df, "A")["n"] == 3
