import pandas as pd
import pytest

from app import panels


def _row(**overrides):
    row = {
        "sample_index": 12,
        "true_label": 1,
        "true_subtype": "fvPTC",
        "pred_label": 1,
        "pred_subtype": "fvPTC",
        "prob_fvptc": 0.916,
        "uncertainty": 0.089,
        "is_confident": True,
        "correct": True,
    }
    row.update(overrides)
    return pd.Series(row)


def test_prediction_card_shows_prediction_and_truth():
    text = panels.prediction_card(_row())
    assert "fvPTC" in text
    assert "Sample #12" in text
    assert "91.6%" in text


def test_prediction_card_marks_a_correct_call():
    assert "✓" in panels.prediction_card(_row())


def test_prediction_card_marks_an_incorrect_call():
    text = panels.prediction_card(
        _row(pred_label=0, pred_subtype="cvPTC", correct=False)
    )
    assert "✗" in text
    assert "cvPTC" in text and "fvPTC" in text


def test_confidence_line_reports_a_confident_sample():
    text = panels.confidence_line(_row(), threshold=0.1)
    assert "Confident" in text
    assert "Flagged" not in text
    assert "0.089" in text
    assert "0.1" in text


def test_confidence_line_reports_a_flagged_sample():
    text = panels.confidence_line(
        _row(uncertainty=0.26, is_confident=False), threshold=0.1
    )
    assert "Flagged for review" in text


def test_tier_note_reports_tier_and_error():
    text = panels.tier_note({"idx": 7, "tier": "doubled", "rel_err": 0.0421,
                             "n_points": 101})
    assert "doubled" in text
    assert "0.0421" in text or "4.21" in text


def test_tier_note_handles_a_missing_entry():
    text = panels.tier_note(None)
    assert "unavailable" in text
    assert "tier" in text.lower()


def _top(**overrides):
    df = pd.DataFrame({
        "probe_index": [3, 1, 7, 9],
        "probe_id": ["cg000003", "cg000001", "cg000007", "cg000009"],
        "ig_value": [0.9, 0.4, -0.5, -0.2],
        "abs_ig": [0.9, 0.4, 0.5, 0.2],
        "direction": [
            "toward fvPTC", "toward fvPTC", "toward cvPTC", "toward cvPTC",
        ],
    })
    return df


def test_explanation_narrative_names_supporting_probes():
    text = panels.explanation_narrative(_row(), _top())
    assert "cg000003" in text
    assert "cg000001" in text


def test_explanation_narrative_names_opposing_probes():
    text = panels.explanation_narrative(_row(), _top())
    assert "cg000007" in text


def test_explanation_narrative_notes_when_flagged():
    text = panels.explanation_narrative(
        _row(is_confident=False), _top()
    )
    assert "flagged for review" in text


def test_explanation_narrative_omits_flag_note_when_confident():
    text = panels.explanation_narrative(_row(is_confident=True), _top())
    assert "flagged for review" not in text


def test_ig_figure_plots_one_bar_per_probe():
    df = pd.DataFrame({
        "probe_index": [3, 1],
        "probe_id": ["cg000003", "cg000001"],
        "ig_value": [0.9, -0.5],
        "abs_ig": [0.9, 0.5],
        "direction": ["toward fvPTC", "toward cvPTC"],
    })
    fig = panels.ig_figure(df)
    plotted = sum(len(trace.x) for trace in fig.data)
    assert plotted == 2


def test_ig_figure_separates_the_two_directions():
    df = pd.DataFrame({
        "probe_index": [3, 1],
        "probe_id": ["cg000003", "cg000001"],
        "ig_value": [0.9, -0.5],
        "abs_ig": [0.9, 0.5],
        "direction": ["toward fvPTC", "toward cvPTC"],
    })
    fig = panels.ig_figure(df)
    names = {trace.name for trace in fig.data}
    assert names == {"toward fvPTC", "toward cvPTC"}


def test_confusion_figure_builds_without_error():
    fig = panels.confusion_figure([[62, 7], [8, 15]], "MC Dropout")
    assert fig.layout.title.text == "MC Dropout"


def _metrics():
    return {
        "n_test": 92,
        "n_mc_passes": 50,
        "standard": {"mcc": 0.5831, "auc": 0.8097, "accuracy": 0.8478},
        "mc_dropout": {"mcc": 0.5591, "auc": 0.8595, "acc": 0.8370,
                       "recall": 0.6522, "precision": 0.6818,
                       "confusion_matrix": [[62, 7], [8, 15]]},
        "uncertainty_threshold": 0.1,
        "n_confident": 50,
        "n_flagged": 42,
        "frac_flagged": 0.4565,
        "confident": {"n": 50, "mcc": 0.7379, "auc": 0.9356, "acc": 0.94,
                      "recall": 0.8333, "precision": 0.7143,
                      "confusion_matrix": [[42, 2], [1, 5]]},
        "flagged": {"n": 42, "mcc": 0.3977, "auc": 0.6941, "acc": 0.7143,
                    "recall": 0.5882, "precision": 0.6667,
                    "confusion_matrix": [[20, 5], [7, 10]]},
    }


def test_cohort_table_labels_both_prediction_paths_distinctly():
    table = panels.cohort_table(_metrics())
    paths = list(table["Prediction path"])
    assert any("MC Dropout" in p for p in paths)
    assert any("standard inference" in p for p in paths)
    assert len(set(paths)) == len(paths)


def test_cohort_table_ties_each_mcc_to_the_right_prediction_path():
    """A swap of mc/standard inside cohort_table must fail this test."""
    table = panels.cohort_table(_metrics())
    by_path = dict(zip(table["Prediction path"], table["MCC"]))
    mc_row = next(mcc for path, mcc in by_path.items() if "MC Dropout" in path)
    standard_row = next(
        mcc for path, mcc in by_path.items() if "standard inference" in path
    )
    assert mc_row == pytest.approx(0.5591)
    assert standard_row == pytest.approx(0.5831)


def test_subset_table_reports_confident_and_flagged_counts():
    table = panels.subset_table(_metrics())
    assert list(table["n"]) == [92, 50, 42]


def test_subset_table_ties_each_mcc_to_its_own_subset():
    table = panels.subset_table(_metrics())
    by_subset = dict(zip(table["Subset"], table["MCC"]))
    assert by_subset["All held-out samples"] == pytest.approx(0.5591)
    assert by_subset["Confident"] == pytest.approx(0.7379)
    assert by_subset["Flagged for review"] == pytest.approx(0.3977)


# --- Calibration line -----------------------------------------------------

def _band(**overrides):
    band = {"band": 4, "p_min": 0.686, "p_max": 0.951, "n": 19,
            "n_correct": 13, "accuracy": 13 / 19, "ci_lo": 0.46, "ci_hi": 0.86}
    band.update(overrides)
    return pd.Series(band)


def _position(**overrides):
    pos = {"n": 92, "prob_rank": 88, "uncertainty_rank": 47}
    pos.update(overrides)
    return pos


def test_calibration_line_reports_the_bands_hit_rate():
    text = panels.calibration_line(_band(), _position())
    assert "13" in text and "19" in text
    assert "68%" in text


def test_calibration_line_shows_the_confidence_interval():
    text = panels.calibration_line(_band(), _position())
    assert "46" in text and "86" in text


def test_calibration_line_shows_the_probability_range_of_the_band():
    text = panels.calibration_line(_band(), _position())
    assert "0.686" in text and "0.951" in text


def test_calibration_line_reports_uncertainty_rank_out_of_the_cohort():
    text = panels.calibration_line(_band(), _position())
    assert "47" in text and "92" in text


def test_calibration_line_always_states_the_bands_are_not_independent():
    """The bands are computed on the same 92 samples they describe.

    Omitting this is the same circularity the whole-branch review flagged on
    the uncertainty threshold, so it must never be optional.
    """
    text = panels.calibration_line(_band(), _position())
    assert "same 92" in text


def test_calibration_line_handles_a_perfect_band_without_claiming_certainty():
    text = panels.calibration_line(
        _band(n=19, n_correct=19, accuracy=1.0, ci_lo=0.88, ci_hi=1.0), _position()
    )
    assert "100%" in text
    assert "88" in text  # the interval still has to be shown


# --- Stat tiles -----------------------------------------------------------

def test_stat_tiles_show_the_probability_as_a_percentage():
    html = panels.stat_tiles(_row(), threshold=0.1, band=_band())
    assert "91.6%" in html


def test_stat_tiles_show_the_uncertainty_and_its_state():
    html = panels.stat_tiles(_row(), threshold=0.1, band=_band())
    assert "0.089" in html
    assert "Confident" in html


def test_stat_tiles_mark_a_flagged_sample():
    html = panels.stat_tiles(
        _row(uncertainty=0.26, is_confident=False), threshold=0.1, band=_band()
    )
    assert "Flagged" in html


def test_stat_tiles_show_the_band_hit_rate():
    html = panels.stat_tiles(_row(), threshold=0.1, band=_band())
    assert "68%" in html


def test_prediction_card_keeps_the_verdict_word_not_just_a_symbol():
    """Colour must never carry the verdict alone."""
    assert "correct" in panels.prediction_card(_row()).lower()
    wrong = panels.prediction_card(
        _row(pred_label=0, pred_subtype="cvPTC", correct=False)
    )
    assert "incorrect" in wrong.lower()


def test_ig_figure_uses_the_validated_diverging_pair():
    df = pd.DataFrame({
        "probe_index": [3, 1], "probe_id": ["cg000003", "cg000001"],
        "ig_value": [0.9, -0.5], "abs_ig": [0.9, 0.5],
        "direction": ["toward fvPTC", "toward cvPTC"],
    })
    colours = {t.name: t.marker.color for t in panels.ig_figure(df).data}
    assert colours["toward fvPTC"] == panels.FV_COLOUR
    assert colours["toward cvPTC"] == panels.CV_COLOUR


def test_diverging_pair_is_the_validated_one():
    """These exact hexes passed all six checks on both light and dark surfaces.

    The previous #1d4ed8 failed contrast on the dark surface at 2.6:1.
    """
    assert panels.CV_COLOUR == "#3987e5"
    assert panels.FV_COLOUR == "#e66767"


def _image_metrics():
    return {
        "stage10": {
            "label": "Stage 1 — frozen backbone",
            "tile_pooled": {"mcc_mean": 0.4285, "mcc_std": 0.132,
                             "auc_mean": 0.7972, "auc_std": 0.0773},
            "case_level": {"n_cases": 76, "accuracy": 0.80,
                            "cv_recall": 0.887, "fv_recall": 0.652,
                            "confusion_matrix": [[47, 6], [8, 15]]},
        },
        "stage13": {
            "label": "Stage 2 — fine-tuned",
            "tile_pooled": {"mcc_mean": 0.4285, "mcc_std": 0.132,
                             "auc_mean": 0.7972, "auc_std": 0.0773},
            "case_level": {"n_cases": 76, "accuracy": 0.868,
                            "cv_recall": 0.925, "fv_recall": 0.739,
                            "confusion_matrix": [[49, 4], [6, 17]]},
        },
    }


def test_image_branch_table_has_one_row_per_stage():
    table = panels.image_branch_table(_image_metrics())
    assert len(table) == 2
    assert list(table["Stage"]) == ["Stage 1 — frozen backbone", "Stage 2 — fine-tuned"]
    assert table.loc[1, "Case-level accuracy"] == pytest.approx(0.868)


def test_image_branch_table_handles_missing_case_level():
    metrics = _image_metrics()
    metrics["stage10"]["case_level"] = None
    table = panels.image_branch_table(metrics)
    assert pd.isna(table.loc[0, "Case-level accuracy"])


def test_image_branch_note_flags_gate_crossing_correctly():
    note = panels.image_branch_note(_image_metrics())
    assert "Stage 1" in note and "at or below the site-only gate" in note
    assert "Stage 2" in note and "clears the site-only gate" in note


def test_image_branch_note_mentions_remaining_gates():
    note = panels.image_branch_note(_image_metrics())
    for phrase in ("DJ-only", "negative controls", "Grad-CAM", "fusion"):
        assert phrase.lower() in note.lower()


def _image_case_row(name=0, **overrides):
    row = {
        "case_id": "TCGA-AA-0001", "true_label": 0, "true_subtype": "cvPTC",
        "pred_label": 0, "pred_subtype": "cvPTC", "prob_fvptc": 0.2,
        "tile_mean_proba": 0.25, "n_tiles": 120, "tile_agreement": 0.8,
        "correct": True,
    }
    row.update(overrides)
    return pd.Series(row, name=name)


def _image_band():
    return pd.Series({
        "band": 0, "p_min": 0.1, "p_max": 0.3, "n": 15, "n_correct": 12,
        "accuracy": 0.8, "ci_lo": 0.55, "ci_hi": 0.93,
    })


def test_image_prediction_card_shows_case_number_and_verdict():
    html = panels.image_prediction_card(_image_case_row(name=7))
    assert "Case #7" in html
    assert "correct" in html.lower()
    assert "cvPTC" in html


def test_image_prediction_card_marks_incorrect_predictions():
    html = panels.image_prediction_card(_image_case_row(correct=False))
    assert "incorrect" in html.lower()


def test_image_stat_tiles_shows_tile_count_and_agreement():
    html = panels.image_stat_tiles(_image_case_row(), _image_band())
    assert "120" in html
    assert "80%" in html


def test_image_confidence_line_is_not_framed_as_validated():
    line = panels.image_confidence_line(_image_case_row())
    assert "not a validated confidence" in line.lower()


def test_image_calibration_line_reports_band_stats():
    line = panels.image_calibration_line(_image_band(), {"n": 76, "prob_rank": 10})
    assert "15" in line and "80%" in line and "10" in line


def test_image_explanation_narrative_reports_the_tile_vote():
    text = panels.image_explanation_narrative(_image_case_row())
    assert "96 of 120" in text
    assert "cvPTC" in text


def test_image_explanation_narrative_says_no_attribution_is_shown():
    text = panels.image_explanation_narrative(_image_case_row())
    assert "grad-cam" in text.lower() or "not shown" in text.lower() or "no per-tile" in text.lower()
