"""Data loading for the methylation demo.

Reads only files already committed to this repo. No TensorFlow, no model
checkpoints, no code/.env -- the demo must run on a fresh clone.

Every loader takes an explicit optional path so tests can point it at a
fixture rather than the real file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
IG_DIR = REPO_ROOT / "Dataset" / "Datasets" / "ig_full_92"
RESULT_JSON = REPO_ROOT / "code" / "thyroid" / "mc_dropout_true_holdout_result.json"
IMAGE_RESULTS_DIR = REPO_ROOT / "Dataset" / "Results"

#: 'follicolar' in the source tensors: 0 = classical variant, 1 = follicular variant.
SUBTYPES = {0: "cvPTC", 1: "fvPTC"}

#: Image-branch CV stages this app knows how to surface. Keyed by the script
#: prefix that produced the artifacts (image_stage4_data_loader.LABEL_TO_IDX
#: matches SUBTYPES above: 0 = cvPTC, 1 = fvPTC).
IMAGE_STAGES = {
    "stage10": "Stage 1 — frozen backbone",
    "stage13": "Stage 2 — fine-tuned",
}
IMAGE_N_FOLDS = 5


def load_results(path: Path | None = None) -> dict | None:
    """Parse the step14 result JSON, or None if it is not there.

    Returning None rather than raising lets the app start and explain itself
    instead of crashing on a fresh clone with missing data.
    """
    path = Path(path) if path is not None else RESULT_JSON
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def predictions_frame(result: dict) -> pd.DataFrame:
    """Shape result['per_sample'] into the frame the UI consumes.

    NOTE: these are MC Dropout predictions (mean over 50 stochastic passes),
    not standard inference -- see step14_mc_dropout_true_holdout.py:202-206.
    """
    df = pd.DataFrame(result["per_sample"])
    df = df.rename(columns={
        "idx": "sample_index",
        "pred_proba_fvptc": "prob_fvptc",
        "confident": "is_confident",
    })
    df["true_subtype"] = df["true_label"].map(SUBTYPES)
    df["pred_subtype"] = df["pred_label"].map(SUBTYPES)
    df["correct"] = df["pred_label"] == df["true_label"]
    return df[[
        "sample_index", "true_label", "true_subtype",
        "pred_label", "pred_subtype", "prob_fvptc",
        "uncertainty", "is_confident", "correct",
    ]]


def load_predictions(path: Path | None = None) -> pd.DataFrame | None:
    """The per-sample table, or None when the source JSON is missing."""
    result = load_results(path)
    if result is None:
        return None
    return predictions_frame(result)


def sample_choices(df: pd.DataFrame) -> list[tuple[str, int]]:
    """Dropdown entries.

    Deliberately carries no label: the ground truth must not be on screen
    before the prediction is.
    """
    return [(f"Sample #{i}", int(i)) for i in df["sample_index"]]


def get_sample(df: pd.DataFrame, sample_index: int) -> pd.Series:
    """One row by sample_index. Raises KeyError if absent."""
    match = df[df["sample_index"] == sample_index]
    if match.empty:
        raise KeyError(f"no sample with index {sample_index}")
    return match.iloc[0]


def cohort_metrics(result: dict) -> dict:
    """Cohort-level figures for the Cohort tab.

    Keeps the two prediction paths under separate keys so the UI cannot
    accidentally present one as the other.
    """
    standard = result["sanity_check_standard_inference"]
    return {
        "n_test": len(result["per_sample"]),
        "n_mc_passes": result["n_mc_passes"],
        "standard": {
            "mcc": standard["mcc"],
            "auc": standard["auc"],
            "accuracy": standard["acc"],
        },
        "mc_dropout": result["full_set_mc_dropout"],
        "uncertainty_threshold": result["uncertainty_threshold"],
        "n_confident": result["n_confident"],
        "n_flagged": result["n_flagged"],
        "frac_flagged": result["frac_flagged"],
        "confident": result["confident_subset_metrics"],
        "flagged": result["flagged_subset_metrics"],
    }


def load_probe_ids(ig_dir: Path | None = None) -> pd.Series:
    """Map position in the 485,577-long attribution array to its cg####### ID.

    probe_ranking_by_mean_abs_ig.csv is sorted by mean|IG|, not by position,
    and holds only the 394,337 real probes -- the zero-padded positions are
    absent by design. Reindexing on probe_index makes lookups positional.
    """
    ig_dir = Path(ig_dir) if ig_dir is not None else IG_DIR
    ranking = pd.read_csv(
        ig_dir / "probe_ranking_by_mean_abs_ig.csv",
        usecols=["probe_index", "probe_id"],
    )
    return ranking.set_index("probe_index")["probe_id"]


def load_ig_array(sample_index: int, ig_dir: Path | None = None) -> np.ndarray:
    """One sample's signed Integrated Gradients attribution.

    Attribution is with respect to class 1 (fvPTC): positive pushes toward
    fvPTC, negative toward cvPTC.
    """
    ig_dir = Path(ig_dir) if ig_dir is not None else IG_DIR
    return np.load(ig_dir / f"ig_sample{int(sample_index)}.npy")


def load_escalation_tiers(ig_dir: Path | None = None) -> dict[int, dict]:
    """Per-sample IG convergence tier, keyed by sample index.

    Surfacing tier and rel_err keeps attribution reliability visible rather
    than implied.
    """
    ig_dir = Path(ig_dir) if ig_dir is not None else IG_DIR
    with open(ig_dir / "escalation_ladder_results_full92.json") as f:
        entries = json.load(f)
    return {int(e["idx"]): e for e in entries}


def top_probes_for_sample(
    sample_index: int, k: int, ig_dir: Path | None = None
) -> pd.DataFrame:
    """The k probes with the largest |IG| for one sample, most important first.

    Zero-padded positions carry exactly 0.0 attribution, so they sort last and
    only appear if k exceeds the number of real probes.
    """
    ig = load_ig_array(sample_index, ig_dir)
    probe_ids = load_probe_ids(ig_dir)

    k = min(int(k), ig.shape[0])
    order = np.argsort(-np.abs(ig), kind="stable")[:k]
    values = ig[order]

    return pd.DataFrame({
        "probe_index": order,
        "probe_id": probe_ids.reindex(order).values,
        "ig_value": values,
        "abs_ig": np.abs(values),
        "direction": np.where(values > 0, "toward fvPTC", "toward cvPTC"),
    })


def wilson_interval(n_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    Wilson rather than the normal approximation because the bands here hold
    ~18 samples and can be all-correct, where the normal interval degenerates
    to zero width. Computed inline to keep scipy out of the app's dependencies.
    """
    n = int(n_total)
    if n == 0:
        return (0.0, 1.0)
    k = int(n_correct)
    denom = n + z ** 2
    centre = (k + z ** 2 / 2) / denom
    half = (z / denom) * np.sqrt(k * (n - k) / n + z ** 2 / 4)
    return (max(0.0, centre - half), min(1.0, centre + half))


def probability_bands(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Held-out accuracy per equal-count band of predicted probability.

    Equal-count rather than round edges: fixed bands leave as few as 3 samples
    in a bin, and "3 of 3 correct" overstates certainty exactly where a viewer
    is most likely to over-read it.

    These bands are computed on the same 92 samples they describe, so they are
    descriptive of the held-out set, not an independent estimate.
    """
    work = df.copy()
    work["band"] = pd.qcut(work["prob_fvptc"], n_bins, labels=False, duplicates="drop")

    rows = []
    for band, g in work.groupby("band"):
        k, n = int(g["correct"].sum()), len(g)
        lo, hi = wilson_interval(k, n)
        rows.append({
            "band": int(band),
            "p_min": float(g["prob_fvptc"].min()),
            "p_max": float(g["prob_fvptc"].max()),
            "n": n,
            "n_correct": k,
            "accuracy": k / n,
            "ci_lo": lo,
            "ci_hi": hi,
        })
    return pd.DataFrame(rows)


def band_for_sample(df: pd.DataFrame, sample_index: int, n_bins: int = 5) -> pd.Series:
    """The probability band this sample falls in, with its held-out accuracy."""
    work = df.copy()
    work["band"] = pd.qcut(work["prob_fvptc"], n_bins, labels=False, duplicates="drop")
    band = int(work.loc[work["sample_index"] == sample_index, "band"].iloc[0])
    bands = probability_bands(df, n_bins=n_bins)
    return bands[bands["band"] == band].iloc[0]


def load_image_cv_summary(stage: str, results_dir: Path | None = None) -> dict | None:
    """Tile-pooled mean/std MCC/AUC/recall for one image-branch CV stage.

    Reads {stage}_cv_summary.json (e.g. image_stage10_cv_summary.json), or
    None if it is not there -- same missing-data contract as load_results.
    """
    results_dir = Path(results_dir) if results_dir is not None else IMAGE_RESULTS_DIR
    path = results_dir / f"image_{stage}_cv_summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _read_image_fold_npz(stage: str, results_dir: Path) -> dict[str, dict] | None:
    """Per-case raw tile predictions for one CV stage, aggregated across folds.

    Returns {case_id: {"true_label": int, "votes": [0/1, ...], "probas": [float, ...]}},
    or None if any fold's .npz is missing (partial data is not shown as if complete).
    """
    cases: dict[str, dict] = {}
    for fold in range(IMAGE_N_FOLDS):
        path = results_dir / f"image_{stage}_fold{fold}_results.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=True) as d:
            for true_label, pred_label, proba, case_id in zip(
                d["y_true"], d["y_pred"], d["y_proba"], d["case_ids"]
            ):
                case_id = str(case_id)
                entry = cases.setdefault(
                    case_id, {"true_label": int(true_label), "votes": [], "probas": []}
                )
                entry["votes"].append(int(pred_label))
                entry["probas"].append(float(proba))
    return cases


def image_case_level_metrics(stage: str, results_dir: Path | None = None) -> dict | None:
    """Case-level accuracy for one image-branch CV stage, from real per-tile
    predictions -- not hardcoded.

    Aggregates image_{stage}_fold{N}_results.npz across all folds by
    majority vote per case (fraction of that case's evaluated tiles
    predicted fvPTC, thresholded at 0.5), matching the method documented in
    code/thyroid/ImageBranch*CV_Results.ipynb. Returns None if any fold's
    .npz is missing, so the UI can say so rather than show a partial number.
    """
    results_dir = Path(results_dir) if results_dir is not None else IMAGE_RESULTS_DIR
    cases = _read_image_fold_npz(stage, results_dir)
    if cases is None:
        return None

    case_ids = sorted(cases)
    y_true = np.array([cases[c]["true_label"] for c in case_ids])
    y_pred = np.array([1 if np.mean(cases[c]["votes"]) >= 0.5 else 0 for c in case_ids])

    confusion = [[0, 0], [0, 0]]
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1

    cv_recall = confusion[0][0] / max(1, confusion[0][0] + confusion[0][1])
    fv_recall = confusion[1][1] / max(1, confusion[1][0] + confusion[1][1])
    return {
        "n_cases": len(case_ids),
        "accuracy": float((y_true == y_pred).mean()),
        "cv_recall": float(cv_recall),
        "fv_recall": float(fv_recall),
        "confusion_matrix": confusion,
    }


def load_image_case_predictions(stage: str, results_dir: Path | None = None) -> pd.DataFrame | None:
    """Per-case prediction table for one image-branch CV stage.

    One row per out-of-fold case (each case sits in exactly one fold's
    validation split, so this is a genuine held-out prediction, not
    in-sample). `prob_fvptc` is the fraction of that case's evaluated tiles
    predicted fvPTC -- the same quantity the case-level accuracy headline
    thresholds at 0.5 -- not the mean tile probability, which is a
    different aggregation. `tile_mean_proba` is kept alongside for
    reference. Returns None if any fold's .npz is missing.
    """
    results_dir = Path(results_dir) if results_dir is not None else IMAGE_RESULTS_DIR
    cases = _read_image_fold_npz(stage, results_dir)
    if cases is None:
        return None

    rows = []
    for case_id in sorted(cases):
        entry = cases[case_id]
        votes = np.array(entry["votes"])
        probas = np.array(entry["probas"])
        prob_fvptc = float(votes.mean())
        pred_label = 1 if prob_fvptc >= 0.5 else 0
        true_label = entry["true_label"]
        rows.append({
            "case_id": case_id,
            "true_label": true_label,
            "true_subtype": SUBTYPES[true_label],
            "pred_label": pred_label,
            "pred_subtype": SUBTYPES[pred_label],
            "prob_fvptc": prob_fvptc,
            "tile_mean_proba": float(probas.mean()),
            "n_tiles": int(len(votes)),
            "tile_agreement": float((votes == pred_label).mean()),
            "correct": pred_label == true_label,
        })
    return pd.DataFrame(rows)


def image_case_choices(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Dropdown entries, deliberately carrying no label -- same convention
    as sample_choices for the methylation branch."""
    return [(f"Case #{i}", cid) for i, cid in enumerate(df["case_id"])]


def get_case(df: pd.DataFrame, case_id: str) -> pd.Series:
    """One row by case_id. Raises KeyError if absent."""
    match = df[df["case_id"] == case_id]
    if match.empty:
        raise KeyError(f"no case {case_id!r}")
    return match.iloc[0]


def image_band_for_case(df: pd.DataFrame, case_id: str, n_bins: int = 5) -> pd.Series:
    """The probability band this case falls in, with its held-out accuracy.

    Same equal-count/Wilson-interval machinery as the methylation branch's
    band_for_sample, keyed by case_id instead of sample_index.
    """
    work = df.copy()
    work["band"] = pd.qcut(work["prob_fvptc"], n_bins, labels=False, duplicates="drop")
    band = int(work.loc[work["case_id"] == case_id, "band"].iloc[0])
    bands = probability_bands(df, n_bins=n_bins)
    return bands[bands["band"] == band].iloc[0]


def image_cohort_position(df: pd.DataFrame, case_id: str) -> dict:
    """Where this case sits among all out-of-fold cases for this stage."""
    row = get_case(df, case_id)
    return {
        "n": len(df),
        "prob_rank": int((df["prob_fvptc"] < row["prob_fvptc"]).sum()) + 1,
    }


def image_branch_metrics(results_dir: Path | None = None) -> dict:
    """All image-branch CV stages this build has data for, keyed by stage id.

    A stage with no artifacts on disk is simply absent from the returned
    dict -- callers check membership rather than getting a None mid-dict.
    """
    out = {}
    for stage in IMAGE_STAGES:
        summary = load_image_cv_summary(stage, results_dir)
        case_level = image_case_level_metrics(stage, results_dir)
        if summary is None and case_level is None:
            continue
        out[stage] = {"label": IMAGE_STAGES[stage], "tile_pooled": summary, "case_level": case_level}
    return out


def cohort_position(df: pd.DataFrame, sample_index: int) -> dict:
    """Where this sample sits among all held-out samples.

    Rank 1 = lowest predicted probability / least uncertain.
    """
    row = get_sample(df, sample_index)
    return {
        "n": len(df),
        "prob_rank": int((df["prob_fvptc"] < row["prob_fvptc"]).sum()) + 1,
        "uncertainty_rank": int((df["uncertainty"] < row["uncertainty"]).sum()) + 1,
    }
