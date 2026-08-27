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

#: 'follicolar' in the source tensors: 0 = classical variant, 1 = follicular variant.
SUBTYPES = {0: "cvPTC", 1: "fvPTC"}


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
