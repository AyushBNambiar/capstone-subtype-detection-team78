# Methylation subtype demo

A Gradio app for showing, sample by sample, what the methylation branch
predicted on the 92-sample held-out test set and how confident it was.

## Run

```bash
python3 -m pip install -r app/requirements.txt
python3 -m app.main
```

Run from the repository root. No `code/.env`, no model checkpoints and no
TensorFlow are needed — every input is already committed:

| Input | Supplies |
|---|---|
| `code/thyroid/mc_dropout_true_holdout_result.json` | per-sample predictions, uncertainty, cohort metrics |
| `Dataset/Datasets/ig_full_92/ig_sample*.npy` | per-sample IG attributions |
| `Dataset/Datasets/ig_full_92/probe_ranking_by_mean_abs_ig.csv` | `cg#######` probe IDs |
| `Dataset/Datasets/ig_full_92/escalation_ladder_results_full92.json` | IG convergence tier per sample |
| `Dataset/Results/image_stage{10,13}_cv_summary.json` | image-branch tile-pooled CV MCC/AUC (Stage 1 / Stage 2) |
| `Dataset/Results/image_stage{10,13}_fold{0-4}_results.npz` | per-tile predictions used to compute case-level accuracy live |

## What the numbers mean

Per-sample predictions are **MC Dropout** — the mean over 50 stochastic
forward passes (MCC 0.5591). The README's headline MCC 0.5831 is **standard
inference** with dropout off; per-sample probabilities were never saved for
that path. The Cohort tab lists both, separately labelled. They must not be
mixed.

An "Image branch" tab mirrors the methylation branch's Sample/Cohort split
when image-branch CV artifacts are present: a **Sample** tab browses
individual out-of-fold cases (verdict, P(fvPTC) as tile-vote fraction, tile
count/agreement, calibration band); a **Cohort** tab shows the summary
table and case-level confusion matrix. Like the methylation branch, one
model is shown — the most complete CV run present (fine-tuned over frozen
backbone, when both exist; see `data.IMAGE_STAGES` for what "most complete"
means). All computed live from the committed per-fold `.npz` predictions.
Tile agreement is reported as a raw number, not a validated confidence
signal — still no fusion between the two branches.

## Tests

```bash
python3 -m pytest tests/ -v
```
