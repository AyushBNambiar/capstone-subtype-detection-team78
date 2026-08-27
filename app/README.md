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

## What the numbers mean

Per-sample predictions are **MC Dropout** — the mean over 50 stochastic
forward passes (MCC 0.5591). The README's headline MCC 0.5831 is **standard
inference** with dropout off; per-sample probabilities were never saved for
that path. The Cohort tab lists both, separately labelled. They must not be
mixed.

The image branch has no trained model, so this demo covers one branch of the
intended two and performs no fusion.

## Tests

```bash
python3 -m pytest tests/ -v
```
