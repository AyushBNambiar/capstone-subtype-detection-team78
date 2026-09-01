# Multimodal PTC Subtype Classification — Team 78

Distinguishing **classical papillary thyroid carcinoma (cvPTC)** from **follicular-variant PTC (fvPTC)** using two independently-explainable branches — DNA methylation and histopathology — fused at decision level.

Built on **TCGA-THCA**. Capstone project, PES University (UE23CS441A).

---

## Why

The cvPTC/fvPTC distinction affects prognosis and management, and fvPTC in particular is a well-known source of inter-pathologist disagreement. The goal here is a *second-opinion* tool that produces two independent, cross-checkable lines of evidence — molecular and morphological — rather than a single black-box score, so a borderline case can be reasoned about instead of just labelled.

Two design commitments follow from that, and they constrain most of the decisions in this repo:

- **Explainability is a gate, not a demo.** Integrated Gradients(IG) for the methylation branch, Grad-CAM for the image branch. The image branch is not considered done until Grad-CAM has been run systematically (not on 2–3 cherry-picked tiles) and shown to attend to real morphology.
- **Confidence must be validated before it is reported.** Raw softmax is not confidence. The methylation branch's MC Dropout uncertainty was only accepted as a confidence signal after it was re-checked on the true held-out test set (see below).

---

## Status at a glance

| Branch | State | Headline |
|---|---|---|
| **Methylation (1D CNN)** | ✅ Production model locked in | Test MCC **0.583**, AUC **0.810**, accuracy **0.848** on 92 held-out samples |
| **MC Dropout confidence** | ✅ Validated on held-out data | Confident 54% of cases: MCC **0.738** vs 0.559 full-set |
| **IG explainability** | ✅ Validated on all 92 held-out samples | Completeness check passes for every sample (90 standard-tier, 2 doubled-tier, zero flagged) |
| **Image (2D CNN)** | 🔨 Confound-controlled CV trained, validation gates in progress | Stage 2 (fine-tuned) case-level accuracy **86.8%** (5-fold CV, n=76 cases), above the 81.5% site-only gate |
| **Grad-CAM / DJ-split / negative controls** | 🔜 Planned next | Required before the image branch's result can be called done — see [`docs/image_branch_preregistration.md`](docs/image_branch_preregistration.md) |
| **Fusion** | 🔜 Planned next | Follows once the image branch gates above are cleared |

This README is the narrative of record — the earlier standalone handover doc was folded into it and removed to avoid two documents drifting apart.

---

## Data

Both malignant classes come **exclusively from TCGA-THCA**, using real ICD-O morphology codes: cvPTC = `8260/3`, fvPTC = `8340/3`.

This is load-bearing: mixing sources across classes would invite the model to learn scanner and staining artifacts instead of tumor morphology. The IBIA/AIIMS histology dataset is confined to the benign class (FND) and NIFTP explainability material, and never supplies a malignant subtype — IBIA's taxonomy labels architecture patterns, not diagnoses, so it carries no usable classic-PTC label for either malignant class.

**Cohort:**

- 461 methylation samples (359 cvPTC / 102 fvPTC) → 368 train / 93 test (`random_state=2569`)
- 457 of 461 (99.1%) have a matching TCGA-THCA image case — real patient-level pairing is possible
- All 93 test-split samples are paired; the held-out set is fully multimodal
- 4 label disagreements against TCGA's clinical record were resolved via `consistent_pathology_review`: 3 relabelled to fvPTC, 1 (`TCGA-FY-A3R9`) **excluded** rather than guessed.
- Final held-out test set: **92 samples, 69 cvPTC / 23 fvPTC**

> `TCGA-FY-A4B0`'s relabel **is applied** to the training tensors (`rebuild_final_data.py` / `step8_alternate_probesets.py`) — verified by tracing its exact beta-value row into both `FinalData.npy` and `FilteredSubtypeFinalData.npy` (sum-abs-diff = 0.0, label `1`/fvPTC in both).

Raw TCGA data is **not** in this repo — download it yourself via the GDC/IDC portals under their data use policies. `.gitignore` excludes all slides, tiles, `.npy` tensors and model checkpoints.

---

## Methylation branch

### Architecture

```
raw beta values (485,577 probes)
      │  filtered probe set — 394,337 real probes, zero-padded back to 485,577
      ▼
frozen pan-cancer 1D-CNN backbone       ← pan-cancer-leaky-relu checkpoint, not retrained
      │  penultimate layer embedding (1,942,272-dim)
      ▼
PCA(50)                                 ← fit once on all 368 training samples
      ▼
Dense(16, L2=0.01) → Dropout(0.3) → Dense(2, softmax)
                                          Adam(lr=1e-3), class_weight='balanced'
```

### Why PCA sits between the backbone and the head

Training a dense head directly on the frozen backbone's **1.94-million-dimensional flattened embedding** is infeasible at this sample size (~234 training samples per fold) — the samples-to-parameters ratio is far too low for the head to learn anything beyond a constant prediction. A dimensionality-reduction step is required, and PCA(50) on the embedding was established as the right one through direct comparison:

| Step | Script | Finding |
|---|---|---|
| 1 | `step1_classical_baseline.py` | QDA/SVC on raw probes — SVC weak but positive (MCC 0.106), confirming the raw data carries real signal. |
| 2 | `step2_embedding_diagnostic.py` | SVC on **per-fold-fit** PCA(50) of frozen embeddings → MCC **0.536** / AUC 0.844, stable across folds. Establishes PCA(50) as the dimensionality-reduction step the pipeline needs. |
| 3 | `step3_fixed_methylation_model.py` | Same result reproduced end-to-end from raw beta values through the full production pipeline. |

### What was tried afterwards

Every config below was evaluated over **5 seeds × 5 folds = 25 runs** (`step5_seed_stability_harness.py`), because the original pipeline seeded only `StratifiedKFold` and `PCA` — Keras weight init was unseeded, so reruns picked different "best" configs.

| Experiment | CV MCC | Verdict |
|---|---|---|
| Baseline: raw probes + PCA(50) + Dense(16) | 0.504 ± 0.086 | Reference |
| **Filtered probe set (394,337) + Dense(16)** | **0.529 ± 0.112** | ✅ **Chosen** — best recall (0.730), stays fully neural |
| SVC on PCA(50) | 0.530 ± 0.060 | Tied on MCC but classical ML and lower recall |
| LDA (standalone and PCA-hybrid) | 0.05–0.08 | Failed badly |
| 3-model soft-vote ensemble | 0.405–0.417 | Worse than best single model |
| Differential probe set (10,899) | 0.513 ± 0.117 | No gain |
| Nested per-fold threshold tuning | 0.443 ± 0.103 | No gain, dropped |
| Partial backbone fine-tune (last Conv1D block) | — | **Collapsed** — `val_accuracy` frozen at 0.2162 for 13+ epochs |
| Alternate checkpoints (`standard-relu`, `solid-only`) | 0.559 / 0.491 | CV win did **not** hold on test — checkpoint choice doesn't matter here |
| PCA sweep {20, 35, 50, 75, 100, 150} | all within ±1 std | 50 confirmed as reasonable, not lucky |
| IG-informed reduced probe set (`step17_ig_reduced_probeset_cv.py`, top-K by mean\|IG\| for K∈{100,250,500}) | see script output | Exploratory follow-up using the full-cohort IG ranking; informs future probe-set selection |

SMOTE was **skipped by decision** — synthetic non-patient data cuts against the transparency goal. `class_weight='balanced'` is used instead.

### Final result — one held-out evaluation, run exactly once

| Metric | 25-run seeded CV | **Held-out test (n=92)** |
|---|---|---|
| MCC | 0.5289 ± 0.1117 | **0.5831** |
| AUC | 0.8471 ± 0.0434 | **0.8097** |
| Accuracy | — | **0.8478** |
| fvPTC recall | 0.7299 ± 0.1198 | **0.6522** |
| fvPTC precision | — | **0.7143** |

Confusion matrix `[[63, 6], [8, 15]]` — no collapse. Test MCC landing *above* the CV mean and inside its std band suggests genuine generalization rather than CV overfitting.

### MC Dropout confidence — validated, and weaker than it first looked

The original "confident subset MCC 0.89" figure was computed **in-sample** on training data. Re-run on the true held-out set (`step14_mc_dropout_true_holdout.py`, 50 stochastic passes, threshold = rounded mean per-sample uncertainty):

| | Full test (n=92) | Confident (n=50) | Flagged (n=42) |
|---|---|---|---|
| MCC | 0.5591 | **0.7379** | 0.3977 |
| Accuracy | 0.8370 | **0.9400** | 0.7143 |
| fvPTC recall | 0.6522 | **0.8333** | 0.5882 |

The signal is real and transfers — but it is 0.74, not 0.89, and **46% of cases get flagged for review**, not a small fraction. Fusion design should treat that as a meaningful per-case confidence signal with that caveat attached.

### Explainability — Integrated Gradients, not SHAP

SHAP was evaluated first: both `shap.DeepExplainer` and `shap.GradientExplainer` are incompatible with this backbone — SHAP's TF explainers route gradients through their own renamed-op registry, which doesn't cover every op the frozen backbone uses. This is a library/op-coverage limitation, not a data or model problem, and it motivated the move to Integrated Gradients below. `Explainability.ipynb` documents that SHAP attempt against the original architecture and is kept for reference; it is not the production explainability path.

**Integrated Gradients** (`integrated_gradients.py`) replaced it: it only needs native `tf.GradientTape` autodiff, satisfies the same completeness axiom SHAP values do, and is a standard attribution method in its own right. Baseline is 0.5 per probe (maximal methylation uncertainty — a real "no information" reference for beta values, not an arbitrary zero vector, which would falsely assert "fully unmethylated").

Every attribution goes through a **verify-then-refine escalation ladder** (`ig_escalation_ladder.py`) — Tier 1 (51 steps) → Tier 2 (101 steps) → Tier 3 (non-uniform, refined around the largest gradient jump) → Tier 4 (flagged "unreliable") — rather than trusting an unchecked result. All 92 held-out samples pass the completeness check: 90 at Tier 1, 2 at Tier 2, **zero flagged**. Full 92-sample attribution and probe ranking: `step16_ig_full_probe_ranking.py` → `Dataset/Datasets/ig_full_92/`.

Getting there wasn't clean either: one pathological sample (idx 0) showed a sharp, non-monotonic spike late in its interpolation path under the original zero-vector baseline. A finite-difference check ruled out a gradient bug; a path survey found the same spike pattern in 81% of samples. Fixed two ways — the non-uniform Tier-3 schedule above, and separately, switching to the per-probe mean-baseline described above (`ig_finite_diff_check.py`, `ig_path_survey.py`, `ig_mean_baseline_completeness.py`).

---

## Image branch (in progress)

TCGA-THCA slides here are **multi-instance DICOM WSIs** — one `.dcm` per pyramid level. Use **`wsidicom`, not OpenSlide**; OpenSlide targets SVS/TIFF and is the common wrong assumption.

**Pipeline stages:**

1. **Stage 1 — POC** (`image_stage1_poc.py`) ✅ Pyramid has only 4 levels `[0, 2, 4, 5]`; there is no native ~20× level, so tiles are read at 1024×1024 native ~40× then Lanczos-downsampled 2× to 512×512.
2. **Stage 2 — filtering** (`image_stage2_filtering.py`) ✅ Tissue → blur → ink → thin-line → density. Test-case funnel: 10,416 grid cells → 3,668 tissue-kept → **3,354 final** (91.4% survival).
3. **Stage 3 — full 134-case run** (`image_stage3_full_run.py`) ✅ **134/134 done.** 350,600 tiles, ~130h wall time.
4. Macenko stain normalization (`macenko_stain_norm.py`) ✅ implemented — not yet folded into the training pipeline below.
5. **2D CNN training, case-level split** ✅ EfficientNetB0, confound-controlled 5-fold CV (Stage 1 frozen backbone `image_stage10_confound_cv_train.py`, Stage 2 fine-tuned `image_stage13_finetune_stage2_5fold.py`) — see results below.
6. Grad-CAM validation gate — planned next. EM-site subgroup eval (`image_stage6_em_subgroup_eval.py`) will be rerun against the confound-controlled Stage 1/2 heads.
7. DJ-only split re-evaluation + three negative controls (site-detector, morphology-destroyed, within-site label shuffle) — required by the pre-registration before a positive result counts (see below).
8. Fusion wiring — follows once 6–7 are complete.
9. Demo on `PairedDemoSet` — planned.

### Confound-controlled CV results

Both stages exclude every `TCGA-EM-*` case and all 27 `PairedDemoSet` patients from train **and** val, in every fold (pool: 76 cases, 53 cvPTC / 23 fvPTC). Flat 5-fold CV, **not nested** — nested CV is future work. Case-level accuracy is majority vote over each case's evaluated tiles, computed directly from the committed per-fold `.npz` predictions (`code/thyroid/ImageBranchConfoundControlledCV_Results.ipynb`, `ImageBranchStage2FineTuneCV_Results.ipynb`; also surfaced live in the demo app's "Image branch" tab).

| Stage | Case-level accuracy | cvPTC recall | fvPTC recall | Tile-pooled MCC (mean ± std) |
|---|---|---|---|---|
| Stage 1 — frozen backbone | **81.6%** | 0.887 | 0.652 | 0.279 ± 0.117 |
| Stage 2 — fine-tuned (unfreeze `block6`/`block7`) | **86.8%** | 0.925 | 0.739 | 0.428 ± 0.132 |

Stage 2 improves on every metric over Stage 1, consistently across folds. The pre-registered site-only gate (below) was computed on the *original* EM-included split — this CV already excludes EM, so it's a reference point rather than a like-for-like comparison, and clearing it here is **not** the same as clearing the pre-registration's actual required gates (DJ-only split, three negative controls, Grad-CAM), none of which have been run yet. Read as encouraging, not as a finished result.

### Three confounds found before training anything

Each is documented permanently rather than silently mitigated.

**Nuclear density** (`image_stage2_density_cutoff_calibration.py`) — cvPTC tiles are genuinely denser than fvPTC (p=2.6e-6, Cohen's d=0.70). Since growth pattern *is* the diagnostic distinction, full distribution-matching would fight real biology; both tails are trimmed instead, with cutoffs set by visual calibration rather than blind percentiles.

**TSS site / scanner** (`image_stage2_tss_site_line_check.py`) — the single site `TCGA-EM-*` accounts for **37/69 fvPTC cases and 0/65 cvPTC cases**. Any tile from an EM slide is deterministically fvPTC regardless of content. There is no EM-sourced cvPTC to balance against, so **no split strategy fixes this** — the split is stratified by site anyway (free, strictly better), and an EM-vs-non-EM subgroup evaluation is now a **required** post-training step, reported both tile-pooled and case-level.

**Thin-line artifacts as a second site proxy** — EM tiles are flagged for thin dark lines at 0.28% vs 9.07% elsewhere, a **~32× gap**. Line presence is itself an independently-learnable proxy for class. Two filter rules were refined after visual inspection: the ink detector's hue threshold was tightened (dense hematoxylin resembles ink in hue space), and the blur detector was replaced with a texture-based measure.

Tissue detection was also refined during scaling checks: full-res tissue re-verification now reuses the slide-level Otsu threshold rather than re-fitting per tile, which recovers real tissue on densely-stained slides. One case went from 1,363 → **6,206** tiles after the refinement (4.55×).

### Split

`image_stage3_build_split.py` → `Dataset/Datasets/image_branch_case_split.csv`. Split is **case-level, before tiling** — tile-level splitting would leak patient identity across train/test.

Train 107 (53 cv / 54 fv), test 27 (12 cv / 15 fv). The 27 test cases are exactly the `PairedDemoSet` overlap, which landed at 20.1% of cases on its own — so **the test set is determined by which patients happened to have both records**, with no slack left to correct site/class skew.

### Pre-registered baseline (before any CNN is trained)

[`docs/image_branch_preregistration.md`](docs/image_branch_preregistration.md) — written before any 2D CNN has been trained, so the numbers can't be adjusted post-hoc. A site-only classifier (no pixels, just the TCGA TSS barcode) already scores **0.815** test / **0.858** cohort accuracy, driven by three independent site proxies (class-site collapse, line-artifact rate, tile yield). Any case-level CNN result at or below ~0.82 is uninterpretable. Required gates before a positive result is reported: a DJ-only split re-evaluation (the only genuinely mixed-class site) plus negative controls.

---

## Demo

A Gradio app (`app/`) walks through the methylation branch's predictions on the 92-sample held-out set: verdict, MC Dropout confidence, per-sample IG attribution, escalation tier, and held-out calibration context (how often the held-out set was right at that confidence level, using equal-count probability bands with Wilson intervals). No `code/.env`, checkpoints, or TensorFlow needed — every input is already committed. The sample dropdown deliberately shows no ground-truth label (`Sample #N` only) — the prediction has to stand on its own before the answer is revealed.

```bash
python3 -m pip install -r app/requirements.txt
python3 -m app.main        # run from the repository root
python3 -m pytest tests/ -v # 77 tests, app/data.py + app/panels.py
```

An **Image branch** tab mirrors the methylation branch's own Sample/Cohort split: a **Sample** tab browses individual out-of-fold cases (verdict, P(fvPTC) as the fraction of that case's tiles voting fvPTC, tile count/agreement, and a calibration band), with a stage switch between Stage 1 (frozen backbone) and Stage 2 (fine-tuned); a **Cohort** tab shows the CV summary table and case-level confusion matrices for both stages. Everything is computed live from the committed `.npz` per-tile predictions, when those artifacts are present. Tile agreement is shown as a raw descriptive number, not as a validated confidence signal — that check hasn't been done for the image branch the way MC Dropout was for methylation. Still no fusion between the two branches. Per-sample methylation probabilities shown are MC Dropout (MCC 0.5591) — distinct from the README's headline MCC 0.5831, which is standard inference with dropout off; the Cohort tab labels both separately.

This is **Phase 1** — everything above runs off committed JSON/`.npy` files, no model access required. **Phase 2** (`code/scripts/export_demo_predictions.py`, standard-inference predictions with real patient barcodes instead of `Sample #N`) is specced in [`docs/RUNBOOK_demo_on_model_machine.md`](docs/RUNBOOK_demo_on_model_machine.md) and will be built on a machine holding the model artifacts. Details and test instructions: [`app/README.md`](app/README.md).

---

## Repository layout

Only code, docs and small metadata are tracked. Bulk data, tiles, tensors and checkpoints are gitignored.

```
├── app/                     Gradio demo — see app/README.md
│   ├── main.py               app entrypoint
│   ├── data.py                loads predictions, IG attributions, calibration bands
│   └── panels.py              result card, stat tiles, charts
├── tests/                   77 passing — app/data.py + app/panels.py
├── code/
│   ├── config.py                 loads paths from .env (not committed)
│   ├── preprocessing/            ThyroidDataset.ipynb — builds training tensors
│   ├── thyroid/
│   │   ├── FinalModel_modified.ipynb          current methylation notebook
│   │   ├── FinalModel.ipynb                   earlier version, kept for history
│   │   ├── MachineLearningModels.ipynb        exploratory classical-ML sweep, not the production path
│   │   ├── Explainability.ipynb               SHAP exploration notebook, superseded by IG below
│   │   ├── MethylationRemediation.ipynb / MethylationResultsVisualization.ipynb   generated by build_*_notebook.py, not hand-edited
│   │   └── *_result.json                      MC Dropout + PCA sweep results
│   └── scripts/
│       ├── step1–step4      PCA-based dimensionality reduction: rationale and validation
│       ├── step5–step15     seeded harness, fine-tuning, lock-in, calibration, sweeps
│       ├── step16–step17    IG full-cohort attribution + IG-informed reduced probe set
│       ├── ig_*.py          IG implementation, escalation ladder, and baseline/path validation
│       ├── shap_*.py        SHAP exploration (see Explainability above), superseded by IG
│       ├── image_stage1–3   POC → filtering → full tiling run
│       ├── download_*.py    TCGA-THCA slides (IDC), IBIA benign
│       └── rebuild_final_data.py  rebuilds tensors with label corrections applied
├── Dataset/
│   ├── Datasets/            cohort tables, case lists, split CSV, IBIA metadata, ig_full_92/
│   ├── Results/
│   │   ├── {Differential,Filtered,Unfiltered}{Cancer,Subtype}/   per-classifier CV result CSVs
│   │   │                        (SVC/LGBM/QDA/RF/NeuralNetwork/Logistic-elastic/Dummy) from the
│   │   │                        classical-ML sweep in MachineLearningModels.ipynb, one folder per
│   │   │                        probe-set (Differential/Filtered/Unfiltered) × label (Cancer/Subtype)
│   │   │                        combination — exploratory, not the production methylation path
│   │   └── image_stage*, step*   image-branch and methylation-branch CV/lock-in artifacts (see above)
│   ├── TCGA_Tiles/_manifests/   per-case tiling manifests (resumability state)
│   ├── conda/spec-file.txt  conda environment spec (linux-64)
│   └── tcga_thca_download_subset.csv   the 134-case download plan
├── code/Datasets/           NOT the same directory as Dataset/Datasets/ above — a separate
│                              GDC_samples.csv snapshot. The real cohort-data directory is
│                              Dataset/Datasets/ (capital D, project root), which is what
│                              config.py's THYROID_PATH points at.
└── docs/
    ├── RUNBOOK_demo_on_model_machine.md    Phase 2 export procedure
    └── image_branch_preregistration.md     pre-registered image-branch baseline, written before training
```

---

## Setup

```bash
conda create --name capstone78 --file Dataset/conda/spec-file.txt
conda activate capstone78
```

Then copy [`code/.env.example`](code/.env.example) to `code/.env` and fill in absolute paths — `config.py` reads these and nothing resolves without them:

```dotenv
CODE_PATH=/abs/path/to/code
GDC_PATH=/abs/path/to/TCGA/gdc-downloads
RAW_THYROID_PATH=/abs/path/to/rawdata
THYROID_PATH=/abs/path/to/Dataset/Datasets
MODEL_PATH=/abs/path/to/Dataset/Models
RESULTS_PATH=/abs/path/to/Dataset/Results
TENSORBOARD_PATH=/abs/path/to/Dataset/Tensorboard
```

The image-branch scripts additionally use hardcoded `SLIDES_ROOT` / `OUT_ROOT` constants at the top of each file — set them for your machine.

Not using conda? [`code/requirements.txt`](code/requirements.txt) is an unpinned pip alternative to the conda spec-file above, covering `code/scripts` and `code/thyroid` notebooks (the demo app has its own `app/requirements.txt`, no conda/TensorFlow needed).

### Running

Methylation scripts run standalone from the repo root:

```bash
PYTHONPATH=code python code/scripts/step3_fixed_methylation_model.py   # production pipeline, end to end
PYTHONPATH=code python code/scripts/step11_final_lockin_and_test_eval.py
PYTHONPATH=code python code/scripts/step14_mc_dropout_true_holdout.py
```

Image branch, in order — smoke-test on a subset before the full run:

```bash
python code/scripts/image_stage3_smoketest.py       # small isolated subset
python code/scripts/image_stage3_build_split.py     # split BEFORE tiling
python code/scripts/image_stage3_full_run.py        # 20 workers, resumable
```

The full run is **resumable and fault-isolated**: a per-case manifest is written to `Dataset/TCGA_Tiles/_manifests/` only after that case's tiles are fully saved, so an interrupted case is reprocessed cleanly rather than left half-written. Per-case exceptions (e.g. a single `wsidicom` read error) are caught and logged instead of propagating, so one bad case can't take down the other 19 workers.

---

## Working conventions

These reflect how the project is run:

- **Verify against real files and output before reporting anything done.** Exit codes and summaries alone aren't treated as sufficient evidence of correctness.
- **Flag ambiguity instead of guessing or silently adapting.** Unclear scope, naming or hardcoded paths get asked about.
- **Never silently pick a side on a genuine label ambiguity.** `TCGA-FY-A3R9` was dropped, not resolved by preferring one source.
- **Negative results stay on record**, so nobody re-runs the same comparison later expecting a different answer.

---

## Roadmap

- Grad-CAM validation, the DJ-only split re-evaluation, and the three negative controls (site-detector, morphology-destroyed, within-site label shuffle) for the image branch — see [`docs/image_branch_preregistration.md`](docs/image_branch_preregistration.md)
- Decision-level fusion of the methylation and image branches, once the image branch gates above are cleared
- Demo Phase 2 (`code/scripts/export_demo_predictions.py`, real barcodes + standard-inference predictions) — see [`docs/RUNBOOK_demo_on_model_machine.md`](docs/RUNBOOK_demo_on_model_machine.md)
- CpG probe annotation, results table, Docker/ONNX packaging

---

## Attribution & license

The pan-cancer methylation backbone and the original preprocessing approach derive from prior published work — see `Dataset/Datasets/GDC_samples.csv` for pan-cancer pretraining data provenance. The 121GB raw pan-cancer download itself was not retained; the trained checkpoints are.

Licensed under **GPL-3.0** — see [`LICENSE`](LICENSE).
