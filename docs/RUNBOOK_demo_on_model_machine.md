# Runbook — running the demo on the model-training machine

This is the Phase 2 procedure. It upgrades the Gradio demo from the committed
MC Dropout results to **standard-inference predictions with real patient
barcodes**, by running an export script that only works where the model
artifacts live.

Everything here assumes you are on the machine that holds the trained model —
the one with `MODEL_PATH/pan-cancer-leaky-relu` and the beta-value tensors.
On any other machine the demo still runs (Phase 1); it just shows
`Sample #N` instead of barcodes and reports MC Dropout numbers.

---

## 0. What Phase 1 already gives you

Before doing anything on the model machine, confirm the demo runs at all:

```bash
git checkout frontend
python3 -m pip install -r app/requirements.txt
python3 -m pytest tests/ -v
python3 -m app.main
```

This needs **no** model artifacts, no `code/.env`, and no TensorFlow. It reads
files already committed to the repo. If this does not work, fix it before
going further — Phase 2 changes the data, not the app.

---

## 1. Prerequisites on the model machine

| Requirement | How to check |
|---|---|
| Conda env from the project spec | `conda activate capstone78` |
| `code/.env` exists and resolves | `PYTHONPATH=code python -c "from config import MODEL_PATH, THYROID_PATH, RAW_THYROID_PATH; print(MODEL_PATH, THYROID_PATH, RAW_THYROID_PATH)"` |
| Frozen backbone checkpoint | `ls $MODEL_PATH/pan-cancer-leaky-relu` |
| Filtered training tensors | `ls $THYROID_PATH/FilteredSubtypeFinalData.npy` |
| Cached embeddings (optional, saves ~20 min) | `ls $THYROID_PATH/filtered_subtype_{train,test}_embeddings.npy` |
| Raw beta-value files (for barcodes) | `ls $RAW_THYROID_PATH/{cvPTC,fvPTC}_beta_values_unprocessed.txt` |

If the test embeddings are missing, the export extracts them and saves them —
slow the first time, instant afterwards.

**Do not run this on a machine where `TCGA-FY-A4B0`'s relabel has been applied
to the tensors but the README still says it hasn't.** The export reproduces
whatever the tensors currently contain; a half-applied correction produces a
table that disagrees with the reported metrics, and the sanity gate will catch
it as a drift failure.

---

## 2. What Phase 2 adds, and what has to be written first

**As of this writing, `code/scripts/export_demo_predictions.py` does not exist
yet.** Phase 1 (Tasks 1-4 of the implementation plan) is committed and working;
Phase 2 is Task 5 of that plan and was deliberately left unimplemented because
it cannot be written or tested on a machine without the model artifacts.

Task 5 of `docs/superpowers/plans/2026-08-27-gradio-methylation-demo.md`
contains the complete code and step-by-step procedure. It delivers three
things, and all three belong to the same task:

1. `code/scripts/export_demo_predictions.py` — the export itself.
2. `data.load_standard_predictions()` plus a barcode branch in
   `sample_choices` — so the app can read the CSV.
3. A change to `app/main.py` (Task 5, Steps 11-12) making the app **prefer**
   the exported CSV and fall back to the JSON, plus a source note under the
   header saying which path is on screen.

Without item 3, the export produces a CSV that nothing reads. Do not stop at
step 2.

Work through Task 5 on the model machine, then continue with this runbook.

---

## 3. Run the export

```bash
cd <repo root>
conda activate capstone78
PYTHONPATH=code python code/scripts/export_demo_predictions.py
```

Expect roughly 5-25 minutes depending on whether embeddings are cached.

### What a successful run prints

```
Train: (368, 485577), cvPTC=..., fvPTC=...
Test:  (92, 485577), cvPTC=69, fvPTC=23
Loading frozen pan-cancer base model...
Barcode recovery verified against y_test for all 92 samples.
Sanity gate passed: MCC=0.5831 AUC=0.8097 Acc=0.8478
Wrote Dataset/Datasets/demo/methylation_demo_predictions.csv
```

Both middle lines matter. Neither is decorative.

---

## 4. When it fails — and why you should not work around it

The script has two deliberate abort points. **Both are findings, not
obstacles.** Do not edit the script to skip them.

### `Barcode recovery FAILED`

The labels derived from the rebuilt patient index did not match `y_test`.

This is a real possibility, not a theoretical one. `step14` reads
`FilteredSubtypeFinalData.npy`, which the filtered-probe pipeline builds —
**not** `FinalData.npy`, which `rebuild_final_data.py` builds. If those two
used different sample orderings, the recovered barcodes are wrong.

The failure is protecting you from attaching **the wrong patient's barcode to
a prediction**, which is the worst thing this demo could do in front of a
review panel.

What to do:

1. Re-run with `--anonymous` to export everything except barcodes:
   ```bash
   PYTHONPATH=code python code/scripts/export_demo_predictions.py --anonymous
   ```
   You still gain standard-inference probabilities; the dropdown keeps
   `Sample #N`.
2. Separately, find out which script built `FilteredSubtypeFinalData.npy` and
   whether it preserved the `rebuild_final_data.py` ordering. If it saved a
   sample index anywhere, use that instead of re-deriving — a saved index
   beats a reconstructed one.

### `Sanity gate FAILED`

The recomputed held-out metrics no longer land on MCC 0.5831 / AUC 0.8097 /
accuracy 0.8478.

This means the locked-in recipe has drifted — different tensors, a different
checkpoint, or an applied label correction. The gate exists so a drifted model
cannot quietly ship numbers that disagree with the report.

What to do: **stop and find out what changed.** If the drift is intentional
(for example, `TCGA-FY-A4B0`'s relabel was finally applied), update the
expected values in the script *and* the figures in the README and the app's
Cohort tab together, in one commit, so no two places disagree.

---

## 5. Verify the output

```bash
head -3 Dataset/Datasets/demo/methylation_demo_predictions.csv
wc -l Dataset/Datasets/demo/methylation_demo_predictions.csv     # expect 93
```

Barcodes should look like `TCGA-BJ-A0Z0-01A` — no `_cvPTC` / `_fvPTC` suffix.
If the suffix is present the class label is leaking into the dropdown, which
defeats the demo; that is a bug to fix before showing anyone.

Then:

```bash
python3 -m pytest tests/ -v
python3 -m app.main
```

In the browser, confirm:

1. The dropdown shows barcodes, not `Sample #N`.
2. The line under the header reads *"Predictions: standard inference (dropout
   off); uncertainty from MC Dropout."*
3. The Cohort tab still lists the two prediction paths separately.

---

## 6. Commit and push

```bash
git add Dataset/Datasets/demo/methylation_demo_predictions.csv
git commit -m "Export standard-inference predictions with recovered barcodes"
git push origin frontend
```

The CSV is ~10KB and belongs in the repo — it is what lets the demo run on any
machine afterwards, including the laptop you present from.

---

## 7. Presenting from a different machine

Once the CSV is committed, the model machine is no longer needed:

```bash
git pull
python3 -m pip install -r app/requirements.txt
python3 -m app.main
```

The app prefers the exported CSV and falls back to the committed MC Dropout
JSON when it is absent, so a stale clone degrades to Phase 1 rather than
breaking.

---

## What the demo does and does not claim

Worth having straight before a review panel asks:

- **Predictions are precomputed, not live.** The app never loads TensorFlow.
  Say so if asked; it is a deployment choice, not a hidden shortcut.
- **Two prediction paths exist and are not interchangeable.** Standard
  inference scores MCC 0.5831. MC Dropout, the mean over 50 stochastic passes,
  scores 0.5591 and is what produces the per-sample uncertainty. The Cohort tab
  lists both, labelled.
- **The confident/flagged split is real but not free.** Confident-subset MCC is
  0.7379 against 0.5591 full-set — but **46% of cases get flagged for review**.
  The earlier 0.89 figure was computed in-sample on training data and does not
  hold.
- **This is one branch of two.** The image branch has no trained model, so the
  demo shows no morphological evidence and performs no fusion.
