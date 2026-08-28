"""
Stage 11: builds ImageBranchConfoundControlledCV_Results.ipynb -- the source
of truth for review figures on the confound-controlled baseline (EM +
PairedDemoSet fully excluded, flat 5-fold CV, pre-committed hyperparameters).
Every cell loads real data from Dataset/Results/image_stage10_* and
image_stage5_baseline_metrics.json at notebook-execution time -- nothing is
hand-pasted, except the two already-independently-verified EM-vs-non-EM
numbers in the final section (explicitly labeled as such, no rerun needed).

Mirrors code/scripts/build_results_visualization_notebook.py's cell-building
convention (code()/md() helpers, raw nbformat-4 JSON), but uses matplotlib
(not Plotly) per this deliverable's explicit spec.
"""
import json
from pathlib import Path


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


cells = []

cells.append(md("""# Image Branch: Confound-Controlled Baseline -- Flat 5-Fold CV Results

**Confound-controlled baseline (EM fully excluded), flat 5-fold CV, pre-committed hyperparameters.**

> **SCOPE NOTICE, read before interpreting anything below:** this is a **FLAT 5-fold CV**, **NOT nested CV**. This was a deliberate scope choice for this week's review timeline -- nested CV is the more rigorous long-term approach and is explicitly planned as future work post-review, not attempted here. Do not mistake these numbers for a final, fully-validated methodology.

**Confound handling:** every `TCGA-EM-*` case (100% fvPTC / 0% cvPTC in this cohort, a documented technical shortcut) AND every one of the 27 frozen PairedDemoSet patients (`docs/paired_demo_holdout_final.csv` -- permanently reserved for a single once-only evaluation after both branches are locked, mirroring the methylation branch's own one-shot-held-out discipline) are excluded from **both train and val, in every fold**. Pool: 76 cases (53 cvPTC / 23 fvPTC) out of the original 134.

**Pre-committed hyperparameters (fixed BEFORE seeing any fold's results, not tuned after):** head dropout 0.5 (up from the stage-5 baseline's 0.3), L2=1e-3 on the head's Dense layers (stage 5 had none), fresh per-fold tile-level balanced class weights (`sklearn.utils.class_weight.compute_class_weight('balanced', ...)` computed from that fold's actual train-tile labels). Everything else (lr=1e-3 Adam, batch_size=32, steps_per_epoch=300, validation_steps=50, epochs cap=5, `EarlyStopping(patience=3, restore_best_weights=True)`) is identical to the stage-5 baseline, keeping the comparison a small number of deliberate, named changes -- not a confound of its own.

**Known contamination in the comparison baseline:** the stage-5 full-data run this is compared against is retroactively confirmed **doubly confound-affected** -- EM-site AND its entire validation split being 100% (27/27) the PairedDemoSet cohort (the same cohort now permanently firewalled off). Its `restore_best_weights` epoch selection was directly informed by performance on that cohort. Treat stage 5's numbers as a confound-affected diagnostic reference point, not a clean baseline."""))

cells.append(code("""import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/home/pesu-rf/capstone_local_data/Results")  # this run's log/fold outputs (internal NVMe, not the USB drive -- see image_stage10_confound_cv_train.py)
BASELINE_RESULTS_DIR = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results")  # stage-5 baseline JSON, an earlier unrelated run left in place on the USB drive
N_FOLDS = 5
plt.rcParams['figure.dpi'] = 100
"""))

cells.append(md("""## 1. Per-fold train/val loss and accuracy curves

Loaded directly from `image_stage10_cv_training_log.csv` (every epoch of every fold, not just final numbers)."""))

cells.append(code("""log_rows = []
with open(RESULTS_DIR / "image_stage10_cv_training_log.csv") as f:
    for r in csv.DictReader(f):
        log_rows.append(r)

fig, axes = plt.subplots(2, N_FOLDS, figsize=(4 * N_FOLDS, 7), sharey='row')
for fold in range(N_FOLDS):
    fold_rows = [r for r in log_rows if int(r['fold']) == fold]
    epochs = [int(r['epoch']) for r in fold_rows]
    train_loss = [float(r['loss']) for r in fold_rows]
    val_loss = [float(r['val_loss']) for r in fold_rows]
    train_acc = [float(r['accuracy']) for r in fold_rows]
    val_acc = [float(r['val_accuracy']) for r in fold_rows]

    axes[0, fold].plot(epochs, train_loss, 'o-', label='train', color='#1f77b4')
    axes[0, fold].plot(epochs, val_loss, 'o-', label='val', color='#d62728')
    axes[0, fold].set_title(f'Fold {fold}')
    axes[0, fold].set_xlabel('epoch')
    if fold == 0:
        axes[0, fold].set_ylabel('loss')
        axes[0, fold].legend()

    axes[1, fold].plot(epochs, train_acc, 'o-', label='train', color='#1f77b4')
    axes[1, fold].plot(epochs, val_acc, 'o-', label='val', color='#d62728')
    axes[1, fold].set_xlabel('epoch')
    if fold == 0:
        axes[1, fold].set_ylabel('accuracy')

fig.suptitle('Per-fold train/val loss and accuracy -- FLAT 5-fold CV (not nested)')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 2. Mean +/- std MCC / AUC / Recall across the 5 folds

Loaded from each fold's `image_stage10_fold{N}_results.json` (computed from real predictions on that fold's held-out validation cases, not from Keras' native loss/accuracy tracking)."""))

cells.append(code("""fold_results = {}
for fold in range(N_FOLDS):
    with open(RESULTS_DIR / f"image_stage10_fold{fold}_results.json") as f:
        fold_results[fold] = json.load(f)

metrics = ['mcc', 'auc', 'recall']
metric_labels = ['MCC', 'AUC', 'Recall']
means = [np.mean([fold_results[f][m] for f in range(N_FOLDS)]) for m in metrics]
stds = [np.std([fold_results[f][m] for f in range(N_FOLDS)]) for m in metrics]

print('Full per-fold breakdown:')
for f in range(N_FOLDS):
    r = fold_results[f]
    print(f"  fold {f}: MCC={r['mcc']:.4f}  AUC={r['auc']:.4f}  Recall={r['recall']:.4f}  Acc={r['accuracy']:.4f}  (n_eval={r['n_eval_tiles']} tiles)")
print()
for m, lbl, mean, std in zip(metrics, metric_labels, means, stds):
    print(f'{lbl}: {mean:.4f} +/- {std:.4f}')

fig, ax = plt.subplots(figsize=(6, 5))
ax.bar(metric_labels, means, yerr=stds, capsize=8, color=['#4c72b0', '#55a868', '#c44e52'])
for i, (m, s) in enumerate(zip(means, stds)):
    ax.text(i, m + s + 0.02, f'{m:.3f}\\n+/-{s:.3f}', ha='center')
ax.set_ylabel('Score')
ax.set_ylim(-0.2, 1.0)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_title('Confound-controlled CV: mean +/- std across 5 folds\\n(FLAT CV, not nested)')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 3. Case-level aggregated confusion matrix (summed across all 5 folds)

**Case is the diagnostic unit, not tile.** Each case's tile-level predictions are aggregated via **majority vote** (the fraction of that case's evaluated tiles predicted fvPTC, thresholded at 0.5) to get one predicted label per case -- an explicit, documented choice, not the only valid aggregation method (mean predicted probability, or a different threshold, would be reasonable alternatives). Confusion matrix is then built over every case evaluated across all 5 folds combined."""))

cells.append(code("""case_true, case_pred = {}, {}
for fold in range(N_FOLDS):
    npz = np.load(RESULTS_DIR / f"image_stage10_fold{fold}_results.npz")
    y_true, y_pred, case_ids = npz['y_true'], npz['y_pred'], npz['case_ids']
    per_case_preds = defaultdict(list)
    per_case_true = {}
    for t, p, cid in zip(y_true, y_pred, case_ids):
        per_case_preds[cid].append(p)
        per_case_true[cid] = t  # constant per case
    for cid in per_case_preds:
        case_true[cid] = int(per_case_true[cid])
        case_pred[cid] = int(np.mean(per_case_preds[cid]) >= 0.5)  # majority vote

case_ids_all = list(case_true.keys())
print(f'Total unique cases aggregated across all 5 folds: {len(case_ids_all)}')

cm = np.zeros((2, 2), dtype=int)  # rows=true, cols=pred
for cid in case_ids_all:
    cm[case_true[cid], case_pred[cid]] += 1

labels = ['cvPTC', 'fvPTC']
fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(cm, cmap='Greens')
ax.set_xticks([0, 1]); ax.set_xticklabels([f'Pred {l}' for l in labels])
ax.set_yticks([0, 1]); ax.set_yticklabels([f'True {l}' for l in labels])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16)
ax.set_title('Case-level confusion matrix\\n(majority-vote aggregation, summed across 5 folds)')
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
print(f'cvPTC recall (specificity): {tn/(tn+fp) if (tn+fp) else float(\"nan\"):.3f}')
print(f'fvPTC recall (sensitivity): {tp/(tp+fn) if (tp+fn) else float(\"nan\"):.3f}')
print(f'Case-level accuracy: {(tp+tn)/cm.sum():.3f}')
"""))

cells.append(md("""## 4. Comparison: today's full-data (confound-affected) baseline vs. this confound-controlled CV run

**Caution on the baseline side:** the stage-5 numbers below come from a run retroactively confirmed doubly confound-affected (EM-site AND a validation split that was 100% the now-firewalled PairedDemoSet cohort) -- shown for reference/contrast, not as a trustworthy number in its own right."""))

cells.append(code("""with open(BASELINE_RESULTS_DIR / "image_stage5_baseline_metrics.json") as f:
    baseline = json.load(f)

comp_metrics = ['mcc', 'auc', 'recall', 'accuracy']
comp_labels = ['MCC', 'AUC', 'Recall', 'Accuracy']
baseline_vals = [baseline[m] for m in comp_metrics]
cv_means = [np.mean([fold_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]
cv_stds = [np.std([fold_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]

x = np.arange(len(comp_labels))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width/2, baseline_vals, width, label='Stage-5 full-data\\n(EM + PairedDemoSet contaminated)', color='#c44e52')
ax.bar(x + width/2, cv_means, width, yerr=cv_stds, capsize=5,
       label='Confound-controlled CV\\n(mean +/- std, 5 folds)', color='#55a868')
ax.set_xticks(x); ax.set_xticklabels(comp_labels)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_ylabel('Score')
ax.set_title('Stage-5 (confound-affected) baseline vs. confound-controlled CV')
ax.legend()
plt.tight_layout()
plt.show()

print('Stage-5 baseline (bounded', baseline['n_tiles'], 'tiles):', {k: round(baseline[k], 4) for k in comp_metrics})
print('Confound-controlled CV mean:', {l: round(v, 4) for l, v in zip(comp_labels, cv_means)})
"""))

cells.append(md("""## 5. EM-vs-non-EM accuracy gap (already-computed, reference only)

These two numbers were computed earlier today (`image_stage6_em_subgroup_eval.py`, against the stage-5 model) and are not rerun here -- shown as fixed reference values, explicitly labeled as such, not loaded from a file like every other chart above."""))

cells.append(code("""em_acc, non_em_acc = 0.7621, 0.6079  # image_stage6_em_subgroup_eval.py, 2026-08-24 -- not rerun here
gap = em_acc - non_em_acc

fig, ax = plt.subplots(figsize=(5, 5))
bars = ax.bar(['EM-sourced', 'non-EM-sourced'], [em_acc, non_em_acc], color=['#c44e52', '#4c72b0'])
for b, v in zip(bars, [em_acc, non_em_acc]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.4f}', ha='center')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1.0)
ax.set_title(f'Stage-5 model: EM vs non-EM test accuracy\\ngap = {gap:+.4f} ({gap*100:+.1f}pp)')
plt.tight_layout()
plt.show()

print(f'EM accuracy: {em_acc}, non-EM accuracy: {non_em_acc}, gap: {gap:+.4f} ({gap*100:+.1f} percentage points)')
print('>5pp gap -- reportable evidence of site-shortcut exploitation per docs/image_branch_tss_site_confound_check.md')
"""))

cells.append(md("""## Summary

- Section 1: per-fold curves show real training dynamics for every fold, not just final numbers.
- Section 2: mean +/- std MCC/AUC/Recall across 5 folds, from real per-tile predictions (Keras' native metrics don't include these).
- Section 3: the case-level (not tile-level) confusion matrix is the honest diagnostic-unit view -- tile counts inflate apparent sample size relative to the number of independent patients.
- Section 4: comparison against the stage-5 baseline, which is itself confound-affected (EM + PairedDemoSet) -- read as context, not a trustworthy reference point.
- Section 5: the EM-site shortcut gap, for context on why this confound-controlled rerun exists at all.

**Reminder: flat 5-fold CV, not nested. Nested CV is planned future work post-review, not this document's methodology.**"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_path = Path('/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/thyroid/ImageBranchConfoundControlledCV_Results.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Wrote', out_path)
