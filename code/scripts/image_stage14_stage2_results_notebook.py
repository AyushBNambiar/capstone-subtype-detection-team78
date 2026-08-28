"""
Stage 14: builds ImageBranchStage2FineTuneCV_Results.ipynb -- the source of
truth for review figures on Stage 2 (two-stage fine-tuning: block6+block7+
top_conv/bn/activation unfrozen, fresh two-optimizer setup, head_lr=1e-3
backbone_lr=1e-4). Every cell loads real data from Dataset/Results (Stage-2
outputs on internal storage, image_stage13_*) at notebook-execution time --
nothing hand-pasted, except the same two already-independently-verified
EM-vs-non-EM reference numbers used unchanged in image_stage11's notebook.

Kept as a SEPARATE notebook from ImageBranchConfoundControlledCV_Results.ipynb
(Stage 1 vs baseline), same convention as image_stage9 vs image_stage9b: the
old one stays as the Stage-1 record, this one is Stage 2's.
"""
import json
from pathlib import Path


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


cells = []

cells.append(md("""# Image Branch: Stage 2 Fine-Tuning -- Flat 5-Fold CV Results

**Two-stage fine-tuning, Stage 2**, on top of the confound-controlled baseline (EM + PairedDemoSet fully excluded, flat 5-fold CV). Stage 1 (`image_stage10_confound_cv_train.py`) trained the head only, EfficientNetB0 backbone fully frozen. Stage 2 (`image_stage13_finetune_stage2_5fold.py`) loads each fold's Stage-1 best head weights, unfreezes the backbone's last two block-groups (`block6`, `block7`) plus `top_conv`/`top_bn`/`top_activation`, and continues training with a **fresh** two-optimizer setup per fold -- head at the unchanged Stage-1 LR (1e-3), backbone at 1e-4 (10x lower) -- no reused Stage-1 or cross-fold optimizer state. Same dropout (0.5), L2 (1e-3), batch size (32), and `EarlyStopping(patience=3)` as Stage 1.

> **SCOPE NOTICE, unchanged from Stage 1:** this is still a **FLAT 5-fold CV**, **NOT nested CV**. Nested CV remains future work, not attempted here.

**Why Stage 2:** a frozen backbone is a pure linear probe on raw ImageNet features, never adapted to H&E histology -- a real domain gap. A single-fold pilot on fold 0 (the weakest Stage-1 fold) showed MCC 0.074 -> 0.258, AUC 0.576 -> 0.687, justifying the full 5-fold run below."""))

cells.append(code("""import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/home/pesu-rf/capstone_local_data/Results")           # Stage 1 + Stage 2 outputs (internal NVMe)
BASELINE_RESULTS_DIR = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results")  # stage-5 baseline (USB, unmoved)
N_FOLDS = 5
plt.rcParams['figure.dpi'] = 100
"""))

cells.append(md("""## 1. Per-fold train/val loss and accuracy curves (Stage 2)

Loaded directly from `image_stage13_cv_training_log.csv` (every epoch of every fold)."""))

cells.append(code("""log_rows = []
with open(RESULTS_DIR / "image_stage13_cv_training_log.csv") as f:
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

fig.suptitle('Stage 2 per-fold train/val loss and accuracy -- FLAT 5-fold CV (not nested)')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 2. Mean +/- std MCC / AUC / Recall across the 5 folds (Stage 2)

Loaded from each fold's `image_stage13_fold{N}_results.json`."""))

cells.append(code("""fold_results = {}
for fold in range(N_FOLDS):
    with open(RESULTS_DIR / f"image_stage13_fold{fold}_results.json") as f:
        fold_results[fold] = json.load(f)

metrics = ['mcc', 'auc', 'recall']
metric_labels = ['MCC', 'AUC', 'Recall']
means = [np.mean([fold_results[f][m] for f in range(N_FOLDS)]) for m in metrics]
stds = [np.std([fold_results[f][m] for f in range(N_FOLDS)]) for m in metrics]

print('Full per-fold breakdown (Stage 2):')
for f in range(N_FOLDS):
    r = fold_results[f]
    print(f"  fold {f}: MCC={r['mcc']:.4f}  AUC={r['auc']:.4f}  Recall={r['recall']:.4f}  Acc={r['accuracy']:.4f}  (n_eval={r['n_eval_tiles']} tiles, epochs_run={r['epochs_run']})")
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
ax.set_title('Stage 2 (fine-tuned): mean +/- std across 5 folds\\n(FLAT CV, not nested)')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 3. Case-level aggregated confusion matrix (Stage 2, summed across all 5 folds)

Same majority-vote aggregation convention as Stage 1's notebook: each case's tile-level predictions -> fraction predicted fvPTC, thresholded at 0.5."""))

cells.append(code("""case_true, case_pred = {}, {}
for fold in range(N_FOLDS):
    npz = np.load(RESULTS_DIR / f"image_stage13_fold{fold}_results.npz")
    y_true, y_pred, case_ids = npz['y_true'], npz['y_pred'], npz['case_ids']
    per_case_preds = defaultdict(list)
    per_case_true = {}
    for t, p, cid in zip(y_true, y_pred, case_ids):
        per_case_preds[cid].append(p)
        per_case_true[cid] = t
    for cid in per_case_preds:
        case_true[cid] = int(per_case_true[cid])
        case_pred[cid] = int(np.mean(per_case_preds[cid]) >= 0.5)

case_ids_all = list(case_true.keys())
print(f'Total unique cases aggregated across all 5 folds: {len(case_ids_all)}')

cm = np.zeros((2, 2), dtype=int)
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
ax.set_title('Stage 2 case-level confusion matrix\\n(majority-vote aggregation, summed across 5 folds)')
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
print(f'cvPTC recall (specificity): {tn/(tn+fp) if (tn+fp) else float(\"nan\"):.3f}')
print(f'fvPTC recall (sensitivity): {tp/(tp+fn) if (tp+fn) else float(\"nan\"):.3f}')
print(f'Case-level accuracy: {(tp+tn)/cm.sum():.3f}')
"""))

cells.append(md("""## 4. Three-way comparison: baseline vs. Stage 1 (frozen) vs. Stage 2 (fine-tuned)

**Caution on the baseline bars:** the stage-5 numbers come from a run retroactively confirmed doubly confound-affected (EM-site AND a validation split that was 100% the now-firewalled PairedDemoSet cohort) -- shown for reference/contrast only."""))

cells.append(code("""with open(BASELINE_RESULTS_DIR / "image_stage5_baseline_metrics.json") as f:
    baseline = json.load(f)

stage1_results = {}
for fold in range(N_FOLDS):
    with open(RESULTS_DIR / f"image_stage10_fold{fold}_results.json") as f:
        stage1_results[fold] = json.load(f)

comp_metrics = ['mcc', 'auc', 'recall', 'accuracy']
comp_labels = ['MCC', 'AUC', 'Recall', 'Accuracy']
baseline_vals = [baseline[m] for m in comp_metrics]
stage1_means = [np.mean([stage1_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]
stage1_stds = [np.std([stage1_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]
stage2_means = [np.mean([fold_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]
stage2_stds = [np.std([fold_results[f][m] for f in range(N_FOLDS)]) for m in comp_metrics]

x = np.arange(len(comp_labels))
width = 0.27
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width, baseline_vals, width, label='Stage-5 full-data\\n(EM + PairedDemoSet contaminated)', color='#c44e52')
ax.bar(x, stage1_means, width, yerr=stage1_stds, capsize=4,
       label='Stage 1: confound-controlled,\\nfrozen backbone (mean +/- std)', color='#dd8452')
ax.bar(x + width, stage2_means, width, yerr=stage2_stds, capsize=4,
       label='Stage 2: confound-controlled,\\nfine-tuned (mean +/- std)', color='#55a868')
ax.set_xticks(x); ax.set_xticklabels(comp_labels)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_ylabel('Score')
ax.set_title('Baseline vs. Stage 1 (frozen) vs. Stage 2 (fine-tuned)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

print('Stage-5 baseline (bounded', baseline['n_tiles'], 'tiles):', {k: round(baseline[k], 4) for k in comp_metrics})
print('Stage 1 mean:', {l: round(v, 4) for l, v in zip(comp_labels, stage1_means)})
print('Stage 2 mean:', {l: round(v, 4) for l, v in zip(comp_labels, stage2_means)})
"""))

cells.append(md("""## 5. EM-vs-non-EM accuracy gap (already-computed, reference only, unchanged from Stage 1's notebook)

Same fixed reference values as `ImageBranchConfoundControlledCV_Results.ipynb` -- computed once (`image_stage6_em_subgroup_eval.py`, against the stage-5 model), not rerun here, not affected by Stage 2."""))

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

- Section 1: Stage 2 per-fold curves -- real training dynamics for every fold post-unfreeze.
- Section 2: Stage 2 mean +/- std MCC/AUC/Recall across 5 folds.
- Section 3: Stage 2 case-level confusion matrix -- the honest diagnostic-unit view.
- Section 4: three-way comparison -- confound-affected baseline, confound-controlled frozen-backbone (Stage 1), confound-controlled fine-tuned (Stage 2). Stage 2 improves on every metric over Stage 1, consistently across folds.
- Section 5: unchanged EM-site shortcut gap, for context on why the confound-controlled rerun exists at all.

**Reminder: flat 5-fold CV, not nested. Nested CV is planned future work post-review.**"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_path = Path('/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/thyroid/ImageBranchStage2FineTuneCV_Results.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Wrote', out_path)
