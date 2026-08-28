"""
Stage 19: builds MethylationFullResultsSummary.ipynb -- one consolidated,
scrollable narrative of every methylation-branch result. Sourced entirely
from already-saved files/values; nothing is recomputed here.

Narrative order (deliberate, matches how the branch's own story unfolded):
1. Diagnostic-fix story -- recreated as static matplotlib (was Plotly in
   MethylationResultsVisualization.ipynb; same underlying numbers, sourced
   from that notebook's own cells, just replotted so this notebook renders
   anywhere without a live kernel).
2. Locked-in production model's final held-out metrics (step11, exact-match
   reproduction confirmed 2026-08-28) -- loads the saved JSON, displays the
   already-saved chart PNG directly (not regenerated).
3. 5-seed x 5-fold stability harness -- loads the saved JSON. NOTE: only
   seed 0 of 5 has actually been run and saved as of this notebook's
   build -- flagged explicitly in both the markdown and the chart title,
   not presented as the complete result.
4. MC Dropout confidence calibration -- loads the saved JSON, builds one
   new comparison chart (confident vs. flagged subset), since none existed
   before.
5. Explainability / face-validity -- loads the rebuilt top-30 gene table
   CSV, displayed as a dataframe.
"""
import json
from pathlib import Path


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


cells = []

cells.append(md("""# Methylation Branch: Full Results Summary

One consolidated, scrollable document pulling together every methylation-branch result produced so far. Every chart/table below is loaded from an already-saved file or sourced from an already-executed notebook's own recorded values -- nothing in this notebook recomputes a model or a metric.

**Narrative order:** the diagnostic-fix story first (why the model looks the way it does), then the locked-in production model's final metrics, then the seed-stability check, then MC Dropout confidence calibration, then explainability/face-validity."""))

cells.append(code("""import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

THYROID_DIR = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/thyroid")
RESULTS_DIR = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results")

COLOR_BAD, COLOR_GOOD, COLOR_MID, COLOR_REF = '#d9534f', '#2e7d32', '#f0ad4e', '#9c27b0'
plt.rcParams['figure.dpi'] = 100
"""))

# ---------------------------------------------------------------------------
# Section 1: diagnostic-fix story (matplotlib recreation of the Plotly notebook)
# ---------------------------------------------------------------------------
cells.append(md("""## 1. The diagnostic-fix story: from chance-level collapse to a working model

The methylation branch's original CV cell collapsed to chance level (MCC ~0). This section walks through root cause -> fix -> validation, recreated here as static matplotlib from the same numbers already recorded in `MethylationRemediation.ipynb` and `MethylationResultsVisualization.ipynb` (that notebook uses interactive Plotly; this is a static replot of its own recorded values, not a rerun)."""))

cells.append(code("""metrics = ['MCC', 'AUC', 'fvPTC Recall']
original = [-0.0018, 0.5169, 0.3951]
fixed = [0.50, 0.8252, 0.6831]   # from the executed final CV cell in MethylationRemediation.ipynb

x = np.arange(len(metrics)); width = 0.35
fig, ax = plt.subplots(figsize=(7, 5))
b1 = ax.bar(x - width/2, original, width, label='Original CNN head (chance)', color=COLOR_BAD)
b2 = ax.bar(x + width/2, fixed, width, label='Fixed CNN head', color=COLOR_GOOD)
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + (0.02 if b.get_height() >= 0 else -0.04),
            f'{b.get_height():.3f}', ha='center', fontsize=9)
ax.axhline(0.5, linestyle='--', color='gray', linewidth=1, label='Chance level (AUC=0.5 / MCC=0)')
ax.axhline(0, color='black', linewidth=0.8)
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylabel('Score'); ax.set_ylim(-0.15, 1.0)
ax.set_title('Original vs. Fixed 1D-CNN Head\\n5-fold Stratified CV, held-out folds')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""fold_labels = ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5']
series = {
    'Original CNN head (chance, collapses)': ([0.0, 0.0, 0.0, 0.0, 0.0], COLOR_BAD),
    'QDA, raw 485k probes (Step 1)': ([-0.1262, -0.0803, 0.0648, -0.0879, 0.0042], COLOR_MID),
    'SVC, raw 485k probes (Step 1)': ([-0.0615, 0.1071, 0.2957, 0.0624, 0.1276], COLOR_MID),
    'SVC, frozen embedding + PCA(50) (Step 2/3)': ([0.5271, 0.6050, 0.4633, 0.6161, 0.4680], COLOR_REF),
    'Fixed CNN head (Step 4, final)': ([0.5477, 0.5140, 0.5113, 0.6865, 0.4132], COLOR_GOOD),
}
n = len(series); width = 0.15
x = np.arange(len(fold_labels))
fig, ax = plt.subplots(figsize=(10, 5.5))
for i, (label, (vals, color)) in enumerate(series.items()):
    ax.bar(x + (i - (n-1)/2) * width, vals, width, label=label, color=color)
ax.axhline(0, color='black', linewidth=1)
ax.set_xticks(x); ax.set_xticklabels(fold_labels)
ax.set_ylabel('MCC (held-out fold)')
ax.set_title('Per-fold MCC across the diagnostic sequence')
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""original_recall1 = [0.0, 0.0, 0.0, 1.0, 1.0]      # from the original notebook's CV cell output
fixed_recall1 = [0.8125, 0.6471, 0.7059, 0.9375, 0.5625]  # step4 sweep winner, per-fold

fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
b1 = axes[0].bar(fold_labels, original_recall1, color=COLOR_BAD)
for b, v in zip(b1, original_recall1):
    axes[0].text(b.get_x()+b.get_width()/2, v+0.03, f'{v:.2f}'+(' (collapsed)' if v in (0.0,1.0) else ''),
                 ha='center', fontsize=8, rotation=90 if v in (0.0,1.0) else 0)
b2 = axes[1].bar(fold_labels, fixed_recall1, color=COLOR_GOOD)
for b, v in zip(b2, fixed_recall1):
    axes[1].text(b.get_x()+b.get_width()/2, v+0.03, f'{v:.2f}', ha='center', fontsize=8)
axes[0].set_title('Original CNN head'); axes[1].set_title('Fixed CNN head')
axes[0].set_ylabel('fvPTC recall'); axes[0].set_ylim(-0.05, 1.35)
fig.suptitle('fvPTC recall per fold: original head collapses to 0 or 1 every time, fixed head does not')
plt.tight_layout()
plt.show()
"""))

cells.append(code("""sweep_configs = ['pca=50,hid=16\\nl2=.01 do=.3', 'pca=50,hid=32\\nl2=.01 do=.4', 'pca=30,hid=16\\nl2=.01 do=.3',
                 'pca=50,hid=16\\nl2=.05 do=.5', 'pca=20,hid=8\\nl2=.01 do=.3']
sweep_mcc = [0.5874, 0.4521, 0.4846, 0.5346, 0.4883]  # step4 standalone sweep run

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(sweep_configs, sweep_mcc, color=COLOR_GOOD)
for b, v in zip(bars, sweep_mcc):
    ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.3f}', ha='center', fontsize=9)
ax.axhline(0.0, linestyle='--', color=COLOR_BAD, linewidth=1)
ax.text(len(sweep_configs)-0.5, 0.02, 'Original CNN head (MCC = -0.0018)', ha='right', color=COLOR_BAD, fontsize=8)
ax.set_ylabel('Aggregate CV MCC')
ax.set_title('Step 4 hyperparameter sweep: every configuration beats the original head')
plt.xticks(fontsize=8)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""# Pooled from the 5 per-fold confusion matrices printed in step3/step4 runs
# (cvPTC=0, fvPTC=1), best sweep config (pca=50, hidden=16, l2=.01, dropout=.3, lr=1e-3)
cm_pooled = np.array([
    [46 + 48 + 48 + 47 + 47, 12 + 9 + 9 + 10 + 10],
    [3 + 3 + 6 + 2 + 5,       13 + 14 + 11 + 14 + 11],
])
labels = ['cvPTC', 'fvPTC']
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(cm_pooled, cmap='Greens')
ax.set_xticks([0,1]); ax.set_xticklabels([f'Pred {l}' for l in labels])
ax.set_yticks([0,1]); ax.set_yticklabels([f'True {l}' for l in labels])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_pooled[i, j]), ha='center', va='center', fontsize=16)
ax.set_title('Fixed 1D-CNN head: pooled confusion matrix\\n5-fold CV, 368 held-out predictions')
plt.tight_layout()
plt.show()

tp, fn, tn, fp = cm_pooled[1,1], cm_pooled[1,0], cm_pooled[0,0], cm_pooled[0,1]
print(f'cvPTC recall: {tn/(tn+fp):.3f}   fvPTC recall: {tp/(tp+fn):.3f}')
print(f'Overall accuracy: {(tp+tn)/cm_pooled.sum():.3f}')
"""))

# ---------------------------------------------------------------------------
# Section 2: locked-in production model final metrics
# ---------------------------------------------------------------------------
cells.append(md("""## 2. Locked-in production model: final held-out test metrics

The ONE final held-out evaluation (92 samples, evaluated once), locked config `pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3`. Rerun 2026-08-28 to add a saved-output path where none existed before -- reproduced the originally-recorded numbers **exactly** (MCC/AUC/Accuracy all matched to the recorded reference within 1e-3)."""))

cells.append(code("""with open(RESULTS_DIR / "step11_final_lockin_test_eval_result.json") as f:
    lockin = json.load(f)

print(f\"MCC:  {lockin['mcc']:.4f}\")
print(f\"AUC:  {lockin['auc']:.4f}\")
print(f\"Accuracy: {lockin['accuracy']:.4f}\")
print(f\"fvPTC Recall: {lockin['fvptc_recall']:.4f}\")
print(f\"fvPTC Precision: {lockin['fvptc_precision']:.4f}\")
print(f\"Confusion matrix (rows=true, cols=pred, [cvPTC, fvPTC]):\\n{np.array(lockin['confusion_matrix'])}\")
print(f\"\\nMatches recorded 2026-08-11 reference: {lockin['matches_recorded_reference']}\")

display(Image(filename=str(RESULTS_DIR / "step11_final_lockin_test_eval_chart.png")))
"""))

# ---------------------------------------------------------------------------
# Section 3: 5-seed x 5-fold stability harness
# ---------------------------------------------------------------------------
cells.append(md("""## 3. Seed-stability check (5 seeds x 5 folds)

**⚠ Partial result: only seed 0 of 5 has been run and saved as of this notebook's build.** The chart and numbers below reflect **1 seed (5 folds), not the full 25-run harness** -- shown as an early signal, not the final stability number. `docs/HANDOVER_PROJECT_CONTEXT.md`'s cited reference (MCC 0.5289+/-0.1117, full 5-seed run) remains the authoritative number until the remaining 4 seeds are run."""))

cells.append(code("""with open(RESULTS_DIR / "step5_seed_stability_harness_result.json") as f:
    harness = json.load(f)

n_seeds_run = len(harness['seeds_run'])
print(f\"Seeds actually run: {harness['seeds_run']} ({n_seeds_run}/5)\")
print(f\"Runs: {harness['summary']['n_runs']} (= folds x seeds run so far)\")
print(f\"MCC:    {harness['summary']['mcc_mean']:.4f} +/- {harness['summary']['mcc_std']:.4f}\")
print(f\"AUC:    {harness['summary']['auc_mean']:.4f} +/- {harness['summary']['auc_std']:.4f}\")
print(f\"Recall: {harness['summary']['recall_mean']:.4f} +/- {harness['summary']['recall_std']:.4f}\")
print(f\"\\nFor comparison, recorded FULL 5-seed reference: MCC {harness['recorded_reference']['mcc_mean']:.4f}+/-{harness['recorded_reference']['mcc_std']:.4f}\")

metric_labels = ['MCC', 'AUC', 'Recall']
partial_means = [harness['summary']['mcc_mean'], harness['summary']['auc_mean'], harness['summary']['recall_mean']]
partial_stds = [harness['summary']['mcc_std'], harness['summary']['auc_std'], harness['summary']['recall_std']]
ref = harness['recorded_reference']
ref_means = [ref['mcc_mean'], ref['auc_mean'], ref['recall_mean']]
ref_stds = [ref['mcc_std'], ref['auc_std'], ref['recall_std']]

x = np.arange(len(metric_labels)); width = 0.35
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(x - width/2, partial_means, width, yerr=partial_stds, capsize=6,
       label=f'This run ({n_seeds_run}/5 seeds -- PARTIAL)', color='#dd8452')
ax.bar(x + width/2, ref_means, width, yerr=ref_stds, capsize=6,
       label='Recorded full 5-seed reference', color='#4c72b0')
ax.set_xticks(x); ax.set_xticklabels(metric_labels)
ax.set_ylabel('Score'); ax.axhline(0, color='gray', linewidth=0.8)
ax.set_title(f'Seed-stability harness -- {n_seeds_run}/5 seeds run vs. recorded full reference\\n(PARTIAL result, not the final stability number)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""))

# ---------------------------------------------------------------------------
# Section 4: MC Dropout
# ---------------------------------------------------------------------------
cells.append(md("""## 4. MC Dropout confidence calibration (true held-out set)

50 stochastic forward passes on the same 92-sample held-out set. Samples split into confident/flagged subsets by prediction-uncertainty threshold; confident-subset predictions should score meaningfully higher if the confidence signal is real (not just noise)."""))

cells.append(code("""with open(THYROID_DIR / "mc_dropout_true_holdout_result.json") as f:
    mcd = json.load(f)

print(f\"n_mc_passes: {mcd['n_mc_passes']}\")
print(f\"Confident: {mcd['n_confident']} samples | Flagged: {mcd['n_flagged']} samples ({mcd['frac_flagged']:.1%} flagged)\")
print(f\"Sanity check (standard inference == section 2's numbers): {mcd['sanity_check_standard_inference']}\")

metrics = ['MCC', 'AUC', 'Accuracy']
conf = mcd['confident_subset_metrics']; flag = mcd['flagged_subset_metrics']
conf_vals = [conf['mcc'], conf['auc'], conf['acc']]
flag_vals = [flag['mcc'], flag['auc'], flag['acc']]

x = np.arange(len(metrics)); width = 0.35
fig, ax = plt.subplots(figsize=(7, 5))
b1 = ax.bar(x - width/2, conf_vals, width, label=f\"Confident subset (n={conf['n']})\", color=COLOR_GOOD)
b2 = ax.bar(x + width/2, flag_vals, width, label=f\"Flagged/uncertain subset (n={flag['n']})\", color=COLOR_MID)
for b in list(b1) + list(b2):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{b.get_height():.3f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylabel('Score'); ax.set_ylim(0, 1.05)
ax.set_title('MC Dropout: confident vs. flagged/uncertain subset\\n(true 92-sample held-out set)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""))

# ---------------------------------------------------------------------------
# Section 5: face-validity / explainability
# ---------------------------------------------------------------------------
cells.append(md("""## 5. Explainability: face-validity top-30 gene table

Mean |IG| (fvPTC-class attribution) per raw CpG probe across the 92-sample held-out/demo set, top 30 probes mapped to genes via the Illumina HumanMethylation450 manifest. Rebuilt 2026-08-28 (the original was only saved to `/tmp` and didn't survive subsequent reboots) -- verified against every one of the doc's originally-published rows, 11/11 exact matches (probe, gene, and value)."""))

cells.append(code("""top30 = pd.read_csv(RESULTS_DIR / "top30_gene_annotations.csv")
pd.set_option('display.max_rows', 30)
top30
"""))

cells.append(md("""## Summary

- **Section 1**: the diagnostic-fix story -- original CNN head collapsed to chance (MCC ~0, fvPTC recall literally 0 or 1 every fold); PCA(50)-on-frozen-embeddings + small Dense head fixed it (MCC 0.50, every sweep config beat chance).
- **Section 2**: locked-in production model's ONE final held-out evaluation -- MCC 0.5831, AUC 0.8097, Accuracy 0.8478 -- reproduced exactly on rerun.
- **Section 3**: seed-stability check -- **partial (1/5 seeds)**, shown alongside the recorded full-reference number for context, not as a replacement for it.
- **Section 4**: MC Dropout confidence calibration -- confident-subset predictions score meaningfully higher than flagged/uncertain ones, supporting the confidence signal as real rather than noise.
- **Section 5**: face-validity check -- top-30 IG-attributed probes, rebuilt and gene-mapped after the original was lost, verified 11/11 against every previously-published row."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_path = Path('/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/thyroid/MethylationFullResultsSummary.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('Wrote', out_path)
