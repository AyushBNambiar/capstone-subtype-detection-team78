# Image branch — pre-registered evaluation plan

**Written:** 2026-08-27, before any 2D CNN has been trained.
**Why now:** every number below is computed from tiling manifests and the
case split that already exist. Writing the baseline and the required
controls down before a training result exists is what makes them a
pre-registration rather than a post-hoc excuse. Do not edit the numbers in
this section after training starts — append results in a new section
instead.

## The number every result must beat

A classifier that uses **no pixels at all** — just the TCGA tissue-source-site
(TSS) code in the barcode — scores:

| | Accuracy |
|---|---|
| Site-only, test split (n=27) | **0.815** |
| Site-only, whole cohort (n=134) | **0.858** |
| Always-guess-fvPTC baseline | 0.515 |

**Any case-level result at or below ~0.82 is uninterpretable.** It is
exactly the score available from reading the barcode, and does not
demonstrate the model learned morphology.

### Why the shortcut exists — three independent proxies, not one

1. **Class-site collapse.** Site `EM` is 37 cases, 0 cvPTC, and holds 54% of
   all fvPTC in the cohort. Site `BJ` is 87% cvPTC. Of 8 sites, **5 are
   single-class**, covering 51/134 cases (38%). Only `DJ` (13 cv / 21 fv) is
   genuinely mixed.
2. **Line artifacts.** `EM` tiles show thin dark lines at a per-case mean
   rate of **0.0081**, versus **0.0678** everywhere else — an **8.3×** gap,
   read directly off the tiling manifests (`Dataset/TCGA_Tiles/_manifests/`).
3. **Tile yield.** `EM` averages ~1,200 kept tiles/case; `BJ` averages
   ~3,440. Under any MIL-style pooling, bag size alone is a usable cue.

Source: `Dataset/Datasets/image_branch_case_split.csv` and
`Dataset/TCGA_Tiles/_manifests/*.json`, both already committed.

## Required before any positive result is reported

These are gates, not suggestions. A CNN result presented without them is
incomplete, regardless of the accuracy it reports.

### 1. Re-evaluate on the DJ-only split, not just the existing train/test split

The existing split (`image_branch_case_split.csv`) leaves only **7 DJ cases**
in test (2 cv / 5 fv) — too few to conclude anything, because every other
test-split site is single-class and can be solved by barcode alone.

**Required:** in addition to the existing split's headline number, report
accuracy on a design where **all 34 DJ cases are held out** (13 cv / 21 fv)
and training uses only the other 100 cases. This is the one split where site
cannot carry the label, because both classes come from the same site. Small
(n=34), but it is the only honest discrimination test available in this
cohort.

### 2. Three negative controls, run and reported regardless of outcome

Cheap relative to the full training run, and they are what makes the
branch's eventual result defensible.

- **(a) Site-detector control.** Train the same architecture to predict TSS
  site from tiles, using the same split. Expected to succeed easily — the
  point is to quantify exactly how learnable the shortcut is, as a reference
  number to compare the real task against.
- **(b) Morphology-destroyed control.** Train on heavily blurred /
  downsampled tiles that destroy tissue morphology but preserve stain and
  scanner-level colour statistics. **If subtype accuracy survives this
  transform, the model is reading stain and scanner artifacts, not tissue,
  and the result must be reported as such — not quietly dropped.**
- **(c) Within-site label shuffle.** Shuffle cvPTC/fvPTC labels within each
  site (so site-composition is unchanged) and retrain. Performance should
  collapse to chance. If it does not, something other than the labels is
  driving the score.

All three get reported in the same place as the headline result, whatever
they show.

### 3. Case-level reporting only

Tile counts range from 80 to 6,206 per case
(`Dataset/TCGA_Tiles/_manifests/`). A tile-pooled metric is dominated by the
handful of large slides and will read better than the model actually is.
Report case-level accuracy (majority vote or mean pooling across a case's
tiles), never tile-pooled, as the primary number.

### 4. Grad-CAM gate, on real cases, before the branch is called done

Per the README's existing commitment: Grad-CAM run systematically (not on
2-3 cherry-picked tiles), and specifically checked for attention landing on
slide edges, background, or the line artifacts documented above — not just
"does it look plausible on a few examples."

## Effective sample size

107 training cases, not 223,633 training tiles. Tiles from one patient are
not independent draws — they share the same tissue, stain batch, and
scanner. This caps what a positive result can claim, in the same way the
methylation branch's fvPTC recall carries a wide confidence interval on only
23 positive samples (see the app's Cohort tab).

## What to do with a result that lands below 0.82

Report it as such. A result in the 0.82-0.86 range without controls (a),
(b), (c) passing is not distinguishable from the site-only baseline and must
not be presented as evidence the model learned morphology, however the
headline number reads.
