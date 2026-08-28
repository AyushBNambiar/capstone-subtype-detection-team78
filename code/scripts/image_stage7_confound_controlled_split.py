"""
Stage 7: confound-controlled case-level split, built because the existing
image_branch_case_split.csv's 27-case test set includes 6 TCGA-EM-* cases --
contaminated for confound-controlled evaluation, since EM is a 100%-fvPTC,
0%-cvPTC technical shortcut (docs/image_branch_tss_site_confound_check.md),
confirmed via the mandatory EM-vs-non-EM subgroup eval (2026-08-24, this
session) to produce a measured +15.4pp accuracy gap on the stage-5 model.

This builds a SEPARATE split, entirely from the 97 non-EM cases (65 cvPTC /
32 fvPTC), with the same two-stage discipline already used for the
methylation branch (step5_seed_stability_harness.py + step11's one-shot
held-out eval): a held-out set carved out ONCE and not touched again until
model design is fully locked in via CV, plus 5-fold CV assignments (stratified
by class) for everything else, for all design/tuning decisions.

Stratification: proportional by (tss_site, label) jointly where a stratum
has >=2 cases (so both CV and held-out get some representation of it,
avoiding a NEW site-composition mismatch on top of removing EM); falls back
to class-only stratification for the handful of 1-case site/label strata
(DO, E3, EL -- each is a single tiny fvPTC-only site here). Fixed seed for
reproducibility.
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

SPLIT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_case_split.csv")
OUT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_confound_controlled_split.csv")

SEED = 2024
N_HELDOUT = 18          # ~15-20 target; proportional to overall 65/97 cv : 32/97 fv ratio
N_FOLDS = 5

with open(SPLIT_CSV) as f:
    rows = list(csv.DictReader(f))

non_em = [r for r in rows if r['tss_site'] != 'EM']
n_cv_total = sum(1 for r in non_em if r['label'] == 'cvPTC')
n_fv_total = sum(1 for r in non_em if r['label'] == 'fvPTC')
print(f'Non-EM pool: {len(non_em)} cases (cvPTC={n_cv_total}, fvPTC={n_fv_total})')

# Target held-out counts, proportional to the pool's class ratio.
heldout_cv_target = round(N_HELDOUT * n_cv_total / len(non_em))
heldout_fv_target = N_HELDOUT - heldout_cv_target
print(f'Held-out targets: cvPTC={heldout_cv_target}, fvPTC={heldout_fv_target} (total {N_HELDOUT})')

rng = random.Random(SEED)

# Group by (site, label) for proportional stratified sampling.
strata = defaultdict(list)
for r in non_em:
    strata[(r['tss_site'], r['label'])].append(r)
for group in strata.values():
    rng.shuffle(group)

heldout, cv_pool = [], []
picked_cv, picked_fv = 0, 0
# Sort strata by size descending so larger strata get proportional picks
# first; tiny (1-2 case) strata are handled by the class-level top-up pass.
for key in sorted(strata, key=lambda k: -len(strata[k])):
    site, label = key
    group = strata[key]
    if len(group) < 2:
        cv_pool.extend(group)  # too small to split without losing the stratum entirely
        continue
    target = heldout_cv_target if label == 'cvPTC' else heldout_fv_target
    already = picked_cv if label == 'cvPTC' else picked_fv
    remaining_target = target - already
    n_take = round(len(group) * (N_HELDOUT / len(non_em))) if remaining_target > 0 else 0
    n_take = min(n_take, len(group) - 1, max(remaining_target, 0))  # leave >=1 in CV pool per stratum
    heldout.extend(group[:n_take])
    cv_pool.extend(group[n_take:])
    if label == 'cvPTC':
        picked_cv += n_take
    else:
        picked_fv += n_take

# Top-up pass: if proportional-per-stratum rounding left us short of the
# overall class target, pull additional cases at random (seeded) from the
# CV pool of the right class.
def topup(label, target_count, current_count):
    global heldout, cv_pool
    short = target_count - current_count
    if short <= 0:
        return current_count
    candidates = [r for r in cv_pool if r['label'] == label]
    rng.shuffle(candidates)
    take = candidates[:short]
    for r in take:
        cv_pool.remove(r)
        heldout.append(r)
    return current_count + len(take)

picked_cv = topup('cvPTC', heldout_cv_target, picked_cv)
picked_fv = topup('fvPTC', heldout_fv_target, picked_fv)

print(f'Held-out actual: cvPTC={sum(1 for r in heldout if r["label"]=="cvPTC")}, '
      f'fvPTC={sum(1 for r in heldout if r["label"]=="fvPTC")}, total={len(heldout)}')
print(f'CV pool: cvPTC={sum(1 for r in cv_pool if r["label"]=="cvPTC")}, '
      f'fvPTC={sum(1 for r in cv_pool if r["label"]=="fvPTC")}, total={len(cv_pool)}')

# Assign 5 stratified folds within the CV pool (round-robin within each
# class, after an independent shuffle) so every fold gets a proportional
# class mix -- same convention as the methylation branch's StratifiedKFold.
fold_of = {}
for label in ['cvPTC', 'fvPTC']:
    group = [r['case_id'] for r in cv_pool if r['label'] == label]
    rng.shuffle(group)
    for i, cid in enumerate(group):
        fold_of[cid] = i % N_FOLDS

print()
print('Per-fold CV composition:')
for fold in range(N_FOLDS):
    fold_cases = [r for r in cv_pool if fold_of[r['case_id']] == fold]
    n_cv_f = sum(1 for r in fold_cases if r['label'] == 'cvPTC')
    n_fv_f = sum(1 for r in fold_cases if r['label'] == 'fvPTC')
    print(f'  fold {fold}: {len(fold_cases)} cases (cvPTC={n_cv_f}, fvPTC={n_fv_f})')

with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case_id', 'label', 'tss_site', 'subset', 'cv_fold'])
    for r in heldout:
        writer.writerow([r['case_id'], r['label'], r['tss_site'], 'heldout', ''])
    for r in cv_pool:
        writer.writerow([r['case_id'], r['label'], r['tss_site'], 'cv', fold_of[r['case_id']]])

print()
print(f'Wrote {OUT_CSV}')
