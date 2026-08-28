"""
Stage 9: flat 5-fold, case-level, class-stratified split over the FULL
97-case non-EM pool (65 cvPTC / 32 fvPTC) -- every TCGA-EM-* case excluded
from every fold, train and val alike, per the confound-controlled-baseline
request (2026-08-24).

Deviation from image_stage7_confound_controlled_split.py (documented, not
silent): that script carved an 18-case held-out set out of the 97-case pool
first, leaving 79 for CV, following the methylation branch's two-stage
CV-then-single-held-out-eval discipline. This script instead uses the FULL
97-case pool for a flat 5-fold CV, per an explicit, later instruction: "This
is a deliberate scope choice given our review timeline -- nested CV
[and, implicitly, the two-stage held-out discipline] is the more rigorous
long-term approach and is explicitly planned as future work post-review, not
attempted now." image_stage7's output file and the 18-case held-out set it
defined are left untouched/unused by this script and by
image_stage10_confound_cv_train.py -- they remain available for that future,
more rigorous work.
"""
import csv
import random
from collections import Counter
from pathlib import Path

SPLIT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_case_split.csv")
OUT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_confound_cv_split.csv")

SEED = 2026
N_FOLDS = 5

with open(SPLIT_CSV) as f:
    rows = list(csv.DictReader(f))

non_em = [r for r in rows if r['tss_site'] != 'EM']
n_cv = sum(1 for r in non_em if r['label'] == 'cvPTC')
n_fv = sum(1 for r in non_em if r['label'] == 'fvPTC')
print(f'Non-EM pool: {len(non_em)} cases (cvPTC={n_cv}, fvPTC={n_fv})')
assert len(non_em) == 97 and n_cv == 65 and n_fv == 32, \
    f'Pool does not match spec (97 cases, 65 cv / 32 fv) -- got {len(non_em)}/{n_cv}/{n_fv}'

em_ids = set(r['case_id'] for r in rows if r['tss_site'] == 'EM')
assert not (em_ids & set(r['case_id'] for r in non_em)), 'EM case leaked into the non-EM pool'

rng = random.Random(SEED)
fold_of = {}
for label in ['cvPTC', 'fvPTC']:
    group = [r['case_id'] for r in non_em if r['label'] == label]
    rng.shuffle(group)
    for i, cid in enumerate(group):
        fold_of[cid] = i % N_FOLDS

print()
print('Per-fold composition:')
for fold in range(N_FOLDS):
    fold_cases = [r for r in non_em if fold_of[r['case_id']] == fold]
    c = Counter(r['label'] for r in fold_cases)
    print(f'  fold {fold}: {len(fold_cases)} cases (cvPTC={c["cvPTC"]}, fvPTC={c["fvPTC"]})')

with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case_id', 'label', 'tss_site', 'cv_fold'])
    for r in non_em:
        writer.writerow([r['case_id'], r['label'], r['tss_site'], fold_of[r['case_id']]])

print()
print(f'Wrote {OUT_CSV}')

# Tile-level counts, for a real runtime estimate before training starts.
import sys
sys.path.insert(0, str(Path(__file__).parent))
from image_stage4_data_loader import _index_tiles_by_case

tile_index = _index_tiles_by_case()
n_cv_tiles = sum(len(tile_index.get(r['case_id'], [])) for r in non_em if r['label'] == 'cvPTC')
n_fv_tiles = sum(len(tile_index.get(r['case_id'], [])) for r in non_em if r['label'] == 'fvPTC')
print()
print(f'Tile counts (full 97-case pool, train+val combined across all folds): '
      f'cvPTC={n_cv_tiles}, fvPTC={n_fv_tiles}, total={n_cv_tiles + n_fv_tiles}')
