"""
Stage 9b: corrected version of image_stage9_confound_cv_split.py, kept
separate (not overwritten) as a record of what was caught and fixed.

FOUND (2026-08-24, mid-run): image_stage9's 97-case "confound-controlled"
pool excluded EM-site cases but NOT PairedDemoSet patients
(Dataset/Datasets/PairedDemoSet/image_case_ids.csv, 92 cases) -- the same
cohort as the methylation branch's already-reported held-out test set, which
must stay untouched by image-branch training for any model intended for the
paper or fusion demo (same firewall principle already applied on the
methylation side). Verified directly: image_stage5's ENTIRE 27-case
train/test-split "test" set IS the PairedDemoSet cohort (27/27 overlap) --
that baseline's restore_best_weights epoch selection was directly informed
by val_loss on the same 92-patient set, making it a confirmed-contaminated
diagnostic (same status as "confound-affected", not clean) independent of
the separately-confirmed EM-site confound. The 97-case non-EM pool had
21/97 cases also in PairedDemoSet.

This script adds the second exclusion: every case in PairedDemoSet is
removed in addition to every EM-site case, before building the 5-fold split.
Corrected pool: 76 cases (53 cvPTC / 23 fvPTC) -- independently verified by
direct set intersection against PairedDemoSet/image_case_ids.csv before this
script was written, not assumed.
"""
import csv
import random
from collections import Counter
from pathlib import Path

SPLIT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_case_split.csv")
DEMO_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/PairedDemoSet/image_case_ids.csv")
OUT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_confound_cv_split_v2.csv")

SEED = 2026
N_FOLDS = 5

with open(SPLIT_CSV) as f:
    rows = list(csv.DictReader(f))
with open(DEMO_CSV) as f:
    demo_ids = set(r['case_id'] for r in csv.DictReader(f))

print(f'PairedDemoSet: {len(demo_ids)} case IDs')

non_em = [r for r in rows if r['tss_site'] != 'EM']
print(f'Non-EM pool: {len(non_em)} cases')

pool = [r for r in non_em if r['case_id'] not in demo_ids]
n_cv = sum(1 for r in pool if r['label'] == 'cvPTC')
n_fv = sum(1 for r in pool if r['label'] == 'fvPTC')
print(f'Corrected pool (non-EM AND non-PairedDemoSet): {len(pool)} cases (cvPTC={n_cv}, fvPTC={n_fv})')
assert len(pool) == 76 and n_cv == 53 and n_fv == 23, \
    f'Corrected pool does not match independently-verified spec (76/53/23) -- got {len(pool)}/{n_cv}/{n_fv}'

removed_for_demo = [r for r in non_em if r['case_id'] in demo_ids]
assert len(removed_for_demo) == 21, f'expected 21 cases removed for PairedDemoSet overlap, got {len(removed_for_demo)}'

em_ids = set(r['case_id'] for r in rows if r['tss_site'] == 'EM')
assert not (em_ids & set(r['case_id'] for r in pool)), 'EM case leaked into corrected pool'
assert not (demo_ids & set(r['case_id'] for r in pool)), 'PairedDemoSet case leaked into corrected pool'

if n_fv < 25:
    print(f'FLAG: only {n_fv} fvPTC cases across {N_FOLDS} folds (~{n_fv/N_FOLDS:.1f}/fold) -- '
          f'thin, same honesty standard as the earlier held-out-set thinness flag. Fold-level '
          f'fvPTC-specific metrics (recall especially) will be noisy; read as a rough signal, '
          f'not a precise estimate.')

rng = random.Random(SEED)
fold_of = {}
for label in ['cvPTC', 'fvPTC']:
    group = [r['case_id'] for r in pool if r['label'] == label]
    rng.shuffle(group)
    for i, cid in enumerate(group):
        fold_of[cid] = i % N_FOLDS

print()
print('Per-fold composition:')
for fold in range(N_FOLDS):
    fold_cases = [r for r in pool if fold_of[r['case_id']] == fold]
    c = Counter(r['label'] for r in fold_cases)
    print(f'  fold {fold}: {len(fold_cases)} cases (cvPTC={c["cvPTC"]}, fvPTC={c["fvPTC"]})')

with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case_id', 'label', 'tss_site', 'cv_fold'])
    for r in pool:
        writer.writerow([r['case_id'], r['label'], r['tss_site'], fold_of[r['case_id']]])

print()
print(f'Wrote {OUT_CSV}')

# Real tile count for the corrected pool -- recounted directly, not
# extrapolated/assumed to scale linearly from the 97-case pool's count.
import sys
sys.path.insert(0, str(Path(__file__).parent))
from image_stage4_data_loader import _index_tiles_by_case

tile_index = _index_tiles_by_case()
n_cv_tiles = sum(len(tile_index.get(r['case_id'], [])) for r in pool if r['label'] == 'cvPTC')
n_fv_tiles = sum(len(tile_index.get(r['case_id'], [])) for r in pool if r['label'] == 'fvPTC')
print()
print(f'Tile counts (corrected 76-case pool, train+val combined across all folds): '
      f'cvPTC={n_cv_tiles}, fvPTC={n_fv_tiles}, total={n_cv_tiles + n_fv_tiles}')
