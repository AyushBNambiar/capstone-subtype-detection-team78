"""
Step 16b: finish building the probe ranking from step16's already-saved
aggregate mean|IG| array, without re-running the 37-minute escalation
ladder.

step16_ig_full_probe_ranking.py's first full run completed all 92 samples
cleanly (Dataset/Datasets/ig_full_92/mean_abs_ig_92samples.npy is valid,
padding sanity check passed) but then crashed building the probe-name
ranking table: it read RAW_THYROID_PATH/norm_beta_values_unprocessed.txt
with `nrows=0`, which reads the file's HEADER ROW -- the 57 sample-barcode
column names -- not the probe list. That file's actual layout is rows=
probes, columns=['ProbeID', <57 sample barcodes>] (mirrors
step8_alternate_probesets.py's load_unprocessed(), which reads the whole
file and transposes); the probe IDs are the 'ProbeID' COLUMN's 485,577
values, not the header. Fixed here (and in step16 itself, for future runs)
via `usecols=['ProbeID']`, which gets the same list without loading the
~200MB of beta values this step doesn't need.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, RAW_THYROID_PATH

OUT_DIR = Path(THYROID_PATH, 'ig_full_92')

print('Loading already-saved aggregate mean|IG| array...')
mean_abs_ig = np.load(OUT_DIR / 'mean_abs_ig_92samples.npy')
print(f'mean_abs_ig shape={mean_abs_ig.shape}, finite={np.isfinite(mean_abs_ig).all()}, max={mean_abs_ig.max()}')

print('Loading filtered probe-set training data for the real-vs-padded probe mask...')
LOCAL_CACHE = Path('/tmp/ig_experiment_cache')
data_path = LOCAL_CACHE / 'FilteredSubtypeFinalData.npy'
if not data_path.exists():
    data_path = Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy')
data = np.load(data_path)
X_train_raw = np.nan_to_num(data['X_subtype_train']).astype(np.float32)
train_nonzero_mask = X_train_raw.any(axis=0)
n_real = int(train_nonzero_mask.sum())
n_padded = mean_abs_ig.shape[0] - n_real
padded_ig_sum = float(mean_abs_ig[~train_nonzero_mask].sum())
print(f'Real probes: {n_real}, padded: {n_padded}, sum(mean|IG| at padded positions) = {padded_ig_sum} (expect 0.0)')
assert padded_ig_sum == 0.0, 'Padding sanity check failed -- do not trust the ranking below.'

print('Loading master probe list (fixed: ProbeID column, not header row)...')
norm_path = Path(RAW_THYROID_PATH, 'norm_beta_values_unprocessed.txt')
all_probes = pd.read_csv(norm_path, sep='\t', usecols=['ProbeID'])['ProbeID'].tolist()
print(f'Loaded {len(all_probes)} probe IDs (expect 485577).')
assert len(all_probes) == mean_abs_ig.shape[0], \
    f'Master probe list length {len(all_probes)} != mean_abs_ig length {mean_abs_ig.shape[0]}'

ranking_df = pd.DataFrame({
    'probe_index': np.arange(len(all_probes)),
    'probe_id': all_probes,
    'mean_abs_ig': mean_abs_ig,
    'is_real_probe': train_nonzero_mask,
})
ranking_df = ranking_df[ranking_df['is_real_probe']].sort_values('mean_abs_ig', ascending=False).reset_index(drop=True)
out_csv = OUT_DIR / 'probe_ranking_by_mean_abs_ig.csv'
ranking_df.to_csv(out_csv, index=False)
print(f'Saved full sorted probe ranking ({len(ranking_df)} real probes) to {out_csv}')

print('\n=== TOP 10 PROBES BY MEAN|IG| ===')
print(ranking_df.head(10)[['probe_id', 'mean_abs_ig']].to_string(index=False))

print('\n=== Comparison against docs/methylation_branch_shap_ig_explainability_check.md published top-10 ===')
documented_top10 = [
    ('cg18547371', 'SSBP4'), ('cg14973055', 'DNAI2'), ('cg20401567', '(no RefGene)'),
    ('cg06384607', 'TBXA2R'), ('cg08269485', 'HCCA2/LOC402778'), ('cg15720535', 'AGPAT2'),
    ('cg22956254', 'GDF3'), ('cg18547299', 'PODNL1'), ('cg04697056', 'FAT1'), ('cg18825419', 'ABI1'),
]
recomputed_top10 = ranking_df.head(10)['probe_id'].tolist()
n_match = 0
for rank, ((doc_probe, doc_gene), recomputed_probe) in enumerate(zip(documented_top10, recomputed_top10), start=1):
    match = 'MATCH' if doc_probe == recomputed_probe else 'MISMATCH'
    if doc_probe == recomputed_probe:
        n_match += 1
    print(f'  rank {rank:2d}: documented={doc_probe} ({doc_gene:20s}) recomputed={recomputed_probe:12s} {match}')
print(f'\n{n_match}/10 exact rank-for-rank matches against the documented table.')

print('\nIG_PROBE_RANKING_RECOVERY_COMPLETE.')
