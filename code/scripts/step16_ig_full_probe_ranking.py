"""
Step 16: recompute the full-92-sample Integrated Gradients escalation-ladder
run and persist a permanent, reusable mean(|IG|)-per-probe ranking.

Context (docs/methylation_branch_shap_ig_explainability_check.md, "Step 4:
biological face-validity check"): mean |IG| (fvPTC/class-1 attribution) was
computed per raw probe across all 92 held-out/demo-set samples, using
per-sample attribution arrays from a full ig_escalation_ladder.py run. That
run's per-sample outputs were only ever saved to /tmp (ephemeral) and are
gone; only a top-30 probe/gene table was preserved in the writeup. This
script reruns the identical escalation-ladder procedure (same tiers, same
mean-baseline, same chunked gradient computation -- logic copied verbatim
from ig_escalation_ladder.py, not reimplemented) over all 92 samples, and
this time persists everything needed to build IG-informed reduced probe
sets: per-sample IG arrays, the aggregated (485577,) mean(|IG|) array, and
the full probe ranking mapped to actual cg######### IDs.

This step reads X_test_raw (the 92 held-out samples' INPUTS only) to compute
gradients. It never reads y_test, and does not evaluate, select, or tune
anything based on held-out performance -- it recomputes an attribution
ranking that was already computed and documented previously.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'

import gc
import sys
import json
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import tf_keras as keras
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH, RAW_THYROID_PATH

# NOTE: build_head is inlined (not imported from step4_cnn_bottleneck_model)
# deliberately -- that module's top level unconditionally loads FinalData.npy
# (1.9GB) and subtype_train_embeddings.npy (2.86GB) from THYROID_PATH as an
# import-time side effect, which this script does not otherwise need and
# which is very slow on the project's exFAT drive (see the LOCAL_CACHE note
# above). Kept byte-identical to step4_cnn_bottleneck_model.build_head().
from tf_keras import regularizers


def build_head(input_dim, hidden_dim, l2, dropout):
    inp = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(hidden_dim, activation='relu',
                            kernel_regularizer=regularizers.l2(l2))(inp)
    x = keras.layers.Dropout(dropout)(x)
    output = keras.layers.Dense(2, activation='softmax', name='subtype_output')(x)
    return keras.Model(inputs=inp, outputs=output)


LOCKED_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
TARGET_CLASS_IDX = 1
COMPLETENESS_REL_TOL = 0.05
CHUNK_SIZE = 8

OUT_DIR = Path(THYROID_PATH, 'ig_full_92')
OUT_DIR.mkdir(exist_ok=True)

# The project's external exFAT drive (THYROID_PATH/MODEL_PATH) does small,
# offset-seeking reads inside .npz/.pb files at ~1MB/s (confirmed via
# iostat: exfat_get_block-bound, r_await ~50-75ms/request) even though
# plain sequential `cp` on the same medium runs at ~100+MB/s. Rather than
# eat that penalty on every load in this script (data load + model load,
# both read multiple times across step16/step17), the large inputs are
# copied once via `cp` to local fast storage and read from there.
LOCAL_CACHE = Path('/tmp/ig_experiment_cache')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


data_path = LOCAL_CACHE / 'FilteredSubtypeFinalData.npy'
if not data_path.exists():
    data_path = Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy')
log(f'Loading data from {data_path} ...')
data = np.load(data_path)
X_train_raw = np.nan_to_num(data['X_subtype_train']).astype(np.float32)
y_train = data['y_subtype_train'].astype(int)
X_test_raw = np.nan_to_num(data['X_subtype_test']).astype(np.float32)
N_TEST = X_test_raw.shape[0]
sample_ids = list(range(N_TEST))
log(f'Loaded. {N_TEST} held-out samples to process.')

model_path = LOCAL_CACHE / 'pan-cancer-leaky-relu'
if not model_path.exists():
    model_path = Path(MODEL_PATH, 'pan-cancer-leaky-relu')
log(f'Loading frozen pan-cancer backbone from {model_path} ...')
base_model = keras.models.load_model(str(model_path))
embedder = keras.Model(inputs=base_model.input, outputs=base_model.layers[-2].output)

# The precomputed embeddings file is 2.86GB and, like the model checkpoint,
# sits on the slow exFAT drive -- copying it wholesale is itself a slow
# transfer. Since X_train_raw is already cheap to access (cached above) and
# the embedder is a fast forward pass, recompute embeddings locally instead
# of moving 2.86GB (mirrors step2_embedding_diagnostic.py / step8b's own
# extraction pattern -- same frozen model, same call).
log('Computing train embeddings via forward pass through the frozen backbone (368 samples)...')
train_embeddings = embedder.predict(X_train_raw[..., np.newaxis], batch_size=4, verbose=0).astype(np.float32)
log(f'Computed train embeddings {train_embeddings.shape}. Fitting PCA(50)...')
pca = PCA(n_components=LOCKED_CFG['pca_dim'], random_state=42)
X_train_pca = pca.fit_transform(train_embeddings).astype(np.float32)

log('Training locked head (same recipe as step11/ig_escalation_ladder)...')
inner_train_idx, inner_val_idx = train_test_split(
    np.arange(len(y_train)), test_size=0.15, random_state=2569, stratify=y_train)
cw_vals = class_weight.compute_class_weight('balanced', classes=np.unique(y_train[inner_train_idx]), y=y_train[inner_train_idx])
cw_dict = dict(enumerate(cw_vals))
keras.backend.clear_session()
keras.utils.set_random_seed(42)
head = build_head(LOCKED_CFG['pca_dim'], LOCKED_CFG['hidden_dim'], LOCKED_CFG['l2'], LOCKED_CFG['dropout'])
head.compile(loss='sparse_categorical_crossentropy',
             optimizer=keras.optimizers.Adam(learning_rate=LOCKED_CFG['lr']), metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0)
rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-7, verbose=0)
head.fit(X_train_pca[inner_train_idx], y_train[inner_train_idx], batch_size=8, epochs=150,
         validation_data=(X_train_pca[inner_val_idx], y_train[inner_val_idx]),
         callbacks=[es, rlr], class_weight=cw_dict, verbose=0)
log('Head trained.')

pca_mean_tf = tf.constant(pca.mean_.astype(np.float32))
pca_components_tf = tf.constant(pca.components_.T.astype(np.float32))


class FullPipeline(keras.Model):
    def __init__(self, embedder, pca_mean, pca_components, head):
        super().__init__()
        self.embedder = embedder
        self.pca_mean = pca_mean
        self.pca_components = pca_components
        self.head = head

    def call(self, raw_probes, training=False):
        embedding = self.embedder(raw_probes, training=False)
        pca_feats = tf.matmul(embedding - self.pca_mean, self.pca_components)
        return self.head(pca_feats, training=False)


full_pipeline = FullPipeline(embedder, pca_mean_tf, pca_components_tf, head)

log('Computing per-probe MEAN baseline across the 368-sample training cohort...')
mean_baseline_flat = X_train_raw.mean(axis=0).astype(np.float32)[..., np.newaxis]


def run_ig_at_alphas(model, sample, baseline, alphas, target_class_idx, chunk_size):
    delta = sample - baseline
    all_grads = []
    all_target_preds = []
    for start in range(0, len(alphas), chunk_size):
        chunk_alphas = alphas[start:start + chunk_size]
        interpolated = baseline[np.newaxis, ...] + chunk_alphas[:, np.newaxis, np.newaxis] * delta[np.newaxis, ...]
        interpolated_tf = tf.constant(interpolated, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(interpolated_tf)
            preds = model(interpolated_tf, training=False)
            target_preds = preds[:, target_class_idx]
        grads = tape.gradient(target_preds, interpolated_tf)
        all_grads.append(grads.numpy())
        all_target_preds.append(target_preds.numpy())
        del tape, grads, preds, target_preds, interpolated_tf
        gc.collect()

    grads_full = np.concatenate(all_grads, axis=0)
    target_preds_full = np.concatenate(all_target_preds)

    widths = np.diff(alphas)
    seg_avg_grads = (grads_full[:-1] + grads_full[1:]) / 2.0
    weighted = seg_avg_grads * widths[:, np.newaxis, np.newaxis]
    integral_grad = weighted.sum(axis=0)
    ig = (delta * integral_grad).squeeze(-1)

    f_input = float(model(tf.constant(sample[np.newaxis, ...]))[0, target_class_idx])
    f_baseline = float(model(tf.constant(baseline[np.newaxis, ...]))[0, target_class_idx])
    true_diff = f_input - f_baseline
    ig_sum = float(ig.sum())
    rel_err = abs(ig_sum - true_diff) / (abs(true_diff) + 1e-12)

    return dict(ig=ig, f_input=f_input, f_baseline=f_baseline, true_diff=true_diff,
                ig_sum=ig_sum, rel_err=rel_err, target_preds_full=target_preds_full, alphas=alphas)


def build_refined_alphas(alphas, target_preds, n_coarse=10, n_fine=150, margin=0.05):
    diffs = np.diff(target_preds)
    hotspot_idx = int(np.argmax(np.abs(diffs)))
    lo = max(0.0, float(alphas[hotspot_idx]) - margin)
    hi = min(1.0, float(alphas[hotspot_idx + 1]) + margin)
    parts = [np.linspace(lo, hi, n_fine)]
    if lo > 0.0:
        parts.append(np.linspace(0.0, lo, max(2, n_coarse // 2), endpoint=False))
    if hi < 1.0:
        parts.append(np.linspace(hi, 1.0, max(2, n_coarse // 2)))
    refined = np.unique(np.concatenate(parts)).astype(np.float32)
    return refined, lo, hi


def escalation_ladder(sample_idx):
    sample = X_test_raw[sample_idx][..., np.newaxis]

    alphas1 = np.linspace(0.0, 1.0, 51).astype(np.float32)
    r1 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas1, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r1['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='standard', rel_err=r1['rel_err'], n_points=len(alphas1), ig=r1['ig'])

    alphas2 = np.linspace(0.0, 1.0, 101).astype(np.float32)
    r2 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas2, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r2['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='doubled', rel_err=r2['rel_err'], n_points=len(alphas2), ig=r2['ig'],
                    tier1_rel_err=r1['rel_err'])

    alphas3, lo, hi = build_refined_alphas(alphas2, r2['target_preds_full'])
    r3 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas3, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r3['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='refined', rel_err=r3['rel_err'], n_points=len(alphas3), ig=r3['ig'],
                    tier1_rel_err=r1['rel_err'], tier2_rel_err=r2['rel_err'], refine_window=[lo, hi])

    return dict(idx=sample_idx, tier='flagged_unreliable', rel_err=r3['rel_err'], n_points=len(alphas3), ig=r3['ig'],
                tier1_rel_err=r1['rel_err'], tier2_rel_err=r2['rel_err'], refine_window=[lo, hi])


log(f'Running escalation ladder on {len(sample_ids)} samples (tolerance={COMPLETENESS_REL_TOL*100:.0f}%)...')
results = []
failed = []  # [(idx, stage, exception_repr), ...] -- e.g. drive drops mid-run
ig_sum_abs = np.zeros(X_test_raw.shape[1], dtype=np.float64)
for idx in sample_ids:
    # The only disk I/O in this loop is the np.save below (X_test_raw, the
    # model, etc. are all already in RAM) -- so a compute exception here is a
    # real bug, while a save exception is almost certainly the external
    # drive dropping mid-run (as happened once already in this project's
    # history). Caught separately, with the exact stage recorded, so a
    # dropped connection produces one clear ERROR line per lost sample
    # instead of killing the whole run and losing everything after it.
    try:
        t0 = time.time()
        r = escalation_ladder(idx)
        elapsed = time.time() - t0
    except Exception as e:
        log(f'ERROR idx={idx:3d} stage=compute exception={type(e).__name__}: {e}')
        failed.append((idx, 'compute', f'{type(e).__name__}: {e}'))
        continue

    log(f'idx={idx:3d} tier={r["tier"]:20s} final_rel_err={r["rel_err"]*100:.3f}% '
        f'n_points={r["n_points"]:3d} elapsed={elapsed:.1f}s')

    try:
        np.save(OUT_DIR / f'ig_sample{idx}.npy', r['ig'])
    except Exception as e:
        log(f'ERROR idx={idx:3d} stage=save exception={type(e).__name__}: {e} '
            f'-- sample computed correctly but NOT persisted to disk (excluded from aggregate ranking below)')
        failed.append((idx, 'save', f'{type(e).__name__}: {e}'))
        continue

    ig_sum_abs += np.abs(r['ig']).astype(np.float64)
    r_log = {k: v for k, v in r.items() if k != 'ig'}
    results.append(r_log)

if failed:
    log(f'\n=== {len(failed)}/{len(sample_ids)} SAMPLES FAILED (excluded from ranking below) ===')
    for idx, stage, err in failed:
        log(f'  idx={idx:3d} stage={stage:8s} {err}')
else:
    log('\nAll samples completed with no compute/save errors.')

tier_counts = {}
for r in results:
    tier_counts[r['tier']] = tier_counts.get(r['tier'], 0) + 1

log('\n=== TIER BREAKDOWN (successful samples only) ===')
n = len(results)
for tier in ['standard', 'doubled', 'refined', 'flagged_unreliable']:
    c = tier_counts.get(tier, 0)
    log(f'{tier:20s}: {c}/{n} ({100*c/n:.1f}%)')

with open(OUT_DIR / 'escalation_ladder_results_full92.json', 'w') as f:
    json.dump(results, f, indent=2)
log(f'Saved per-sample tier results to {OUT_DIR / "escalation_ladder_results_full92.json"}')

# --- Aggregate mean|IG| across successful samples, build probe ranking ---
if n < len(sample_ids):
    log(f'\nNOTE: ranking below is aggregated over {n}/{len(sample_ids)} samples '
        f'({len(failed)} failed and were excluded, see failure list above) -- not the full cohort.')
mean_abs_ig = (ig_sum_abs / n).astype(np.float32)
np.save(OUT_DIR / 'mean_abs_ig_92samples.npy', mean_abs_ig)
log(f'Saved aggregated mean|IG| array ({mean_abs_ig.shape}) to {OUT_DIR / "mean_abs_ig_92samples.npy"}')

log('Loading master probe list for name mapping...')
# norm_beta_values_unprocessed.txt has rows=probes, columns=['ProbeID', <57
# sample barcodes>] -- i.e. probes are a COLUMN's values, not the header row
# (mirrors step8_alternate_probesets.py's load_unprocessed(), which reads
# the whole file and transposes; usecols=['ProbeID'] gets the same 485,577
# probe list without loading the ~200MB of beta values this script doesn't
# need). An earlier version of this script read nrows=0 (the header row --
# the 57 sample barcodes, wrong axis) and crashed with a length mismatch.
norm_path = Path(RAW_THYROID_PATH, 'norm_beta_values_unprocessed.txt')
all_probes = pd.read_csv(norm_path, sep='\t', usecols=['ProbeID'])['ProbeID'].tolist()
if len(all_probes) != mean_abs_ig.shape[0]:
    log(f'WARNING: master probe list length {len(all_probes)} != mean_abs_ig length {mean_abs_ig.shape[0]}')

# Padding sanity check
train_nonzero_mask = X_train_raw.any(axis=0)
n_real = int(train_nonzero_mask.sum())
n_padded = mean_abs_ig.shape[0] - n_real
padded_mask = ~train_nonzero_mask
padded_ig_sum = float(mean_abs_ig[padded_mask].sum())
log(f'Real probes: {n_real}, padded: {n_padded}, sum(mean|IG| at padded positions) = {padded_ig_sum} (expect 0.0)')

ranking_df = pd.DataFrame({
    'probe_index': np.arange(len(all_probes)),
    'probe_id': all_probes,
    'mean_abs_ig': mean_abs_ig,
    'is_real_probe': train_nonzero_mask,
})
ranking_df = ranking_df[ranking_df['is_real_probe']].sort_values('mean_abs_ig', ascending=False).reset_index(drop=True)
ranking_df.to_csv(OUT_DIR / 'probe_ranking_by_mean_abs_ig.csv', index=False)
log(f'Saved full sorted probe ranking ({len(ranking_df)} real probes) to {OUT_DIR / "probe_ranking_by_mean_abs_ig.csv"}')

log('\n=== TOP 10 PROBES BY MEAN|IG| (for comparison against docs/methylation_branch_shap_ig_explainability_check.md) ===')
print(ranking_df.head(10).to_string(index=False))

log('IG_FULL_PROBE_RANKING_COMPLETE.')
