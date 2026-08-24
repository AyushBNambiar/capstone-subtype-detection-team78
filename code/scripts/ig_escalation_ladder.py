"""
Verify-then-refine escalation ladder for Integrated Gradients, per-sample.

Tier 1 (standard):  51 uniform steps, mean baseline. Cheap default.
Tier 2 (doubled):    101 uniform steps, if Tier 1 fails completeness.
Tier 3 (refined):    non-uniform schedule concentrating points around the
                     single largest-jump interval found in Tier 2's forward
                     pass (same technique that fixed the original idx=0
                     pathological sample), if Tier 2 still fails.
Tier 4 (flagged):    if Tier 3 still fails, the sample is flagged
                     "IG attribution unreliable" rather than silently
                     emitting an unverified result.

All gradient computation is chunked (8 interpolation points per
tf.GradientTape call) regardless of tier, per the earlier memory incident --
a Tier 3 refined schedule can have as many points as the original spike-chasing
attempt that hit 99GB before chunking was introduced.

Usage: python ig_escalation_ladder.py <n_samples>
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
import tensorflow as tf
from pathlib import Path
import tf_keras as keras
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH
sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/scripts')
from step4_cnn_bottleneck_model import build_head

LOCKED_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
TARGET_CLASS_IDX = 1
COMPLETENESS_REL_TOL = 0.05
CHUNK_SIZE = 8

SAMPLE_IDS_16 = [0, 1, 10, 11, 2, 4, 6, 7, 3, 5, 14, 16, 8, 22, 23, 24]  # original 16-sample survey set


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


MODE = sys.argv[1] if len(sys.argv) > 1 else '16'
if MODE == 'full':
    N_TEST = np.load(Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy'))['X_subtype_test'].shape[0]
    sample_ids = list(range(N_TEST))
else:
    n = int(MODE)
    sample_ids = SAMPLE_IDS_16[:n]

log('Loading data...')
data = np.load(Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy'))
X_train_raw = np.nan_to_num(data['X_subtype_train']).astype(np.float32)
y_train = data['y_subtype_train'].astype(int)
X_test_raw = np.nan_to_num(data['X_subtype_test']).astype(np.float32)

log('Loading frozen pan-cancer backbone...')
base_model = keras.models.load_model(os.path.join(MODEL_PATH, 'pan-cancer-leaky-relu'))
embedder = keras.Model(inputs=base_model.input, outputs=base_model.layers[-2].output)

log('Loading precomputed train embeddings, fitting PCA(50)...')
train_embeddings = np.load(Path(THYROID_PATH, 'filtered_subtype_train_embeddings.npy')).astype(np.float32)
pca = PCA(n_components=LOCKED_CFG['pca_dim'], random_state=42)
X_train_pca = pca.fit_transform(train_embeddings).astype(np.float32)

log('Training locked head (same recipe as step11)...')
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

    # Tier 1: standard.
    alphas1 = np.linspace(0.0, 1.0, 51).astype(np.float32)
    r1 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas1, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r1['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='standard', rel_err=r1['rel_err'], n_points=len(alphas1), ig=r1['ig'])

    # Tier 2: doubled.
    alphas2 = np.linspace(0.0, 1.0, 101).astype(np.float32)
    r2 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas2, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r2['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='doubled', rel_err=r2['rel_err'], n_points=len(alphas2), ig=r2['ig'],
                    tier1_rel_err=r1['rel_err'])

    # Tier 3: targeted refinement around the largest jump found in Tier 2.
    alphas3, lo, hi = build_refined_alphas(alphas2, r2['target_preds_full'])
    r3 = run_ig_at_alphas(full_pipeline, sample, mean_baseline_flat, alphas3, TARGET_CLASS_IDX, CHUNK_SIZE)
    if r3['rel_err'] <= COMPLETENESS_REL_TOL:
        return dict(idx=sample_idx, tier='refined', rel_err=r3['rel_err'], n_points=len(alphas3), ig=r3['ig'],
                    tier1_rel_err=r1['rel_err'], tier2_rel_err=r2['rel_err'], refine_window=[lo, hi])

    # Tier 4: flagged unreliable.
    return dict(idx=sample_idx, tier='flagged_unreliable', rel_err=r3['rel_err'], n_points=len(alphas3), ig=r3['ig'],
                tier1_rel_err=r1['rel_err'], tier2_rel_err=r2['rel_err'], refine_window=[lo, hi])


log(f'Running escalation ladder on {len(sample_ids)} samples (tolerance={COMPLETENESS_REL_TOL*100:.0f}%)...')
results = []
for idx in sample_ids:
    t0 = time.time()
    r = escalation_ladder(idx)
    elapsed = time.time() - t0
    log(f'idx={idx:3d} tier={r["tier"]:20s} final_rel_err={r["rel_err"]*100:.3f}% '
        f'n_points={r["n_points"]:3d} elapsed={elapsed:.1f}s')
    np.save(f'/tmp/ig_ladder_sample{idx}.npy', r['ig'])
    r_log = {k: v for k, v in r.items() if k != 'ig'}
    results.append(r_log)

tier_counts = {}
for r in results:
    tier_counts[r['tier']] = tier_counts.get(r['tier'], 0) + 1

log('\n=== TIER BREAKDOWN ===')
n = len(results)
for tier in ['standard', 'doubled', 'refined', 'flagged_unreliable']:
    c = tier_counts.get(tier, 0)
    log(f'{tier:20s}: {c}/{n} ({100*c/n:.1f}%)')

out_name = f'/tmp/ig_escalation_ladder_results_{MODE}.json'
with open(out_name, 'w') as f:
    json.dump(results, f, indent=2)
log(f'Saved full results to {out_name}')
log('IG_ESCALATION_LADDER_COMPLETE.')
