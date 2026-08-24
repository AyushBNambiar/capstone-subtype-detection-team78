"""
Re-run Step 3's completeness check on the original pathological sample
(idx 0), using the mean-baseline instead of 0.5-everywhere, standard
uniform 51 steps, chunked (8 at a time) gradient computation -- confirming
whether switching baselines resolves the completeness failure at the
source, without needing per-sample adaptive refinement.

Usage: python ig_mean_baseline_completeness.py <n_samples>
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'

import gc
import sys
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
M_STEPS = 50  # standard uniform 51 points -- no spike-targeted refinement this time
SAMPLE_IDS = [2, 7, 8, 14]  # remaining sharp AND non-monotonic samples under the mean baseline, per the survey


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else len(SAMPLE_IDS)
sample_ids = SAMPLE_IDS[:N_SAMPLES]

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
mean_baseline_flat = X_train_raw.mean(axis=0).astype(np.float32)[..., np.newaxis]  # (485577, 1)

alphas = np.linspace(0.0, 1.0, M_STEPS + 1).astype(np.float32)


def integrated_gradients_chunked(model, input_sample, baseline, alphas, target_class_idx, chunk_size):
    delta = input_sample - baseline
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

    f_input = float(model(tf.constant(input_sample[np.newaxis, ...]))[0, target_class_idx])
    f_baseline = float(model(tf.constant(baseline[np.newaxis, ...]))[0, target_class_idx])
    return ig, f_input, f_baseline, target_preds_full


for idx in sample_ids:
    log(f'=== Sample idx={idx} (mean baseline, {M_STEPS+1} uniform steps, chunk_size={CHUNK_SIZE}) ===')
    sample = X_test_raw[idx][..., np.newaxis]
    t0 = time.time()
    ig, f_input, f_baseline, target_preds_full = integrated_gradients_chunked(
        full_pipeline, sample, mean_baseline_flat, alphas, TARGET_CLASS_IDX, CHUNK_SIZE)
    elapsed = time.time() - t0

    ig_sum = float(ig.sum())
    true_diff = f_input - f_baseline
    abs_err = abs(ig_sum - true_diff)
    rel_err = abs_err / (abs(true_diff) + 1e-12)

    diffs = np.diff(target_preds_full)
    max_jump = float(np.abs(diffs).max())
    n_sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))

    log(f'Elapsed: {elapsed:.2f}s')
    log(f'f(input)={f_input:.6f}, f(baseline)={f_baseline:.6f}, true_diff={true_diff:.6f}')
    log(f'sum(IG)={ig_sum:.6f}, abs_err={abs_err:.6f}, rel_err={rel_err*100:.3f}%')
    log(f'Completeness check (tolerance {COMPLETENESS_REL_TOL*100:.0f}%): '
        f'{"PASS" if rel_err <= COMPLETENESS_REL_TOL else "FAIL"}')
    log(f'Path check: max_jump={max_jump:.5f}, sign_changes={n_sign_changes}')
    log(f'IG sanity: finite={np.isfinite(ig).all()}, abs_sum={np.abs(ig).sum():.6f}, top|IG|={np.abs(ig).max():.6f}')
    np.save(f'/tmp/ig_mean_baseline_sample{idx}.npy', ig)

log('IG_MEAN_BASELINE_COMPLETENESS_COMPLETE.')
