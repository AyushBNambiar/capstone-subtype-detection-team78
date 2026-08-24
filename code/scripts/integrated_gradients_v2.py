"""
Integrated Gradients v2: fixes both issues found in the first attempt.

1. Non-uniform interpolation schedule. The path-check diagnostic
   (ig_path_check.py) showed the class1 (fvPTC) probability along the
   straight-line path from baseline (0.5 everywhere) to this specific test
   sample is sharply NON-monotonic, with a spike-and-crash concentrated in
   roughly the last 10% of the path (alpha 0.9-1.0: rises to a peak of 0.088
   at alpha=0.94, then crashes to 0.00096 by alpha=1.0 -- a -0.0536 single
   jump between just two of the original 50 uniform steps). A uniformly
   higher step count is not guaranteed to resolve a narrow spike -- this
   concentrates far more points specifically in [0.9, 1.0] (coarse elsewhere,
   since that part of the path is smooth) and explicitly reports point
   density and max consecutive-step delta WITHIN that region afterward, to
   confirm the fix targets the actual cause rather than assuming more points
   helped.

2. Chunked gradient computation (8 interpolation points per tf.GradientTape
   call, not all ~200 at once). The first IG attempt batched all 51 points
   through the 58-layer CNN in one eager GradientTape call and memory hit
   99GB/125GB before being killed -- eager mode retains all intermediate
   activations for the whole batch for the entire tape lifetime, unlike a
   compiled graph. Processing in small chunks, converting each chunk's
   gradient to plain numpy immediately, and closing each chunk's tape keeps
   peak memory bounded regardless of total step count.

3. Non-uniform trapezoidal integration (segment widths, not a uniform mean)
   -- required now that alpha spacing is not uniform.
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
BASELINE_VALUE = 0.5
TARGET_CLASS_IDX = 1
COMPLETENESS_REL_TOL = 0.05
CHUNK_SIZE = 8
N_COARSE = 21    # points over [0, 0.9]
N_FINE = 181     # points over [0.9, 1.0] -- the spike region


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 1

log('Loading data...')
data = np.load(Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy'))
X_train_raw = np.nan_to_num(data['X_subtype_train']).astype(np.float32)
y_train = data['y_subtype_train'].astype(int)
X_test_raw = np.nan_to_num(data['X_subtype_test']).astype(np.float32)
y_test = data['y_subtype_test'].astype(int)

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

# Build the non-uniform alpha schedule.
alphas_coarse = np.linspace(0.0, 0.9, N_COARSE)
alphas_fine = np.linspace(0.9, 1.0, N_FINE)
alphas = np.concatenate([alphas_coarse[:-1], alphas_fine]).astype(np.float32)
n_in_spike = np.sum((alphas >= 0.9) & (alphas <= 1.0))
log(f'Alpha schedule: {len(alphas)} total points ({N_COARSE-1} coarse over [0,0.9] + {N_FINE} fine over [0.9,1.0]). '
    f'Points in [0.9, 1.0]: {n_in_spike} (previous uniform-50-step run had ~6 there).')


def integrated_gradients_chunked(model, input_sample, baseline_value, alphas, target_class_idx, chunk_size):
    baseline = np.full_like(input_sample, baseline_value, dtype=np.float32)
    delta = input_sample - baseline  # (485577, 1)

    all_grads = []  # list of (chunk_size_i, 485577, 1) numpy arrays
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

    grads_full = np.concatenate(all_grads, axis=0)          # (n_alphas, 485577, 1)
    target_preds_full = np.concatenate(all_target_preds)     # (n_alphas,)

    # Non-uniform trapezoidal rule: integral ~= sum_k (g_k + g_{k+1})/2 * (alpha_{k+1} - alpha_k)
    widths = np.diff(alphas)  # (n_alphas - 1,)
    seg_avg_grads = (grads_full[:-1] + grads_full[1:]) / 2.0  # (n_alphas-1, 485577, 1)
    weighted = seg_avg_grads * widths[:, np.newaxis, np.newaxis]
    integral_grad = weighted.sum(axis=0)  # (485577, 1)

    ig = (delta * integral_grad).squeeze(-1)  # (485577,)

    f_input = float(model(tf.constant(input_sample[np.newaxis, ...]))[0, target_class_idx])
    f_baseline = float(model(tf.constant(baseline[np.newaxis, ...]))[0, target_class_idx])

    return ig, f_input, f_baseline, target_preds_full


for i in range(N_SAMPLES):
    log(f'=== Sample {i} ===')
    sample = X_test_raw[i][..., np.newaxis]
    t0 = time.time()
    ig, f_input, f_baseline, target_preds_full = integrated_gradients_chunked(
        full_pipeline, sample, BASELINE_VALUE, alphas, TARGET_CLASS_IDX, CHUNK_SIZE)
    elapsed = time.time() - t0

    ig_sum = float(ig.sum())
    true_diff = f_input - f_baseline
    abs_err = abs(ig_sum - true_diff)
    rel_err = abs_err / (abs(true_diff) + 1e-12)

    log(f'Elapsed: {elapsed:.2f}s ({len(alphas)} points, chunk_size={CHUNK_SIZE})')
    log(f'f(input)={f_input:.6f}, f(baseline)={f_baseline:.6f}, true_diff={true_diff:.6f}')
    log(f'sum(IG)={ig_sum:.6f}, abs_err={abs_err:.6f}, rel_err={rel_err*100:.3f}%')
    log(f'Completeness check (tolerance {COMPLETENESS_REL_TOL*100:.0f}%): '
        f'{"PASS" if rel_err <= COMPLETENESS_REL_TOL else "FAIL"}')

    # Explicitly verify the spike region is actually resolved now, not just assumed.
    spike_mask = (alphas >= 0.9) & (alphas <= 1.0)
    spike_preds = target_preds_full[spike_mask]
    spike_alphas = alphas[spike_mask]
    spike_diffs = np.diff(spike_preds)
    max_step_delta = np.abs(spike_diffs).max()
    log(f'Spike region [0.9,1.0] coverage: {spike_mask.sum()} points, '
        f'max consecutive-step |delta| = {max_step_delta:.8f} '
        f'(previous 50-step run had a single jump of 0.05356 here)')
    log(f'Spike region function range: min={spike_preds.min():.8f}, max={spike_preds.max():.8f}')

    log(f'IG sanity: finite={np.isfinite(ig).all()}, abs_sum={np.abs(ig).sum():.6f}, top|IG|={np.abs(ig).max():.6f}')
    np.save(f'/tmp/ig_v2_sample{i}.npy', ig)

log('INTEGRATED_GRADIENTS_V2_COMPLETE.')
