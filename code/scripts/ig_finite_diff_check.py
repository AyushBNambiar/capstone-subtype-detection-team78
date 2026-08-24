"""
Finite-difference gradient check, isolating whether the IG completeness
failure is a model-gradient bug or an IG path-integral bug. Cheap: single
probe, single sample, single forward/backward pass per perturbation -- no
large batches, no memory risk like the 51-step IG batch had.

Usage: python ig_finite_diff_check.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'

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
PROBE_IDX = 100  # arbitrary fixed probe index, same one used for both epsilons
SAMPLE_IDX = 0   # same test sample used in the earlier failed IG run, for direct comparability


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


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

# Re-verify Step 1's claim on THIS exact sample specifically (not just the earlier 5-sample check).
log('Re-verifying matmul-PCA reimplementation on the exact sample used below...')
one_sample = X_test_raw[SAMPLE_IDX:SAMPLE_IDX+1, ..., np.newaxis]
pipeline_pred = full_pipeline(tf.constant(one_sample)).numpy()
standalone_emb = embedder.predict(one_sample, verbose=0)
standalone_pca_feats = pca.transform(standalone_emb)
standalone_pred = head.predict(standalone_pca_feats, verbose=0)
log(f'full_pipeline prediction: {pipeline_pred}')
log(f'standalone (sklearn PCA) prediction: {standalone_pred}')
log(f'max abs diff on this exact sample: {np.abs(pipeline_pred - standalone_pred).max():.8f}')

# Sanity-check the raw softmax output itself.
log(f'Full softmax output f(input) for sample {SAMPLE_IDX}: {pipeline_pred[0]} (class0=cvPTC, class1=fvPTC)')
log(f'  Sums to 1.0? {pipeline_pred[0].sum():.6f}')
log(f'  True label for this sample: {"fvPTC" if y_test[SAMPLE_IDX]==1 else "cvPTC"}')

baseline_full = np.full_like(one_sample, 0.5, dtype=np.float32)
baseline_pred = full_pipeline(tf.constant(baseline_full)).numpy()
log(f'Full softmax output f(baseline=0.5 everywhere): {baseline_pred[0]}')
log(f'  Sums to 1.0? {baseline_pred[0].sum():.6f}')

# ---- Finite-difference check ----
sample_flat = X_test_raw[SAMPLE_IDX].copy()  # (485577,)
log(f'Probe index used for perturbation: {PROBE_IDX}, original value: {sample_flat[PROBE_IDX]:.6f}')

for epsilon in [1e-3, 1e-5]:
    x_plus = sample_flat.copy()
    x_plus[PROBE_IDX] += epsilon
    x_minus = sample_flat.copy()
    x_minus[PROBE_IDX] -= epsilon

    f_plus = full_pipeline(tf.constant(x_plus[np.newaxis, ..., np.newaxis], dtype=tf.float32)).numpy()[0, TARGET_CLASS_IDX]
    f_minus = full_pipeline(tf.constant(x_minus[np.newaxis, ..., np.newaxis], dtype=tf.float32)).numpy()[0, TARGET_CLASS_IDX]
    numerical_grad = (f_plus - f_minus) / (2 * epsilon)

    x_tf = tf.constant(sample_flat[np.newaxis, ..., np.newaxis], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_tf)
        pred = full_pipeline(x_tf, training=False)
        target_pred = pred[:, TARGET_CLASS_IDX]
    analytic_grad_full = tape.gradient(target_pred, x_tf).numpy()
    analytic_grad = analytic_grad_full[0, PROBE_IDX, 0]

    pct_diff = abs(numerical_grad - analytic_grad) / (abs(numerical_grad) + 1e-12) * 100

    log(f'--- epsilon={epsilon} ---')
    log(f'  f(x + eps) = {f_plus:.10f}, f(x - eps) = {f_minus:.10f}')
    log(f'  Numerical gradient (finite diff): {numerical_grad:.8f}')
    log(f'  Analytic gradient (tape.gradient): {analytic_grad:.8f}')
    log(f'  Percent difference: {pct_diff:.3f}%')

log('FINITE_DIFF_CHECK_COMPLETE.')
