"""
Cheap diagnostic: forward-pass-only (no GradientTape, no backprop) check of
the full_pipeline's output along the straight-line interpolation path from
baseline (0.5 everywhere) to the actual input, at all 51 points used by the
IG computation. Pure inference over a 51-row batch is far cheaper than the
gradient computation that caused the earlier memory blowup -- no
intermediate activations need to be retained for a backward pass.

Usage: python ig_path_check.py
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
SAMPLE_IDX = 0
M_STEPS = 50
BASELINE_VALUE = 0.5


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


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

log(f'Building {M_STEPS+1}-point interpolation path for sample {SAMPLE_IDX} (baseline={BASELINE_VALUE})...')
sample = X_test_raw[SAMPLE_IDX][..., np.newaxis]  # (485577, 1)
baseline = np.full_like(sample, BASELINE_VALUE, dtype=np.float32)
alphas = np.linspace(0.0, 1.0, M_STEPS + 1).astype(np.float32)
delta = sample - baseline
interpolated = baseline[np.newaxis, ...] + alphas[:, np.newaxis, np.newaxis] * delta[np.newaxis, ...]

log('Running forward pass only (no GradientTape) over all interpolation points...')
t0 = time.time()
preds = full_pipeline.predict(interpolated, batch_size=51, verbose=0)  # (51, 2)
log(f'Forward pass done in {time.time()-t0:.2f}s.')

class0 = preds[:, 0]
class1 = preds[:, 1]
sums = class0 + class1

log('alpha | class0(cvPTC) | class1(fvPTC) | sum')
for i, a in enumerate(alphas):
    log(f'{a:.3f} | {class0[i]:.8f} | {class1[i]:.8f} | {sums[i]:.6f}')

log(f'class1 (fvPTC) min={class1.min():.8f} at step {class1.argmin()} (alpha={alphas[class1.argmin()]:.3f})')
log(f'class1 (fvPTC) max={class1.max():.8f} at step {class1.argmax()} (alpha={alphas[class1.argmax()]:.3f})')
log(f'class1 endpoints: alpha=0 -> {class1[0]:.8f}, alpha=1 -> {class1[-1]:.8f}')

diffs = np.diff(class1)
biggest_jump_idx = np.argmax(np.abs(diffs))
log(f'Biggest single-step jump in class1: between step {biggest_jump_idx} (alpha={alphas[biggest_jump_idx]:.3f}) '
    f'and step {biggest_jump_idx+1} (alpha={alphas[biggest_jump_idx+1]:.3f}), '
    f'delta={diffs[biggest_jump_idx]:.8f}')

n_sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
log(f'Monotonicity check: class1 is {"monotonic" if n_sign_changes == 0 else f"NON-monotonic ({n_sign_changes} direction changes)"} along the path.')

log(f'Softmax sum check across all 51 points: min={sums.min():.6f}, max={sums.max():.6f} (should be ~1.0 throughout for a clean 2-class softmax)')

log('IG_PATH_CHECK_COMPLETE.')
