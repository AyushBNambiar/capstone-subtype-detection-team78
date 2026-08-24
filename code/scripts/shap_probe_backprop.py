"""
Genuine CpG-probe-space SHAP via a combined differentiable model, rather than
a linear PCA-loading backprojection (which cannot work here -- see below).

Real pipeline: raw probes (485,577) -> frozen CNN embedder (nonlinear) ->
embedding (1,942,272) -> PCA(50) -> trained head. PCA is fit on the CNN's
EMBEDDING output, not on raw probes (pca.components_.shape == (50, 1942272)),
so a simple "shap_value x pca.components_" backprojection lands in abstract
CNN-embedding space, not CpG-probe space -- the frozen CNN in between is
nonlinear, so there is no single linear step that skips over it.

Fix: represent the PCA transform itself as a fixed (non-trainable) Dense(50)
layer -- kernel = pca.components_.T, bias = -pca.mean_ @ pca.components_.T,
linear activation -- which exactly reproduces sklearn's
PCA.transform(X) = (X - mean_) @ components_.T. Stacking
raw_input -> frozen embedder -> fixed PCA-as-Dense -> trained head gives one
fully differentiable Keras model from raw probes to prediction, so
DeepExplainer can backprop through the (nonlinear) CNN via gradients and
produce genuine probe-space attributions, without KernelExplainer's
combinatorial-sampling degeneracy problem.

Usage: python shap_probe_backprop.py <n_explain> <n_background>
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
from pathlib import Path
import tf_keras as keras
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import matthews_corrcoef
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH
sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/scripts')
from step4_cnn_bottleneck_model import build_head

LOCKED_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


N_EXPLAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N_BACKGROUND = int(sys.argv[2]) if len(sys.argv) > 2 else 15

log('Loading data...')
data = np.load(Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy'))
X_train_raw = np.nan_to_num(data['X_subtype_train']).astype(np.float32)
y_train = data['y_subtype_train'].astype(int)
X_test_raw = np.nan_to_num(data['X_subtype_test']).astype(np.float32)
y_test = data['y_subtype_test'].astype(int)
log(f'Train: {X_train_raw.shape}, Test: {X_test_raw.shape}')

log('Loading frozen pan-cancer backbone...')
base_model = keras.models.load_model(os.path.join(MODEL_PATH, 'pan-cancer-leaky-relu'))
embedder = keras.Model(inputs=base_model.input, outputs=base_model.layers[-2].output)
log(f'embedder input shape: {embedder.input_shape}, output shape: {embedder.output_shape}')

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

test_emb_path = Path(THYROID_PATH, 'filtered_subtype_test_embeddings.npy')
if test_emb_path.exists():
    test_embeddings = np.load(test_emb_path).astype(np.float32)
else:
    test_embeddings = embedder.predict(X_test_raw[..., np.newaxis], batch_size=4, verbose=0)
X_test_pca = pca.transform(test_embeddings).astype(np.float32)
y_pred_test = (head.predict(X_test_pca, verbose=0)[:, 1] >= 0.5).astype(int)
log(f'Sanity check MCC on full 92-sample test set: {matthews_corrcoef(y_test, y_pred_test):.4f} (expect ~0.58)')

# ---- Build combined differentiable model: raw probes -> embedder -> fixed PCA-as-Dense -> head ----
log('Building combined model (embedder -> fixed PCA layer -> head)...')
embedder._name = 'embedder'
head._name = 'trained_head'
raw_input = keras.Input(shape=embedder.input_shape[1:], name='raw_probes')
embedding_out = embedder(raw_input)
pca_layer = keras.layers.Dense(LOCKED_CFG['pca_dim'], use_bias=True, trainable=False,
                                activation=None, name='pca_fixed')
pca_out = pca_layer(embedding_out)
head_out = head(pca_out)
combined_model = keras.Model(inputs=raw_input, outputs=head_out, name='combined_probe_to_pred')

pca_kernel = pca.components_.T.astype(np.float32)  # (1942272, 50)
pca_bias = (-pca.mean_ @ pca.components_.T).astype(np.float32)  # (50,)
pca_layer.set_weights([pca_kernel, pca_bias])
log(f'Fixed PCA layer weights set. kernel shape {pca_kernel.shape}, bias shape {pca_bias.shape}')

# Sanity check: combined model's predictions must exactly match the standalone
# embedder->pca.transform->head pipeline used everywhere else in this project.
log('Verifying combined model matches standalone pipeline exactly...')
check_input = X_test_raw[:5, ..., np.newaxis]
combined_pred = combined_model.predict(check_input, verbose=0)
standalone_emb = embedder.predict(check_input, verbose=0)
standalone_pca = pca.transform(standalone_emb)
standalone_pred = head.predict(standalone_pca, verbose=0)
max_diff = np.abs(combined_pred - standalone_pred).max()
log(f'Max abs diff between combined model and standalone pipeline (5 test samples): {max_diff:.8f} (should be ~1e-5 or smaller)')
if max_diff > 1e-3:
    log('WARNING: combined model does NOT match standalone pipeline closely -- fixed PCA layer may be wrong. Stopping.')
    sys.exit(1)
log('Combined model verified equivalent to standalone pipeline.')

# ---- DeepExplainer directly on raw probes via the combined model ----
import shap

log(f'Trying DeepExplainer on COMBINED model (raw probe input, {N_BACKGROUND} background samples)...')
rng = np.random.RandomState(42)
bg_idx = rng.choice(len(X_train_raw), min(N_BACKGROUND, len(X_train_raw)), replace=False)
background_raw = X_train_raw[bg_idx][..., np.newaxis]

samples_to_explain_raw = X_test_raw[:N_EXPLAIN][..., np.newaxis]
EXPLAINER_KIND = None
t0 = time.time()
try:
    explainer = shap.DeepExplainer(combined_model, background_raw)
    log(f'Explaining {N_EXPLAIN} test sample(s) via DeepExplainer...')
    shap_values_raw = explainer.shap_values(samples_to_explain_raw)
    EXPLAINER_KIND = 'DeepExplainer'
except Exception as e:
    log(f'DeepExplainer failed ({e.__class__.__name__}: {e}). Falling back to GradientExplainer (native tf.GradientTape, no per-op registry -- should handle LeakyReLU)...')
    explainer = shap.GradientExplainer(combined_model, background_raw)
    shap_values_raw = explainer.shap_values(samples_to_explain_raw)
    EXPLAINER_KIND = 'GradientExplainer'
elapsed = time.time() - t0
log(f'Done in {elapsed:.3f}s ({elapsed/N_EXPLAIN:.4f}s/sample) using {EXPLAINER_KIND}.')

raw_arr = np.array(shap_values_raw)
log(f'raw shap_values_raw type/shape: {type(shap_values_raw)}, array shape {raw_arr.shape}')

if isinstance(shap_values_raw, list):
    shap_probe_fvptc = np.array(shap_values_raw[1])
elif raw_arr.ndim == 4:
    shap_probe_fvptc = raw_arr[..., 1]
else:
    shap_probe_fvptc = raw_arr

shap_probe_fvptc = shap_probe_fvptc.reshape(N_EXPLAIN, -1)  # drop trailing channel dim of size 1
log(f'shap_probe_fvptc (class=fvPTC) shape: {shap_probe_fvptc.shape}')
log(f'shap_probe_fvptc abs sum (sanity): {np.abs(shap_probe_fvptc).sum():.6f}')

np.save('/tmp/shap_probe_values_sample.npy', shap_probe_fvptc)
np.save('/tmp/shap_probe_input_sample.npy', X_test_raw[:N_EXPLAIN])
log('Saved shap_probe_fvptc and raw input samples to /tmp for inspection.')
log('PROBE_BACKPROP_COMPLETE.')
