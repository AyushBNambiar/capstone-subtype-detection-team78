"""
Smallest-possible SHAP smoke test for the methylation branch's locked-in
production pipeline (frozen pan-cancer-leaky-relu backbone -> PCA(50) ->
Dense(16) head, per step11_final_lockin_and_test_eval.py).

NOT the existing code/thyroid/Explainability.ipynb -- that notebook targets
a stale pre-fix model (thyroid-subtype-optimized.h5) via a nonexistent path
(/home/Capstone_Team78/...) and uses DeepExplainer on the old broken
architecture. This script targets the actual current production recipe with
KernelExplainer, as requested, and is deliberately sized to avoid a known
memory risk before scaling up at all:

Input space is 485,577 raw CpG probes. SHAP's KernelExplainer default
nsamples='auto' resolves to roughly 2*n_features + 2048 perturbation rows
-- at this dimensionality that's an unusably large synthetic matrix
regardless of background-set size. This script explicitly caps BOTH the
background set (15 samples, not the full 368) AND nsamples (100, not
'auto') for this first test.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # real GPU present but driverless; skip the slow cuInit probe/stall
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
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH
sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/scripts')
from step4_cnn_bottleneck_model import build_head

LOCKED_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
N_BACKGROUND = 15
N_EXPLAIN = 1
NSAMPLES = 100  # explicit, small -- NOT 'auto'


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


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

log('Loading precomputed train embeddings, fitting PCA(50)...')
train_embeddings = np.load(Path(THYROID_PATH, 'filtered_subtype_train_embeddings.npy')).astype(np.float32)
pca = PCA(n_components=LOCKED_CFG['pca_dim'], random_state=42)
X_train_pca = pca.fit_transform(train_embeddings)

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

# Sanity check against step11's reported test MCC before spending any SHAP time.
from sklearn.metrics import matthews_corrcoef
log('Loading/extracting test embeddings for a quick sanity check...')
test_emb_path = Path(THYROID_PATH, 'filtered_subtype_test_embeddings.npy')
if test_emb_path.exists():
    test_embeddings = np.load(test_emb_path).astype(np.float32)
else:
    test_embeddings = embedder.predict(X_test_raw[..., np.newaxis], batch_size=4, verbose=0)
X_test_pca = pca.transform(test_embeddings)
y_pred_test = (head.predict(X_test_pca, verbose=0)[:, 1] >= 0.5).astype(int)
log(f'Sanity check MCC on full 92-sample test set: {matthews_corrcoef(y_test, y_pred_test):.4f} (expect ~0.58, per step11)')


def f(x_raw):
    """Black-box function SHAP will call repeatedly: raw probes -> P(fvPTC)."""
    emb = embedder.predict(x_raw[..., np.newaxis], batch_size=min(32, len(x_raw)), verbose=0)
    proba = head.predict(pca.transform(emb), verbose=0)[:, 1]
    return proba


log(f'Building KernelExplainer with background={N_BACKGROUND} samples...')
rng = np.random.RandomState(42)
bg_idx = rng.choice(len(X_train_raw), N_BACKGROUND, replace=False)
background = X_train_raw[bg_idx]

import shap
explainer = shap.KernelExplainer(f, background)

log(f'Explaining {N_EXPLAIN} test sample(s) with nsamples={NSAMPLES} (explicit, not "auto")...')
t0 = time.time()
sample_to_explain = X_test_raw[0:N_EXPLAIN]
shap_values = explainer.shap_values(sample_to_explain, nsamples=NSAMPLES)
elapsed = time.time() - t0
log(f'Done in {elapsed:.1f}s.')

shap_values = np.array(shap_values)
log(f'shap_values shape: {shap_values.shape}')
log(f'shap_values abs sum (sanity, should be nonzero and finite): {np.abs(shap_values).sum():.6f}')
top_idx = np.argsort(-np.abs(shap_values.flatten()))[:10]
log(f'Top 10 |SHAP value| probe indices: {top_idx.tolist()}')
log(f'Top 10 |SHAP value|s: {np.abs(shap_values.flatten())[top_idx].tolist()}')
log('SMOKETEST COMPLETE.')
