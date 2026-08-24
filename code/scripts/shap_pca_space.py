"""
PCA-space SHAP for the methylation branch's locked-in production head.

Fix over the earlier raw-probe KernelExplainer smoke test: that explained the
FULL pipeline (frozen CNN embedder -> PCA(50) -> Dense head) as a black box
directly against 485,577 raw probes, and even at the smallest safe settings
the underlying regression was degenerate (singular matrix warning -- fewer
effective samples than features). This instead targets DeepExplainer directly
at just the small, differentiable classifier head (Dense(16)->Dropout->
Dense(2)) operating on the 50 PCA features -- a dimensionality where
DeepExplainer needs no sampling/regression approximation at all.

Usage: python shap_pca_space.py <n_explain> <n_background>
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
N_BACKGROUND = int(sys.argv[2]) if len(sys.argv) > 2 else 50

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
X_train_pca = pca.fit_transform(train_embeddings).astype(np.float32)
log(f'PCA components_ shape: {pca.components_.shape} (maps PCA-space -> embedding-space, NOT probe-space)')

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

# ---- Step 1/2: DeepExplainer directly on the head, PCA-space input ----
import shap

log(f'Building DeepExplainer on classifier head ONLY (PCA-space, {LOCKED_CFG["pca_dim"]}-dim input), background={N_BACKGROUND}...')
rng = np.random.RandomState(42)
bg_idx = rng.choice(len(X_train_pca), min(N_BACKGROUND, len(X_train_pca)), replace=False)
background_pca = X_train_pca[bg_idx]

explainer = shap.DeepExplainer(head, background_pca)

log(f'Explaining {N_EXPLAIN} test sample(s) in PCA space...')
t0 = time.time()
samples_to_explain_pca = X_test_pca[:N_EXPLAIN]
shap_values_pca = explainer.shap_values(samples_to_explain_pca)
elapsed = time.time() - t0
log(f'Done in {elapsed:.3f}s ({elapsed/N_EXPLAIN:.4f}s/sample).')

raw = np.array(shap_values_pca)
log(f'raw shap_values_pca type/shape: {type(shap_values_pca)}, array shape {raw.shape}')

if isinstance(shap_values_pca, list):
    shap_fvptc = np.array(shap_values_pca[1])
elif raw.ndim == 3:
    shap_fvptc = raw[..., 1]
else:
    shap_fvptc = raw

log(f'shap_fvptc (class=fvPTC) shape: {shap_fvptc.shape}')
log(f'shap_fvptc abs sum (sanity): {np.abs(shap_fvptc).sum():.6f}')
np.save('/tmp/shap_pca_values_sample.npy', shap_fvptc)
np.save('/tmp/shap_pca_input_sample.npy', samples_to_explain_pca)
log('Saved shap_fvptc and input PCA features to /tmp for inspection.')
log('STEP_1_2_COMPLETE.')
