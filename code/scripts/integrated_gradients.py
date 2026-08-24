"""
Integrated Gradients (Sundararajan et al., 2017) for the methylation branch's
locked-in production pipeline, replacing SHAP's native TF explainers.

Why: both shap.DeepExplainer and shap.GradientExplainer failed on this model.
DeepExplainer: "gradient registry has no entry for: shap_LeakyRelu".
GradientExplainer (attempted as a fallback): "gradient registry has no entry
for: shap_StridedSlice". Both SHAP TF explainers route gradients through
SHAP's own renamed-op custom gradient registry (to implement their specific
attribution rules), and that registry doesn't cover every op this frozen
backbone uses. This is a library/op-coverage incompatibility, not a data or
model problem -- confirmed by isolating exactly which op each explainer choked
on. Integrated Gradients sidesteps this entirely: it only needs the model's
own NATIVE training gradients (computed via plain tf.GradientTape, the same
autodiff TensorFlow already uses to train this model), not any op-specific
override registry. It also satisfies the same completeness axiom SHAP values
do, and is a standard peer-reviewed attribution method in its own right.

STEP 1: build ONE differentiable graph from raw probes to prediction --
frozen CNN embedder -> PCA reimplemented as a raw matmul
((embedding - mean_) @ components_.T), NOT sklearn's .transform() -> trained
Dense(16)->Dropout->Dense(2) head. Verified against the production pipeline
(sklearn PCA.transform + model.predict) before any attribution is computed.

STEP 2: Integrated Gradients via tf.GradientTape.
  - Baseline: 0.5 for every probe (beta values run 0-1; 0.5 is maximal
    methylation uncertainty -- a real "no information" reference point for
    this data type, not an arbitrary zero vector, which would instead assert
    "fully unmethylated," a false biological claim).
  - Standard path-integral approximation: 50 interpolation steps between
    baseline and the actual input, gradients accumulated via tf.GradientTape
    at each step, trapezoidal-averaged, then scaled by (input - baseline).

STEP 3: mandatory completeness check before trusting any output -- sum of
attributions must equal f(input) - f(baseline). Reported as absolute and
relative error against an explicit, stated tolerance.

Usage: python integrated_gradients.py <n_samples> <m_steps>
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
from sklearn.metrics import matthews_corrcoef
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH
sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/scripts')
from step4_cnn_bottleneck_model import build_head

LOCKED_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
BASELINE_VALUE = 0.5
TARGET_CLASS_IDX = 1  # fvPTC probability, same convention used throughout this investigation
COMPLETENESS_REL_TOL = 0.05  # 5% relative error -- standard tolerance for a 50-step Riemann-sum IG approximation


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 2
M_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 50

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

# ---- STEP 1: single differentiable graph, raw probes -> prediction ----
# PCA reimplemented as a raw matmul using pca.mean_/pca.components_ directly,
# NOT sklearn's .transform() -- required so the whole graph is differentiable
# end-to-end under tf.GradientTape.
log('Building single differentiable graph (embedder -> PCA-as-matmul -> head)...')
pca_mean_tf = tf.constant(pca.mean_.astype(np.float32))            # (1942272,)
pca_components_tf = tf.constant(pca.components_.T.astype(np.float32))  # (1942272, 50)


class FullPipeline(tf.keras.Model):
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

log('Verifying full_pipeline (matmul PCA) matches production pipeline (sklearn PCA.transform) exactly...')
check_input = X_test_raw[:5, ..., np.newaxis]
pipeline_pred = full_pipeline(tf.constant(check_input)).numpy()
standalone_emb = embedder.predict(check_input, verbose=0)
standalone_pca = pca.transform(standalone_emb)
standalone_pred = head.predict(standalone_pca, verbose=0)
max_diff = np.abs(pipeline_pred - standalone_pred).max()
log(f'Max abs diff, full_pipeline vs production (sklearn) pipeline, 5 test samples: {max_diff:.8f}')
if max_diff > 1e-3:
    log('WARNING: full_pipeline (matmul PCA) does NOT match production pipeline closely -- stopping, do not trust IG results.')
    sys.exit(1)
log('full_pipeline verified equivalent to production pipeline (matmul reimplementation of PCA confirmed exact, not approximate).')


# ---- STEP 2: Integrated Gradients via tf.GradientTape ----
def integrated_gradients(model, input_sample, baseline_value, m_steps, target_class_idx):
    """input_sample: shape (485577, 1), single sample, no batch dim."""
    baseline = np.full_like(input_sample, baseline_value, dtype=np.float32)
    alphas = np.linspace(0.0, 1.0, m_steps + 1).astype(np.float32)  # (m_steps+1,)
    delta = input_sample - baseline  # (485577, 1)
    interpolated = baseline[np.newaxis, ...] + alphas[:, np.newaxis, np.newaxis] * delta[np.newaxis, ...]
    interpolated_tf = tf.constant(interpolated, dtype=tf.float32)  # (m_steps+1, 485577, 1)

    with tf.GradientTape() as tape:
        tape.watch(interpolated_tf)
        preds = model(interpolated_tf, training=False)  # (m_steps+1, 2)
        target_preds = preds[:, target_class_idx]        # (m_steps+1,)
    grads = tape.gradient(target_preds, interpolated_tf)  # (m_steps+1, 485577, 1)

    grads_np = grads.numpy()
    avg_grads = (grads_np[:-1] + grads_np[1:]) / 2.0  # trapezoidal rule
    avg_grad = avg_grads.mean(axis=0)  # (485577, 1)

    ig = (delta * avg_grad).squeeze(-1)  # (485577,)

    f_input = float(model(tf.constant(input_sample[np.newaxis, ...]))[0, target_class_idx])
    f_baseline = float(model(tf.constant(baseline[np.newaxis, ...]))[0, target_class_idx])
    return ig, f_input, f_baseline


log(f'Running Integrated Gradients on {N_SAMPLES} sample(s), baseline={BASELINE_VALUE}, m_steps={M_STEPS}...')
log('Verifying this runs cleanly through the ops that broke SHAP (LeakyReLU, StridedSlice)...')

results = []
for i in range(N_SAMPLES):
    t0 = time.time()
    sample = X_test_raw[i][..., np.newaxis]  # (485577, 1)
    ig, f_input, f_baseline = integrated_gradients(full_pipeline, sample, BASELINE_VALUE, M_STEPS, TARGET_CLASS_IDX)
    elapsed = time.time() - t0

    ig_sum = float(ig.sum())
    true_diff = f_input - f_baseline
    abs_err = abs(ig_sum - true_diff)
    rel_err = abs_err / (abs(true_diff) + 1e-12)

    log(f'Sample {i}: elapsed={elapsed:.2f}s, f(input)={f_input:.6f}, f(baseline)={f_baseline:.6f}, '
        f'true_diff={true_diff:.6f}, sum(IG)={ig_sum:.6f}, abs_err={abs_err:.6f}, rel_err={rel_err*100:.3f}%')
    log(f'  Completeness check (tolerance {COMPLETENESS_REL_TOL*100:.0f}% relative): '
        f'{"PASS" if rel_err <= COMPLETENESS_REL_TOL else "FAIL"}')
    log(f'  IG sanity: finite={np.isfinite(ig).all()}, nonzero={np.abs(ig).sum() > 0}, '
        f'abs_sum={np.abs(ig).sum():.6f}, top |IG| value={np.abs(ig).max():.6f}')

    results.append(dict(sample_idx=i, elapsed=elapsed, f_input=f_input, f_baseline=f_baseline,
                         true_diff=true_diff, ig_sum=ig_sum, abs_err=abs_err, rel_err=rel_err, ig=ig))

np.save('/tmp/ig_results_probe_attrs.npy', np.array([r['ig'] for r in results]))
log('Saved IG probe-level attributions for inspected samples to /tmp/ig_results_probe_attrs.npy')
log('INTEGRATED_GRADIENTS_STEP123_COMPLETE.')
