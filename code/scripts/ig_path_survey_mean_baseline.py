"""
Same 16-sample forward-pass-only path-profiling survey as ig_path_survey.py,
but testing an alternative hypothesis: that the beta=0.5-everywhere baseline
is out-of-distribution for real methylation data, and THAT is causing the
erratic/sharp path behavior seen in 81% of samples -- not per-sample
decision-surface curvature. Baseline here is the per-probe MEAN beta value
across the 368-sample training cohort (a real, in-distribution reference
point -- the standard default baseline for IG on tabular/genomic data).

Usage: python ig_path_survey_mean_baseline.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'

import sys
import json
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
BASELINE_VALUE = 0.5
M_STEPS = 50  # 51 points, matching the original attempt
SHARP_THRESHOLD = 0.02

SAMPLE_IDS = [0, 1, 10, 11,      # cvPTC, confident
              2, 4, 6, 7,        # cvPTC, flagged/uncertain
              3, 5, 14, 16,      # fvPTC, flagged/uncertain
              8, 22, 23, 24]     # fvPTC, confident


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


log('Loading MC Dropout result for sample metadata (confident/flagged, true labels)...')
mc = json.load(open('/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code/thyroid/mc_dropout_true_holdout_result.json'))
mc_by_idx = {s['idx']: s for s in mc['per_sample']}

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

import tensorflow as tf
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

alphas = np.linspace(0.0, 1.0, M_STEPS + 1).astype(np.float32)

log('Computing per-probe MEAN baseline across the 368-sample training cohort...')
mean_baseline_flat = X_train_raw.mean(axis=0).astype(np.float32)  # (485577,)
log(f'Mean baseline stats: min={mean_baseline_flat.min():.4f}, max={mean_baseline_flat.max():.4f}, '
    f'mean={mean_baseline_flat.mean():.4f}, std={mean_baseline_flat.std():.4f} '
    f'(compare to constant 0.5 used previously)')

log(f'Surveying {len(SAMPLE_IDS)} samples, {M_STEPS+1} uniform steps each, sharp threshold={SHARP_THRESHOLD}, MEAN baseline...')
results = []
for idx in SAMPLE_IDS:
    meta = mc_by_idx[idx]
    sample = X_test_raw[idx][..., np.newaxis]
    baseline = mean_baseline_flat[..., np.newaxis].astype(np.float32)
    delta = sample - baseline
    interpolated = baseline[np.newaxis, ...] + alphas[:, np.newaxis, np.newaxis] * delta[np.newaxis, ...]

    preds = full_pipeline.predict(interpolated, batch_size=51, verbose=0)
    class1 = preds[:, 1]
    diffs = np.diff(class1)
    max_jump = float(np.abs(diffs).max())
    n_sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))
    is_sharp = max_jump > SHARP_THRESHOLD

    label_str = 'fvPTC' if meta['true_label'] == 1 else 'cvPTC'
    conf_str = 'confident' if meta['confident'] else 'flagged'
    log(f'idx={idx:3d} true={label_str:6s} {conf_str:9s} pred_proba_fvptc={meta["pred_proba_fvptc"]:.4f} '
        f'max_jump={max_jump:.5f} sign_changes={n_sign_changes} '
        f'class1_range=[{class1.min():.6f},{class1.max():.6f}] '
        f'{"SHARP" if is_sharp else "smooth"}')

    results.append(dict(idx=idx, label=label_str, confident=meta['confident'], max_jump=max_jump,
                         sign_changes=n_sign_changes, is_sharp=is_sharp,
                         class1_min=float(class1.min()), class1_max=float(class1.max())))

n_sharp = sum(1 for r in results if r['is_sharp'])
log(f'\n=== SUMMARY ===')
log(f'{n_sharp}/{len(results)} samples show a sharp spike (max_jump > {SHARP_THRESHOLD})')
log(f'{len(results)-n_sharp}/{len(results)} samples have a smooth path (standard 51-step IG would handle these fine)')

for grp_label, grp_conf in [('cvPTC', True), ('cvPTC', False), ('fvPTC', True), ('fvPTC', False)]:
    grp = [r for r in results if r['label'] == grp_label and r['confident'] == grp_conf]
    if grp:
        n_sharp_grp = sum(1 for r in grp if r['is_sharp'])
        log(f'{grp_label} / {"confident" if grp_conf else "flagged"}: {n_sharp_grp}/{len(grp)} sharp')

with open('/tmp/ig_path_survey_mean_baseline_results.json', 'w') as f:
    json.dump(results, f, indent=2)
log('Saved full results to /tmp/ig_path_survey_mean_baseline_results.json')
log('IG_PATH_SURVEY_MEAN_BASELINE_COMPLETE.')
