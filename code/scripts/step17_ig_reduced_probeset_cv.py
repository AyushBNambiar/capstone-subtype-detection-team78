"""
Step 17: IG-informed reduced probe-set experiment.

Builds a feature set from the top-K CpG probes by mean|IG| (Step 16's
face-validity ranking, computed on the 92-sample held-out set's INPUTS --
see step16_ig_full_probe_ranking.py and
docs/methylation_branch_shap_ig_explainability_check.md), for several K in
{100, 250, 500}, and evaluates each under the exact same seeded 5-seed x
5-fold CV harness (step5_seed_stability_harness.seeded_cv) used to lock in
the current production model, against the reproduced filtered-probe-set
baseline (step8c_compare_probesets.py's "filtered" arm).

Mirrors step8_alternate_probesets.py's zero-padding convention and
step8b_extract_alt_probeset_embeddings.py's embedding-extraction procedure
exactly, so this is a like-for-like comparison to the existing alternate
probe-set experiments (filtered/differential), just with an IG-informed
probe subset instead of a QC-filter or differential-expression subset.

Only the 368-sample TRAINING split is used for CV in this script.
X_subtype_test / y_subtype_test (the true 92-sample held-out set) are never
loaded or touched here.

IMPORTANT CAVEAT (state this alongside any result from this script): the
probe ranking used to build these reduced feature sets was derived from
mean|IG| computed on the 92-sample held-out set's inputs (Step 16). So if
any cutoff here is later promoted to a one-shot held-out evaluation, that
evaluation will NOT be a fully independent/clean test -- probe selection
already reflects patterns from that same held-out set.
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
import tf_keras as keras
from tf_keras import regularizers
from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.utils import class_weight
from sklearn.metrics import matthews_corrcoef, roc_auc_score, recall_score

sys.path.insert(0, '/media/pesu-rf/CapstoneSSD1/Capstone_Team78/code')
from config import THYROID_PATH, MODEL_PATH

# See step16's note: the external exFAT drive is slow for chunked npz/model
# reads (~1MB/s) vs. plain sequential `cp` (~100+MB/s); large inputs are
# cached locally once and read from there when available.
LOCAL_CACHE = Path('/tmp/ig_experiment_cache')

# NOTE: build_head/run_cv/seeded_cv/summarize are inlined (byte-identical to
# step4_cnn_bottleneck_model.py / step5_seed_stability_harness.py), not
# imported, deliberately -- step4's module top level unconditionally loads
# FinalData.npy (1.9GB) and subtype_train_embeddings.npy (2.86GB) from
# THYROID_PATH as an import-time side effect that is never actually used at
# runtime here (run_cv is always called below with explicit embeddings=/y=
# kwargs, so the module-level fallback globals are dead weight) and is very
# slow on this project's exFAT drive. Same CV protocol, same harness, just
# without paying for an unused multi-GB load.

SEEDS = [0, 1, 2, 3, 4]


def build_head(input_dim, hidden_dim, l2, dropout):
    inp = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(hidden_dim, activation='relu',
                            kernel_regularizer=regularizers.l2(l2))(inp)
    x = keras.layers.Dropout(dropout)(x)
    output = keras.layers.Dense(2, activation='softmax', name='subtype_output')(x)
    return keras.Model(inputs=inp, outputs=output)


def run_cv(pca_dim, hidden_dim, l2, dropout, lr, batch_size=8, epochs=150, patience=15,
           verbose=0, seed=None, embeddings=None, y=None, return_folds=False):
    """Verbatim copy of step4_cnn_bottleneck_model.run_cv."""
    emb = embeddings
    labels = y

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_mcc, fold_auc, fold_recall1 = [], [], []
    for fold, (train_idx, val_idx) in enumerate(skf.split(emb, labels)):
        X_train_emb, X_val_emb = emb[train_idx], emb[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        pca = PCA(n_components=pca_dim, random_state=42)
        X_train = pca.fit_transform(X_train_emb).astype(np.float32)
        X_val = pca.transform(X_val_emb).astype(np.float32)

        cw_vals = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        cw_dict = dict(enumerate(cw_vals))

        keras.backend.clear_session()
        if seed is not None:
            keras.utils.set_random_seed(seed * 100 + fold)
        model = build_head(pca_dim, hidden_dim, l2, dropout)
        model.compile(loss='sparse_categorical_crossentropy',
                       optimizer=keras.optimizers.Adam(learning_rate=lr),
                       metrics=['accuracy'])
        es = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=0)
        rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-7, verbose=0)
        model.fit(X_train, y_train, batch_size=batch_size, epochs=epochs,
                  validation_data=(X_val, y_val), callbacks=[es, rlr],
                  class_weight=cw_dict, verbose=verbose)

        y_proba = model.predict(X_val, verbose=0)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        mcc = matthews_corrcoef(y_val, y_pred)
        auc = roc_auc_score(y_val, y_proba)
        recall1 = recall_score(y_val, y_pred, pos_label=1, zero_division=0)
        fold_mcc.append(mcc)
        fold_auc.append(auc)
        fold_recall1.append(recall1)
        print(f'    Fold {fold+1}: MCC={mcc:.4f} AUC={auc:.4f} fvPTC_recall={recall1:.4f}', flush=True)

    if return_folds:
        return fold_mcc, fold_auc, fold_recall1
    return np.mean(fold_mcc), np.mean(fold_auc), np.mean(fold_recall1)


def seeded_cv(config_dict, seeds=SEEDS, **run_cv_kwargs):
    """Verbatim copy of step5_seed_stability_harness.seeded_cv."""
    all_mcc, all_auc, all_recall1 = [], [], []
    for seed in seeds:
        print(f'  -- seed {seed} --', flush=True)
        fold_mcc, fold_auc, fold_recall1 = run_cv(
            **config_dict, seed=seed, return_folds=True, **run_cv_kwargs)
        all_mcc.extend(fold_mcc)
        all_auc.extend(fold_auc)
        all_recall1.extend(fold_recall1)
    return np.array(all_mcc), np.array(all_auc), np.array(all_recall1)


def summarize(name, mcc, auc, recall1, n_seeds=len(SEEDS)):
    """Verbatim copy of step5_seed_stability_harness.summarize."""
    n_folds = len(mcc) // n_seeds
    n_collapsed = int(np.sum(mcc == 0.0))
    print(f'{name}: n_runs={len(mcc)} (={n_folds} folds x {n_seeds} seeds)', flush=True)
    print(f'  MCC:    {mcc.mean():.4f} +/- {mcc.std():.4f}  (min={mcc.min():.4f}, max={mcc.max():.4f})', flush=True)
    print(f'  AUC:    {auc.mean():.4f} +/- {auc.std():.4f}', flush=True)
    print(f'  Recall: {recall1.mean():.4f} +/- {recall1.std():.4f}', flush=True)
    print(f'  Runs with exact MCC=0.0 (potential collapse): {n_collapsed}/{len(mcc)}', flush=True)
    return dict(name=name, mcc_mean=mcc.mean(), mcc_std=mcc.std(),
                auc_mean=auc.mean(), auc_std=auc.std(),
                recall_mean=recall1.mean(), recall_std=recall1.std(),
                n_collapsed=n_collapsed, n_runs=len(mcc))


BEST_HEAD_CFG = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
K_VALUES = [100, 250, 500]
IG_DIR = Path(THYROID_PATH, 'ig_full_92')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


data_path = LOCAL_CACHE / 'FilteredSubtypeFinalData.npy'
if not data_path.exists():
    data_path = Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy')
model_path = LOCAL_CACHE / 'pan-cancer-leaky-relu'
if not model_path.exists():
    model_path = Path(MODEL_PATH, 'pan-cancer-leaky-relu')

log(f'Loading filtered probe-set training data (368 samples) from {data_path} ...')
filtered_data = np.load(data_path)
X_train_raw = np.nan_to_num(filtered_data['X_subtype_train']).astype(np.float32)
y_train = filtered_data['y_subtype_train'].astype(int)
log(f'X_train_raw {X_train_raw.shape}, y_train {y_train.shape}')

log('Loading IG probe ranking from Step 16...')
ranking_path = IG_DIR / 'probe_ranking_by_mean_abs_ig.csv'
ranking_df = pd.read_csv(ranking_path)
log(f'Loaded ranking with {len(ranking_df)} real probes.')

log(f'Loading frozen pan-cancer backbone from {model_path} (for embedding extraction)...')
base_model = keras.models.load_model(str(model_path))
embedder = keras.Model(inputs=base_model.input, outputs=base_model.layers[-2].output)

# Baseline embeddings: recomputed via forward pass rather than loading the
# 2.86GB precomputed file (see step16's note on the slow exFAT drive) --
# same frozen model, same call as step2_embedding_diagnostic.py/step8b, so
# this reproduces the documented baseline exactly, just without the transfer.
log('Computing baseline (full filtered-probe-set) embeddings via forward pass...')
embeddings_filtered = embedder.predict(X_train_raw[..., np.newaxis], batch_size=4, verbose=0).astype(np.float32)
log(f'embeddings_filtered {embeddings_filtered.shape}')

n_probes_total = X_train_raw.shape[1]

results = {}

# --- Baseline: reproduce the documented filtered-probe-set CV number ---
log('\n=== Baseline: filtered probe set (394,337 probes), documented production config ===')
mcc, auc, recall1 = seeded_cv(BEST_HEAD_CFG, seeds=SEEDS, embeddings=embeddings_filtered, y=y_train)
results['baseline (filtered, 394337 probes)'] = summarize(
    'baseline (filtered, 394337 probes)', mcc, auc, recall1)

# --- IG-informed reduced probe sets ---
for K in K_VALUES:
    log(f'\n=== Building reduced probe set: top {K} probes by mean|IG| ===')
    top_k_indices = ranking_df.sort_values('mean_abs_ig', ascending=False)['probe_index'].values[:K].astype(int)

    X_reduced = np.zeros_like(X_train_raw)
    X_reduced[:, top_k_indices] = X_train_raw[:, top_k_indices]
    n_nonzero_cols = np.count_nonzero(X_reduced.any(axis=0))
    log(f'Reduced matrix built: {X_reduced.shape}, nonzero probe columns = {n_nonzero_cols} (expect {K})')

    log(f'Extracting frozen-backbone embeddings for top-{K} reduced probe set...')
    X_input = X_reduced[..., np.newaxis]
    embeddings_topk = embedder.predict(X_input, batch_size=4, verbose=0)
    emb_path = Path(THYROID_PATH, f'ig_top{K}_subtype_train_embeddings.npy')
    np.save(emb_path, embeddings_topk)
    log(f'Saved embeddings {embeddings_topk.shape} to {emb_path}')

    log(f'Running seeded 5-seed x 5-fold CV harness for top-{K}...')
    mcc, auc, recall1 = seeded_cv(BEST_HEAD_CFG, seeds=SEEDS, embeddings=embeddings_topk, y=y_train)
    results[f'IG top-{K} probes'] = summarize(f'IG top-{K} probes', mcc, auc, recall1)

# --- Summary ---
baseline_mcc_mean = results['baseline (filtered, 394337 probes)']['mcc_mean']
baseline_mcc_std = results['baseline (filtered, 394337 probes)']['mcc_std']
sig_bar = baseline_mcc_mean + baseline_mcc_std

log('\n=== Step 17 summary (best MCC first) ===')
for name, s in sorted(results.items(), key=lambda kv: -kv[1]['mcc_mean']):
    beats = '  <-- CLEARLY BEATS BASELINE (>1 baseline std)' if s['mcc_mean'] > sig_bar and 'baseline' not in name else ''
    log(f"{name}: MCC={s['mcc_mean']:.4f}+/-{s['mcc_std']:.4f} "
        f"AUC={s['auc_mean']:.4f}+/-{s['auc_std']:.4f} "
        f"recall={s['recall_mean']:.4f}+/-{s['recall_std']:.4f} "
        f"collapsed={s['n_collapsed']}/{s['n_runs']}{beats}")

log(f'\nSignificance bar (baseline MCC + 1 baseline std, per step15 convention): {sig_bar:.4f}')
log('\nCAVEAT: the IG probe ranking used above was derived from mean|IG| computed on the '
    '92-sample HELD-OUT set\'s inputs (Step 16 / docs/methylation_branch_shap_ig_explainability_check.md). '
    'If any cutoff here is later promoted to a one-shot held-out evaluation, that evaluation will NOT be a '
    'fully independent test, since probe selection already reflects patterns from that same held-out set.')

log('IG_REDUCED_PROBESET_CV_COMPLETE.')
