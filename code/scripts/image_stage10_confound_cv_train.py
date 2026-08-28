"""
Stage 10: confound-controlled baseline (EM fully excluded), flat 5-fold CV,
pre-committed hyperparameters -- for this week's review, as an honest,
documented next step after today's findings (Macenko bug fix, data-loader
bug fix, and the EM-site confound confirmed at +15.4pp accuracy gap on the
stage-5 full-data model).

Confound handling: full exclusion, TWO exclusions applied jointly. Every
TCGA-EM-* case AND every PairedDemoSet patient (Dataset/Datasets/PairedDemoSet/
image_case_ids.csv) is excluded from BOTH train and val, in every fold.
PairedDemoSet exclusion added 2026-08-24 mid-build, after discovering
image_stage5's entire 27-case test split IS the PairedDemoSet cohort
(27/27 overlap) -- that baseline's restore_best_weights epoch selection was
directly informed by val_loss on the same 92-patient set the methylation
branch already reports as its held-out cohort, making stage 5
doubly-affected (EM confound AND PairedDemoSet-contaminated validation), not
just EM-affected. Pool: 134 total - |EM(37) union PairedDemoSet-in-pipeline(27),
overlap=6| = 134 - 58 = 76 cases (53 cvPTC / 23 fvPTC), built by
image_stage9b_confound_cv_split_v2.py (image_stage9_confound_cv_split.py's
97-case EM-only pool is superseded, left in place only as a record).
The 27 excluded PairedDemoSet cases are permanently frozen at
docs/paired_demo_holdout_final.csv, reserved exclusively for a single
once-only evaluation after both branches (and any fusion model) are fully
locked -- same one-shot-held-out discipline as the methylation branch's
step11_final_lockin_and_test_eval.py. See docs/HANDOVER_PROJECT_CONTEXT.md
for this as permanent project policy, not just a note about this run.

Validation strategy: FLAT 5-fold CV, NOT nested. This is a deliberate scope
choice for this review timeline -- nested CV is the more rigorous long-term
approach and is explicitly planned as future work post-review, not attempted
here. Every notebook/doc generated from this run states this plainly so it
is not mistaken for the final methodology.

Hyperparameters were pre-committed BEFORE seeing any fold's results (fixed
here, not tuned after the fact): dropout 0.5 (up from stage 5's 0.3), L2=1e-3
on the head's Dense layers (stage 5 had none), fresh per-fold tile-level
balanced class weights. Everything else (lr, batch size, epoch cap,
EarlyStopping) is identical to image_stage5_train_stage1.py, to keep the
comparison to that baseline a single-variable change (confound removal +
these specific regularization/weighting changes), not a confound of its own.
"""
import csv
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import matthews_corrcoef, roc_auc_score, recall_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import (
    _index_tiles_by_case, list_tile_paths_cv, build_dataset_from_lists,
)
from pathlib import Path

# Data/logs/checkpoints read from and write to internal NVMe, NOT the USB
# drive (/media/pesu-rf/CapstoneSSD1) -- that drive has now dropped/crashed
# the system four separate times, most recently a full hard lockup mid-run
# (2026-08-27). A one-time rsync mirrored just this run's 76-case
# confound-controlled pool (238,976 tiles / 121GB) to INTERNAL_DATA_ROOT;
# see capstone_local_data for the copy. The USB drive is still the source of
# truth for the repo/full dataset -- this script just no longer reads its
# training data or writes its logs/checkpoints there.
INTERNAL_DATA_ROOT = Path("/home/pesu-rf/capstone_local_data")
TILES_ROOT = INTERNAL_DATA_ROOT / "TCGA_Tiles"
CV_SPLIT_CSV = INTERNAL_DATA_ROOT / "image_branch_confound_cv_split_v2.csv"

RESULTS_DIR = str(INTERNAL_DATA_ROOT / "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)
LOG_CSV = os.path.join(RESULTS_DIR, "image_stage10_cv_training_log.csv")

BATCH_SIZE = 32
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 50
EPOCHS = 5
SEED = 42
N_FOLDS = 5
N_EVAL_TILES = 1600  # matches image_stage5b's bounded eval sample size, for a direct comparison
HEAD_DROPOUT = 0.5
HEAD_L2 = 1e-3


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


gpus = tf.config.list_physical_devices('GPU')
log(f'GPU devices: {gpus}')
if not gpus:
    log('FATAL: no GPU detected by TensorFlow. Refusing to proceed on CPU.')
    sys.exit(1)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
log(f'Memory growth enabled on {len(gpus)} GPU(s).')

if not CV_SPLIT_CSV.exists():
    log(f'FATAL: {CV_SPLIT_CSV} not found -- run image_stage9b_confound_cv_split_v2.py first.')
    sys.exit(1)

DEMO_CSV = INTERNAL_DATA_ROOT / "PairedDemoSet" / "image_case_ids.csv"
with open(DEMO_CSV) as f:
    demo_ids = set(r['case_id'] for r in csv.DictReader(f))

with open(CV_SPLIT_CSV) as f:
    cv_rows = list(csv.DictReader(f))
n_cv_cases = sum(1 for r in cv_rows if r['label'] == 'cvPTC')
n_fv_cases = sum(1 for r in cv_rows if r['label'] == 'fvPTC')
log(f'CV pool: {len(cv_rows)} cases (cvPTC={n_cv_cases}, fvPTC={n_fv_cases}) -- '
    f'EM cases present: {sum(1 for r in cv_rows if r["tss_site"]=="EM")}, '
    f'PairedDemoSet cases present: {sum(1 for r in cv_rows if r["case_id"] in demo_ids)}')
assert len(cv_rows) == 76 and n_cv_cases == 53 and n_fv_cases == 23, 'CV pool does not match spec (76/53/23)'
assert sum(1 for r in cv_rows if r['tss_site'] == 'EM') == 0, 'EM case found in CV pool -- confound not fully excluded'
assert sum(1 for r in cv_rows if r['case_id'] in demo_ids) == 0, 'PairedDemoSet case found in CV pool -- held-out firewall breached'

log(f'Indexing tiles from internal copy (single scan, reused across all 5 folds): {TILES_ROOT}')
tile_index = _index_tiles_by_case(tiles_root=TILES_ROOT)

# Excluded here (index-level only, NOT re-tiled from the DICOM source --
# out of scope for this review timeline): 7 genuinely corrupt tile PNGs
# found by image_stage10b_verify_pool_tiles.py (2026-08-24) after this
# script's first launch attempt crashed on a real DecodePng error. Each is
# in a DISTINCT case, each losing exactly 1 tile (0.017-0.027% of that
# case's tile count) -- negligible per-case impact, not clustered in any
# directory/grid-position pattern (DJ's 6/7 share is explained by DJ being
# 41% of this pool's tiles, not a systematic problem: DJ's bad-tile rate,
# 6/98258=0.0061%, is the same order of magnitude as the overall
# 7/238976=0.0029% rate on a tiny base, not a meaningful cluster).
_BAD_TILE_BASENAMES = {
    'TCGA-DJ-A3UP_x38912_y55296_d0.2274.png',
    'TCGA-DJ-A13R_x90112_y47104_d0.1992.png',
    'TCGA-E3-A3E2_x50176_y45056_d0.1085.png',
    'TCGA-DJ-A3VM_x31744_y39936_d0.2875.png',
    'TCGA-DJ-A2Q2_x41984_y29696_d0.1879.png',
    'TCGA-DJ-A2PX_x11264_y56320_d0.5850.png',
    'TCGA-DJ-A2QA_x55296_y46080_d0.1759.png',
    # Found live (2026-08-27): crashed a real training run mid-fold-0 with
    # an uncaught DecodePng error. Confirmed corrupt (bad IDAT checksum) on
    # the USB source too, same byte size as the internal copy -- pre-existing
    # in the data, not a copy artifact, and missed by image_stage10b's
    # 2026-08-24 verify pass despite being the SAME case as one of the 7
    # tiles that pass did catch (TCGA-DJ-A3UP). That pass's coverage wasn't
    # exhaustive; `.ignore_errors()` in image_stage4_data_loader.py's
    # build_dataset_from_lists is the durable fix for any others like it --
    # this explicit entry is just the for-the-record match of the existing
    # list's convention.
    'TCGA-DJ-A3UP_x29696_y90112_d0.1064.png',
}
# Reconstructed against TILES_ROOT (now the internal copy, not the USB
# drive's original path these were first found under) so the exclusion
# still matches -- a stale hardcoded /media/... prefix would silently match
# nothing post-move and let the 7 known-corrupt PNGs back into the index.
_BAD_TILES = {str(TILES_ROOT / 'fvPTC' / name) for name in _BAD_TILE_BASENAMES}
n_before_excl = sum(len(v) for v in tile_index.values())
for cid in tile_index:
    tile_index[cid] = [p for p in tile_index[cid] if p not in _BAD_TILES]
n_after_excl = sum(len(v) for v in tile_index.values())
log(f'Excluded {n_before_excl - n_after_excl} confirmed-corrupt tile file(s) from the index '
    f'({n_before_excl} -> {n_after_excl} total tiles indexed).')
assert n_before_excl - n_after_excl == len(_BAD_TILES), 'exclusion count mismatch -- a bad-tile path did not match the index'


def build_model():
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(HEAD_DROPOUT)(x)
    x = tf.keras.layers.Dense(128, activation='relu',
                               kernel_regularizer=tf.keras.regularizers.l2(HEAD_L2))(x)
    x = tf.keras.layers.Dropout(HEAD_DROPOUT)(x)
    outputs = tf.keras.layers.Dense(2, activation='softmax',
                                     kernel_regularizer=tf.keras.regularizers.l2(HEAD_L2))(x)
    return tf.keras.Model(inputs, outputs)


class CSVEpochLogger(tf.keras.callbacks.Callback):
    """Per-epoch (not just final) train+val loss/accuracy, tagged by fold,
    appended to one shared CSV across all 5 folds."""

    def __init__(self, writer, f, fold):
        super().__init__()
        self.writer, self.f, self.fold = writer, f, fold
        self.global_step = 0
        self.epoch = 0

    def on_train_batch_end(self, batch, logs=None):
        self.global_step += 1
        if self.global_step % 25 == 0:
            gpu_mem = tf.config.experimental.get_memory_info('GPU:0')
            log(f'fold {self.fold} epoch {self.epoch} step {batch} (global {self.global_step}): '
                f'loss={logs.get("loss"):.4f} acc={logs.get("accuracy"):.4f} '
                f'gpu_mem_current={gpu_mem["current"]/1e9:.2f}GB peak={gpu_mem["peak"]/1e9:.2f}GB')

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch
        log(f'--- fold {self.fold} epoch {epoch} starting ---')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.writer.writerow([self.fold, epoch, self.global_step,
                               logs.get('loss'), logs.get('accuracy'),
                               logs.get('val_loss'), logs.get('val_accuracy')])
        self.f.flush()
        log(f'=== fold {self.fold} epoch {epoch} done -- train: loss={logs.get("loss"):.4f} '
            f'acc={logs.get("accuracy"):.4f} | VAL: val_loss={logs.get("val_loss")} '
            f'val_acc={logs.get("val_accuracy")} ===')


log_f = open(LOG_CSV, 'w', newline='')
log_writer = csv.writer(log_f)
log_writer.writerow(['fold', 'epoch', 'step_global', 'loss', 'accuracy', 'val_loss', 'val_accuracy'])

t_run_start = time.time()
fold_results = {}

for fold in range(N_FOLDS):
    log(f'============ FOLD {fold} ============')
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)

    train_fp, train_lb = list_tile_paths_cv(fold, 'train', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
    val_fp, val_lb = list_tile_paths_cv(fold, 'val', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
    log(f'fold {fold}: train tiles={len(train_fp)}, val tiles={len(val_fp)}')

    class_weight_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=np.array(train_lb))
    class_weight = {0: float(class_weight_arr[0]), 1: float(class_weight_arr[1])}
    log(f'fold {fold} class_weight (from this fold\'s actual train-tile labels): {class_weight}')

    train_ds = build_dataset_from_lists(train_fp, train_lb, batch_size=BATCH_SIZE, augment=True, seed=SEED + fold)
    val_ds = build_dataset_from_lists(val_fp, val_lb, batch_size=BATCH_SIZE, augment=False, seed=SEED + fold)
    train_ds = train_ds.repeat()
    val_ds = val_ds.repeat()

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    epoch_logger = CSVEpochLogger(log_writer, log_f, fold)
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    # Per-epoch checkpoint (overwritten each epoch), separate from the
    # end-of-fold restore_best_weights save below: bounds crash loss to at
    # most the current epoch's progress within a fold, not the whole fold.
    epoch_ckpt_path = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_epoch_checkpoint.weights.h5')
    epoch_ckpt = tf.keras.callbacks.ModelCheckpoint(
        epoch_ckpt_path, save_weights_only=True, save_freq='epoch', verbose=1)

    t0 = time.time()
    model.fit(train_ds, steps_per_epoch=STEPS_PER_EPOCH, validation_data=val_ds,
              validation_steps=VALIDATION_STEPS, epochs=EPOCHS, class_weight=class_weight,
              callbacks=[epoch_logger, epoch_ckpt, es], verbose=0)
    log(f'fold {fold} training done in {time.time()-t0:.1f}s')

    weights_path = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_head.weights.h5')
    model.save_weights(weights_path)
    log(f'fold {fold}: saved head weights to {weights_path}')

    # Bounded eval with real predictions -> MCC/AUC/Recall (Keras only
    # tracked loss/accuracy natively above).
    n_use = min(len(val_fp), N_EVAL_TILES)
    eval_fp, eval_lb = val_fp[:n_use], val_lb[:n_use]
    eval_ds = build_dataset_from_lists(eval_fp, eval_lb, batch_size=BATCH_SIZE, augment=False)
    t_eval0 = time.time()
    y_proba = model.predict(eval_ds, verbose=0)[:, 1]
    y_true = np.array(eval_lb[:len(y_proba)])
    y_pred = (y_proba >= 0.5).astype(int)
    log(f'fold {fold}: eval predict on {len(y_true)} tiles took {time.time()-t_eval0:.1f}s')

    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    log(f'fold {fold} EVAL RESULT: MCC={mcc:.4f} AUC={auc:.4f} Recall={recall:.4f} Acc={acc:.4f} '
        f'(n={len(y_true)} tiles)')

    case_ids = [os.path.basename(p).split('_x')[0] for p in eval_fp[:len(y_proba)]]
    npz_path = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_results.npz')
    np.savez(npz_path, y_true=y_true, y_pred=y_pred, y_proba=y_proba,
             case_ids=np.array(case_ids))

    json_path = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_results.json')
    result = dict(fold=fold, mcc=float(mcc), auc=float(auc), recall=float(recall), accuracy=float(acc),
                  n_eval_tiles=int(len(y_true)), n_train_tiles=len(train_fp), n_val_tiles=len(val_fp),
                  class_weight=class_weight, train_time_s=time.time() - t0)
    with open(json_path, 'w') as jf:
        json.dump(result, jf, indent=2)
    fold_results[fold] = result
    log(f'fold {fold}: saved {json_path} and {npz_path}')

log_f.close()

mccs = [fold_results[f]['mcc'] for f in range(N_FOLDS)]
aucs = [fold_results[f]['auc'] for f in range(N_FOLDS)]
recalls = [fold_results[f]['recall'] for f in range(N_FOLDS)]

log('')
log('=== 5-fold CV summary (flat CV, NOT nested -- see module docstring) ===')
for f in range(N_FOLDS):
    r = fold_results[f]
    log(f'  fold {f}: MCC={r["mcc"]:.4f} AUC={r["auc"]:.4f} Recall={r["recall"]:.4f} Acc={r["accuracy"]:.4f}')
log(f'MCC:    {np.mean(mccs):.4f} +/- {np.std(mccs):.4f}')
log(f'AUC:    {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}')
log(f'Recall: {np.mean(recalls):.4f} +/- {np.std(recalls):.4f}')

summary_path = os.path.join(RESULTS_DIR, 'image_stage10_cv_summary.json')
with open(summary_path, 'w') as f:
    json.dump(dict(
        mcc_mean=float(np.mean(mccs)), mcc_std=float(np.std(mccs)),
        auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
        recall_mean=float(np.mean(recalls)), recall_std=float(np.std(recalls)),
        per_fold=fold_results, n_folds=N_FOLDS, method='flat 5-fold CV (not nested)',
        hyperparameters=dict(dropout=HEAD_DROPOUT, l2=HEAD_L2, lr=1e-3, batch_size=BATCH_SIZE,
                              steps_per_epoch=STEPS_PER_EPOCH, validation_steps=VALIDATION_STEPS,
                              epochs_cap=EPOCHS, early_stopping_patience=3),
        total_wall_time_s=time.time() - t_run_start,
    ), f, indent=2)
log(f'Saved {summary_path}')
log(f'Total run time: {time.time() - t_run_start:.1f}s')
log('IMAGE_STAGE10_CONFOUND_CV_COMPLETE.')
