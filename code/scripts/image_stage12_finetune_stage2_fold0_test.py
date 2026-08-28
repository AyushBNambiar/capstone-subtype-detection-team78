"""
Stage 12: two-stage fine-tuning, Stage 2 -- single-fold (fold 0) test.

Stage 1 (image_stage10_confound_cv_train.py, done 2026-08-27) trained the
head only, EfficientNetB0 backbone fully frozen. Fold 0 was its weakest
fold (MCC=0.0741, AUC=0.5763, Recall=0.3534, Acc=0.5775) -- flagged as a
candidate for improvement since a frozen backbone is a pure linear probe on
raw ImageNet features, never adapted to H&E histology.

This script: loads fold 0's Stage-1 best head weights
(image_stage10_fold0_head.weights.h5, the restore_best_weights checkpoint),
unfreezes EfficientNetB0's last two named block groups (block6, block7) plus
the top_conv/top_bn/top_activation layers immediately after them (the last
feature-transform step before global-average-pooling -- not part of a
numbered "block" but naturally belongs with "the last part of the
backbone"), and continues training with a FRESH two-optimizer setup: head
at its original 1e-3, backbone at 1e-4 (10x lower, within the requested
5-10x range) -- built as brand-new Adam instances, no reused Stage-1
optimizer state, per the explicit ask.

Everything else (dropout 0.5, L2=1e-3 on the head's Dense layers, batch
size 32, steps_per_epoch 300, validation_steps 50, EarlyStopping
patience=3) matches Stage 1 for a single-variable comparison. Since Keras
does not natively support per-layer-group learning rates through
model.fit(), this uses a manual GradientTape training loop (two optimizers,
one per variable group) rather than model.fit() -- this also sidesteps
uncertainty about Keras 3's exact train_step() override API compatibility
for a case this specific.

Single-fold test only (fold 0), not a full 5-fold rerun -- exploratory,
to see whether unfreezing helps before committing to the ~5x cost of
doing this for every fold.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import matthews_corrcoef, roc_auc_score, recall_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import _index_tiles_by_case, list_tile_paths_cv, build_dataset_from_lists

INTERNAL_DATA_ROOT = Path("/home/pesu-rf/capstone_local_data")
TILES_ROOT = INTERNAL_DATA_ROOT / "TCGA_Tiles"
CV_SPLIT_CSV = INTERNAL_DATA_ROOT / "image_branch_confound_cv_split_v2.csv"
DEMO_CSV = INTERNAL_DATA_ROOT / "PairedDemoSet" / "image_case_ids.csv"
RESULTS_DIR = str(INTERNAL_DATA_ROOT / "Results")
STAGE1_HEAD_WEIGHTS = os.path.join(RESULTS_DIR, "image_stage10_fold0_head.weights.h5")
LOG_CSV = os.path.join(RESULTS_DIR, "image_stage12_fold0_stage2_training_log.csv")

FOLD = 0
HEAD_LR = 1e-3       # unchanged from Stage 1 (image_stage10_confound_cv_train.py:212)
BACKBONE_LR = 1e-4   # 10x lower than head LR -- within the requested 5-10x range
HEAD_DROPOUT = 0.5
HEAD_L2 = 1e-3
BATCH_SIZE = 32
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 50
EPOCHS_MAX = 15
PATIENCE = 3
N_EVAL_TILES = 1600
SEED = 42
UNFREEZE_PREFIXES = ('block6', 'block7', 'top_conv', 'top_bn', 'top_activation')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


gpus = tf.config.list_physical_devices('GPU')
log(f'GPU devices: {gpus}')
if not gpus:
    log('FATAL: no GPU detected by TensorFlow. Refusing to proceed on CPU.')
    sys.exit(1)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

if not os.path.exists(STAGE1_HEAD_WEIGHTS):
    log(f'FATAL: {STAGE1_HEAD_WEIGHTS} not found -- Stage 1 fold 0 must be complete first.')
    sys.exit(1)

with open(DEMO_CSV) as f:
    demo_ids = set(r['case_id'] for r in csv.DictReader(f))
with open(CV_SPLIT_CSV) as f:
    cv_rows = list(csv.DictReader(f))
assert len(cv_rows) == 76 and sum(1 for r in cv_rows if r['tss_site'] == 'EM') == 0, \
    'CV pool does not match spec -- see image_stage10_confound_cv_train.py'
assert sum(1 for r in cv_rows if r['case_id'] in demo_ids) == 0, 'PairedDemoSet case found in CV pool'

log('Indexing tiles from internal copy...')
tile_index = _index_tiles_by_case(tiles_root=TILES_ROOT)

# Same 8-tile exclusion as Stage 1 (7 found 2026-08-24 + 1 found live
# 2026-08-27) -- see image_stage10_confound_cv_train.py for the full record.
_BAD_TILE_BASENAMES = {
    'TCGA-DJ-A3UP_x38912_y55296_d0.2274.png', 'TCGA-DJ-A13R_x90112_y47104_d0.1992.png',
    'TCGA-E3-A3E2_x50176_y45056_d0.1085.png', 'TCGA-DJ-A3VM_x31744_y39936_d0.2875.png',
    'TCGA-DJ-A2Q2_x41984_y29696_d0.1879.png', 'TCGA-DJ-A2PX_x11264_y56320_d0.5850.png',
    'TCGA-DJ-A2QA_x55296_y46080_d0.1759.png', 'TCGA-DJ-A3UP_x29696_y90112_d0.1064.png',
}
_BAD_TILES = {str(TILES_ROOT / 'fvPTC' / name) for name in _BAD_TILE_BASENAMES}
n_before = sum(len(v) for v in tile_index.values())
for cid in tile_index:
    tile_index[cid] = [p for p in tile_index[cid] if p not in _BAD_TILES]
n_after = sum(len(v) for v in tile_index.values())
log(f'Excluded {n_before - n_after} confirmed-corrupt tile file(s) ({n_before} -> {n_after}).')


def build_model():
    """Must stay architecturally identical to image_stage10_confound_cv_train.py's
    build_model() -- Stage 1's saved weights are loaded into this exact
    structure below."""
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(HEAD_DROPOUT)(x)
    head1 = tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(HEAD_L2))
    x = head1(x)
    x = tf.keras.layers.Dropout(HEAD_DROPOUT)(x)
    head2 = tf.keras.layers.Dense(2, activation='softmax', kernel_regularizer=tf.keras.regularizers.l2(HEAD_L2))
    outputs = head2(x)
    model = tf.keras.Model(inputs, outputs)
    return model, base_model, [head1, head2]


tf.keras.utils.set_random_seed(SEED + FOLD)
model, base_model, head_layers = build_model()
model.load_weights(STAGE1_HEAD_WEIGHTS)
log(f'Loaded Stage-1 fold {FOLD} best head weights from {STAGE1_HEAD_WEIGHTS}')

# Unfreeze only the last 2 block-groups + the final top conv/bn/activation
# right before global-average-pooling. training=False stays fixed on the
# base_model(...) call above (unchanged from Stage 1) -- per Keras's
# standard fine-tuning guidance, this keeps BatchNorm layers using their
# pretrained moving statistics (not recomputing on our small batches) while
# gamma/beta and conv kernels in unfrozen layers still receive gradients
# normally, since call-time training=False controls BN's normalization
# source, not whether its trainable weights get gradients.
base_model.trainable = True
n_unfrozen = 0
for layer in base_model.layers:
    if layer.name.startswith(UNFREEZE_PREFIXES):
        layer.trainable = True
        n_unfrozen += 1
    else:
        layer.trainable = False
log(f'Unfroze {n_unfrozen} backbone layers matching {UNFREEZE_PREFIXES}')
log(f'Trainable params: {sum(int(tf.size(v)) for v in model.trainable_variables):,} '
    f'(head: {sum(int(tf.size(v)) for l in head_layers for v in l.trainable_variables):,}, '
    f'backbone: {sum(int(tf.size(v)) for v in base_model.trainable_variables):,})')

head_vars = [v for l in head_layers for v in l.trainable_variables]
backbone_vars = list(base_model.trainable_variables)
assert len(backbone_vars) > 0, 'no backbone variables became trainable -- unfreeze prefix match failed'

head_optimizer = tf.keras.optimizers.Adam(learning_rate=HEAD_LR)
backbone_optimizer = tf.keras.optimizers.Adam(learning_rate=BACKBONE_LR)
log(f'Fresh optimizers built: head_lr={HEAD_LR}, backbone_lr={BACKBONE_LR} (no Stage-1 optimizer state reused)')

train_fp, train_lb = list_tile_paths_cv(FOLD, 'train', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
val_fp, val_lb = list_tile_paths_cv(FOLD, 'val', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
log(f'fold {FOLD}: train tiles={len(train_fp)}, val tiles={len(val_fp)} (same split as Stage 1)')

class_weight_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=np.array(train_lb))
class_weight = {0: float(class_weight_arr[0]), 1: float(class_weight_arr[1])}
cw_tensor = tf.constant([class_weight[0], class_weight[1]], dtype=tf.float32)
log(f'class_weight: {class_weight}')

train_ds = build_dataset_from_lists(train_fp, train_lb, batch_size=BATCH_SIZE, augment=True, seed=SEED + FOLD).repeat()
val_ds = build_dataset_from_lists(val_fp, val_lb, batch_size=BATCH_SIZE, augment=False)

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(reduction='none')
train_loss_metric = tf.keras.metrics.Mean()
train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
val_loss_metric = tf.keras.metrics.Mean()
val_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()


@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        y_pred = model(x, training=True)
        per_sample_loss = loss_fn(y, y_pred)
        sample_w = tf.gather(cw_tensor, y)
        loss = tf.reduce_mean(per_sample_loss * sample_w)
        reg_loss = tf.add_n(model.losses) if model.losses else 0.0
        total_loss = loss + reg_loss
    all_vars = head_vars + backbone_vars
    grads = tape.gradient(total_loss, all_vars)
    head_grads = grads[:len(head_vars)]
    backbone_grads = grads[len(head_vars):]
    head_optimizer.apply_gradients(zip(head_grads, head_vars))
    backbone_optimizer.apply_gradients(zip(backbone_grads, backbone_vars))
    train_loss_metric.update_state(loss)
    train_acc_metric.update_state(y, y_pred)


@tf.function
def val_step(x, y):
    y_pred = model(x, training=False)
    per_sample_loss = loss_fn(y, y_pred)
    val_loss_metric.update_state(tf.reduce_mean(per_sample_loss))
    val_acc_metric.update_state(y, y_pred)


log_f = open(LOG_CSV, 'w', newline='')
log_writer = csv.writer(log_f)
log_writer.writerow(['fold', 'epoch', 'step_global', 'loss', 'accuracy', 'val_loss', 'val_accuracy'])

train_iter = iter(train_ds)
best_val_loss = float('inf')
best_weights = None
patience_counter = 0
global_step = 0
t_run_start = time.time()

for epoch in range(EPOCHS_MAX):
    log(f'--- Stage-2 fold {FOLD} epoch {epoch} starting ---')
    train_loss_metric.reset_state()
    train_acc_metric.reset_state()
    t_epoch0 = time.time()
    for step in range(STEPS_PER_EPOCH):
        x_batch, y_batch = next(train_iter)
        train_step(x_batch, y_batch)
        global_step += 1
        if (step + 1) % 25 == 0:
            gpu_mem = tf.config.experimental.get_memory_info('GPU:0')
            log(f'fold {FOLD} epoch {epoch} step {step} (global {global_step}): '
                f'loss={train_loss_metric.result():.4f} acc={train_acc_metric.result():.4f} '
                f'gpu_mem_current={gpu_mem["current"]/1e9:.2f}GB peak={gpu_mem["peak"]/1e9:.2f}GB')

    val_loss_metric.reset_state()
    val_acc_metric.reset_state()
    val_iter = iter(val_ds)
    for _ in range(VALIDATION_STEPS):
        try:
            x_batch, y_batch = next(val_iter)
        except StopIteration:
            break
        val_step(x_batch, y_batch)

    train_loss_v = float(train_loss_metric.result())
    train_acc_v = float(train_acc_metric.result())
    val_loss_v = float(val_loss_metric.result())
    val_acc_v = float(val_acc_metric.result())
    log_writer.writerow([FOLD, epoch, global_step, train_loss_v, train_acc_v, val_loss_v, val_acc_v])
    log_f.flush()
    log(f'=== Stage-2 fold {FOLD} epoch {epoch} done ({time.time()-t_epoch0:.1f}s) -- '
        f'train: loss={train_loss_v:.4f} acc={train_acc_v:.4f} | VAL: val_loss={val_loss_v:.4f} val_acc={val_acc_v:.4f} ===')

    if val_loss_v < best_val_loss:
        best_val_loss = val_loss_v
        best_weights = [v.numpy() for v in model.weights]
        patience_counter = 0
        log(f'  -> new best val_loss={best_val_loss:.4f}, weights snapshotted')
    else:
        patience_counter += 1
        log(f'  -> no improvement ({patience_counter}/{PATIENCE})')
        if patience_counter >= PATIENCE:
            log(f'EarlyStopping triggered at epoch {epoch} (patience={PATIENCE})')
            break

log_f.close()

if best_weights is not None:
    for v, w in zip(model.weights, best_weights):
        v.assign(w)
    log('Restored best-val-loss weights (restore_best_weights equivalent).')

weights_path = os.path.join(RESULTS_DIR, 'image_stage12_fold0_stage2_finetuned.weights.h5')
model.save_weights(weights_path)
log(f'Saved Stage-2 fine-tuned weights to {weights_path}')

n_use = min(len(val_fp), N_EVAL_TILES)
eval_fp, eval_lb = val_fp[:n_use], val_lb[:n_use]
eval_ds = build_dataset_from_lists(eval_fp, eval_lb, batch_size=BATCH_SIZE, augment=False)
t_eval0 = time.time()
y_proba = model.predict(eval_ds, verbose=0)[:, 1]
y_true = np.array(eval_lb[:len(y_proba)])
y_pred = (y_proba >= 0.5).astype(int)
log(f'eval predict on {len(y_true)} tiles took {time.time()-t_eval0:.1f}s')

mcc = matthews_corrcoef(y_true, y_pred)
auc = roc_auc_score(y_true, y_proba)
recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
acc = accuracy_score(y_true, y_pred)

total_time = time.time() - t_run_start
log('')
log('=== STAGE-2 FOLD-0 TEST RESULT ===')
log(f'MCC={mcc:.4f} AUC={auc:.4f} Recall={recall:.4f} Acc={acc:.4f} (n={len(y_true)} tiles)')
log(f'Stage-1 fold 0 (frozen backbone) was: MCC=0.0741 AUC=0.5763 Recall=0.3534 Acc=0.5775')
log(f'Delta: MCC={mcc-0.0741:+.4f} AUC={auc-0.5763:+.4f} Recall={recall-0.3534:+.4f} Acc={acc-0.5775:+.4f}')
log(f'Total wall-clock time: {total_time:.1f}s ({total_time/60:.1f} min)')

result = dict(fold=FOLD, stage='stage2_finetune_test', mcc=float(mcc), auc=float(auc), recall=float(recall),
              accuracy=float(acc), n_eval_tiles=int(len(y_true)), head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
              unfrozen_layers=n_unfrozen, epochs_run=epoch + 1, total_time_s=total_time,
              stage1_comparison=dict(mcc=0.0741, auc=0.5763, recall=0.3534, accuracy=0.5775))
with open(os.path.join(RESULTS_DIR, 'image_stage12_fold0_stage2_result.json'), 'w') as jf:
    json.dump(result, jf, indent=2)
log('IMAGE_STAGE12_FOLD0_STAGE2_TEST_COMPLETE.')
