"""
Stage 13: two-stage fine-tuning, Stage 2, full 5-fold run.

Follows directly from image_stage12_finetune_stage2_fold0_test.py's single-
fold pilot (fold 0: MCC 0.074 -> 0.258, AUC 0.576 -> 0.687, Recall 0.353 ->
0.557, Acc 0.578 -> 0.647, 16.2 min) -- a large, unambiguous gain that
justified running the same procedure across all 5 folds rather than just
the one.

Per fold: loads that fold's Stage-1 best head weights
(image_stage10_fold{N}_head.weights.h5), unfreezes EfficientNetB0's last two
block-groups (block6, block7) plus top_conv/top_bn/top_activation, and
continues training with a FRESH two-optimizer setup each fold (head at the
unchanged Stage-1 LR of 1e-3, backbone at 1e-4 -- 10x lower) -- no reused
Stage-1 OR cross-fold optimizer state. Same dropout/L2/EarlyStopping
(patience=3) as both prior stages. Manual GradientTape training loop, same
reasoning as Stage-2's fold-0 pilot: Keras doesn't natively support
per-layer-group learning rates through model.fit().

Per-epoch checkpointing (overwritten each epoch, per fold) -- same policy
established for image_stage10_confound_cv_train.py: a crash loses at most
the current epoch's progress within a fold, not the whole fold.

Outputs mirror image_stage10_confound_cv_train.py's naming/format
(image_stage13_fold{N}_results.json/.npz, shared training-log CSV, final
cv_summary.json) for direct comparability, under a new image_stage13_
prefix so Stage-2's fold-0 pilot outputs (image_stage12_*) stay untouched
as a record, same convention as image_stage9 vs image_stage9b.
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
LOG_CSV = os.path.join(RESULTS_DIR, "image_stage13_cv_training_log.csv")

N_FOLDS = 5
HEAD_LR = 1e-3       # unchanged from Stage 1
BACKBONE_LR = 1e-4   # 10x lower -- same choice validated in the fold-0 pilot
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

with open(DEMO_CSV) as f:
    demo_ids = set(r['case_id'] for r in csv.DictReader(f))
with open(CV_SPLIT_CSV) as f:
    cv_rows = list(csv.DictReader(f))
assert len(cv_rows) == 76 and sum(1 for r in cv_rows if r['tss_site'] == 'EM') == 0, \
    'CV pool does not match spec -- see image_stage10_confound_cv_train.py'
assert sum(1 for r in cv_rows if r['case_id'] in demo_ids) == 0, 'PairedDemoSet case found in CV pool'
log(f'CV pool verified: {len(cv_rows)} cases, 0 EM, 0 PairedDemoSet.')

log('Indexing tiles from internal copy (single scan, reused across all 5 folds)...')
tile_index = _index_tiles_by_case(tiles_root=TILES_ROOT)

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
    """Must stay architecturally identical to image_stage10's build_model()
    -- Stage-1 saved weights are loaded into this exact structure per fold."""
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


log_f = open(LOG_CSV, 'w', newline='')
log_writer = csv.writer(log_f)
log_writer.writerow(['fold', 'epoch', 'step_global', 'loss', 'accuracy', 'val_loss', 'val_accuracy'])

t_run_start = time.time()
fold_results = {}

for fold in range(N_FOLDS):
    log(f'============ FOLD {fold} (Stage 2: fine-tune) ============')
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)

    stage1_weights = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_head.weights.h5')
    if not os.path.exists(stage1_weights):
        log(f'FATAL: {stage1_weights} not found -- Stage 1 must be complete for all folds first.')
        sys.exit(1)

    model, base_model, head_layers = build_model()
    model.load_weights(stage1_weights)
    log(f'fold {fold}: loaded Stage-1 best head weights from {stage1_weights}')

    base_model.trainable = True
    n_unfrozen = 0
    for layer in base_model.layers:
        if layer.name.startswith(UNFREEZE_PREFIXES):
            layer.trainable = True
            n_unfrozen += 1
        else:
            layer.trainable = False
    log(f'fold {fold}: unfroze {n_unfrozen} backbone layers matching {UNFREEZE_PREFIXES}')

    head_vars = [v for l in head_layers for v in l.trainable_variables]
    backbone_vars = list(base_model.trainable_variables)
    assert len(backbone_vars) > 0, 'no backbone variables became trainable -- unfreeze prefix match failed'
    log(f'fold {fold}: trainable params: '
        f'{sum(int(tf.size(v)) for v in head_vars + backbone_vars):,} '
        f'(head: {sum(int(tf.size(v)) for v in head_vars):,}, backbone: {sum(int(tf.size(v)) for v in backbone_vars):,})')

    head_optimizer = tf.keras.optimizers.Adam(learning_rate=HEAD_LR)
    backbone_optimizer = tf.keras.optimizers.Adam(learning_rate=BACKBONE_LR)
    log(f'fold {fold}: fresh optimizers built (head_lr={HEAD_LR}, backbone_lr={BACKBONE_LR}, no reused state)')

    train_fp, train_lb = list_tile_paths_cv(fold, 'train', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
    val_fp, val_lb = list_tile_paths_cv(fold, 'val', tile_index=tile_index, seed=SEED, cv_split_csv=CV_SPLIT_CSV)
    log(f'fold {fold}: train tiles={len(train_fp)}, val tiles={len(val_fp)} (same split as Stage 1)')

    class_weight_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=np.array(train_lb))
    class_weight = {0: float(class_weight_arr[0]), 1: float(class_weight_arr[1])}
    cw_tensor = tf.constant([class_weight[0], class_weight[1]], dtype=tf.float32)
    log(f'fold {fold}: class_weight: {class_weight}')

    train_ds = build_dataset_from_lists(train_fp, train_lb, batch_size=BATCH_SIZE, augment=True, seed=SEED + fold).repeat()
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

    epoch_ckpt_path = os.path.join(RESULTS_DIR, f'image_stage13_fold{fold}_epoch_checkpoint.weights.h5')
    train_iter = iter(train_ds)
    best_val_loss = float('inf')
    best_weights = None
    patience_counter = 0
    global_step = 0
    t_fold_start = time.time()
    epochs_run = 0

    for epoch in range(EPOCHS_MAX):
        log(f'--- fold {fold} epoch {epoch} starting ---')
        train_loss_metric.reset_state()
        train_acc_metric.reset_state()
        for step in range(STEPS_PER_EPOCH):
            x_batch, y_batch = next(train_iter)
            train_step(x_batch, y_batch)
            global_step += 1
            if (step + 1) % 25 == 0:
                gpu_mem = tf.config.experimental.get_memory_info('GPU:0')
                log(f'fold {fold} epoch {epoch} step {step} (global {global_step}): '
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
        log_writer.writerow([fold, epoch, global_step, train_loss_v, train_acc_v, val_loss_v, val_acc_v])
        log_f.flush()
        log(f'=== fold {fold} epoch {epoch} done -- train: loss={train_loss_v:.4f} acc={train_acc_v:.4f} '
            f'| VAL: val_loss={val_loss_v:.4f} val_acc={val_acc_v:.4f} ===')
        epochs_run = epoch + 1

        # Per-epoch checkpoint (overwritten each epoch) -- same crash-safety
        # policy as image_stage10_confound_cv_train.py: bounds loss to at
        # most the current epoch, not the whole fold.
        model.save_weights(epoch_ckpt_path)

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

    if best_weights is not None:
        for v, w in zip(model.weights, best_weights):
            v.assign(w)
        log(f'fold {fold}: restored best-val-loss weights (restore_best_weights equivalent).')

    weights_path = os.path.join(RESULTS_DIR, f'image_stage13_fold{fold}_head.weights.h5')
    model.save_weights(weights_path)
    log(f'fold {fold}: saved fine-tuned weights to {weights_path}')
    fold_train_time = time.time() - t_fold_start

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
    log(f'fold {fold} EVAL RESULT: MCC={mcc:.4f} AUC={auc:.4f} Recall={recall:.4f} Acc={acc:.4f} (n={len(y_true)} tiles)')

    case_ids = [os.path.basename(p).split('_x')[0] for p in eval_fp[:len(y_proba)]]
    npz_path = os.path.join(RESULTS_DIR, f'image_stage13_fold{fold}_results.npz')
    np.savez(npz_path, y_true=y_true, y_pred=y_pred, y_proba=y_proba, case_ids=np.array(case_ids))

    json_path = os.path.join(RESULTS_DIR, f'image_stage13_fold{fold}_results.json')
    result = dict(fold=fold, stage='stage2_finetune', mcc=float(mcc), auc=float(auc), recall=float(recall),
                  accuracy=float(acc), n_eval_tiles=int(len(y_true)), n_train_tiles=len(train_fp),
                  n_val_tiles=len(val_fp), class_weight=class_weight, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
                  unfrozen_layers=n_unfrozen, epochs_run=epochs_run, train_time_s=fold_train_time,
                  stage1_comparison=None)
    with open(json_path, 'w') as jf:
        json.dump(result, jf, indent=2)
    fold_results[fold] = result
    log(f'fold {fold}: saved {json_path} and {npz_path}')

log_f.close()

# Pull Stage-1 per-fold numbers in for a direct side-by-side in the summary.
stage1_results = {}
for fold in range(N_FOLDS):
    p = os.path.join(RESULTS_DIR, f'image_stage10_fold{fold}_results.json')
    if os.path.exists(p):
        with open(p) as f:
            stage1_results[fold] = json.load(f)

mccs = [fold_results[f]['mcc'] for f in range(N_FOLDS)]
aucs = [fold_results[f]['auc'] for f in range(N_FOLDS)]
recalls = [fold_results[f]['recall'] for f in range(N_FOLDS)]

log('')
log('=== 5-fold Stage-2 (fine-tuned) summary vs Stage-1 (frozen) ===')
for f in range(N_FOLDS):
    r = fold_results[f]
    s1 = stage1_results.get(f, {})
    log(f'  fold {f}: Stage2 MCC={r["mcc"]:.4f} AUC={r["auc"]:.4f} Recall={r["recall"]:.4f} Acc={r["accuracy"]:.4f}'
        + (f'  | Stage1 was MCC={s1.get("mcc",float("nan")):.4f} AUC={s1.get("auc",float("nan")):.4f} '
           f'Recall={s1.get("recall",float("nan")):.4f} Acc={s1.get("accuracy",float("nan")):.4f}' if s1 else ''))
log(f'Stage2 MCC:    {np.mean(mccs):.4f} +/- {np.std(mccs):.4f}')
log(f'Stage2 AUC:    {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}')
log(f'Stage2 Recall: {np.mean(recalls):.4f} +/- {np.std(recalls):.4f}')
if stage1_results:
    s1_mccs = [stage1_results[f]['mcc'] for f in range(N_FOLDS) if f in stage1_results]
    s1_aucs = [stage1_results[f]['auc'] for f in range(N_FOLDS) if f in stage1_results]
    s1_recalls = [stage1_results[f]['recall'] for f in range(N_FOLDS) if f in stage1_results]
    log(f'Stage1 MCC:    {np.mean(s1_mccs):.4f} +/- {np.std(s1_mccs):.4f}')
    log(f'Stage1 AUC:    {np.mean(s1_aucs):.4f} +/- {np.std(s1_aucs):.4f}')
    log(f'Stage1 Recall: {np.mean(s1_recalls):.4f} +/- {np.std(s1_recalls):.4f}')

summary_path = os.path.join(RESULTS_DIR, 'image_stage13_cv_summary.json')
with open(summary_path, 'w') as f:
    json.dump(dict(
        mcc_mean=float(np.mean(mccs)), mcc_std=float(np.std(mccs)),
        auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
        recall_mean=float(np.mean(recalls)), recall_std=float(np.std(recalls)),
        per_fold=fold_results, stage1_per_fold=stage1_results, n_folds=N_FOLDS,
        method='Stage 2: two-stage fine-tuning (block6+block7+top unfrozen), flat 5-fold CV (not nested)',
        hyperparameters=dict(dropout=HEAD_DROPOUT, l2=HEAD_L2, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
                              unfreeze_prefixes=list(UNFREEZE_PREFIXES), batch_size=BATCH_SIZE,
                              steps_per_epoch=STEPS_PER_EPOCH, validation_steps=VALIDATION_STEPS,
                              epochs_cap=EPOCHS_MAX, early_stopping_patience=PATIENCE),
        total_wall_time_s=time.time() - t_run_start,
    ), f, indent=2)
log(f'Saved {summary_path}')
log(f'Total run time: {time.time() - t_run_start:.1f}s ({(time.time() - t_run_start)/60:.1f} min)')
log('IMAGE_STAGE13_FINETUNE_5FOLD_COMPLETE.')
