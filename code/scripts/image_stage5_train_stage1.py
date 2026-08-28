"""
Stage 5: EfficientNetB0 image branch, Stage 1 -- frozen ImageNet backbone,
train only a small classification head on top. Goal for this run: confirm
the end-to-end pipeline (tiles -> Macenko -> augmentation -> EfficientNetB0
-> head) produces a training curve that shows real learning (loss
decreasing, not flat/collapsed) on the GPU -- not a fully tuned final model.

Data pipeline throughput was measured at ~25 tiles/sec (Macenko normalization,
not the model, is the bottleneck -- per-tile eigendecomposition + least-
squares on ~262k-pixel arrays). A full epoch over the 272,286-tile train
split would take ~3 hours, well beyond today's scope, so steps_per_epoch is
bounded instead of using full epochs.

Launched detached (nohup) so it survives the session ending; per-batch and
per-epoch metrics are logged to RESULTS_PATH/image_stage5_training_log.csv
so progress/curves can be checked without needing the live process.
"""
import os
import sys
import csv
import json
import time

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import build_dataset, list_tile_paths

RESULTS_DIR = "/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results"
os.makedirs(RESULTS_DIR, exist_ok=True)
LOG_CSV = os.path.join(RESULTS_DIR, "image_stage5_training_log.csv")
MODEL_OUT = os.path.join(RESULTS_DIR, "image_stage5_head.weights.h5")

BATCH_SIZE = 32
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 50
EPOCHS = 5
SEED = 42


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# --- Mandatory GPU check -- do NOT proceed on CPU silently (explicit
# project requirement: report the mismatch and stop, don't fall back). ---
gpus = tf.config.list_physical_devices('GPU')
log(f'GPU devices: {gpus}')
if not gpus:
    log('FATAL: no GPU detected by TensorFlow. Refusing to proceed on CPU '
        '-- fix the CUDA/cuDNN setup (see LD_LIBRARY_PATH requirement in '
        'macenko_stain_norm.py-adjacent docs) before rerunning.')
    sys.exit(1)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
log(f'Memory growth enabled on {len(gpus)} GPU(s) -- will not grab all '
    f'24GB upfront, actual usage should track real need.')

tf.keras.utils.set_random_seed(SEED)

log('Indexing tiles / building datasets...')
train_ds, n_train = build_dataset('train', batch_size=BATCH_SIZE, augment=True, seed=SEED)
val_ds, n_val = build_dataset('test', batch_size=BATCH_SIZE, augment=False, seed=SEED)
train_ds = train_ds.repeat()
val_ds = val_ds.repeat()
log(f'train tiles: {n_train}, test tiles: {n_val}')

log('Building EfficientNetB0 (frozen ImageNet backbone) + trainable head...')
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(2, activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)

n_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
n_frozen = sum(int(np.prod(w.shape)) for w in base_model.weights)
log(f'Trainable params (head only): {n_trainable}, frozen backbone params: {n_frozen}')

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

# Class balance from the measured train-split tile counts (cvPTC=152679,
# fvPTC=119607) -- same balanced-weighting convention used throughout the
# methylation branch (sklearn's compute_class_weight('balanced', ...)).
n_cv, n_fv = 152679, 119607
n_total = n_cv + n_fv
class_weight = {0: n_total / (2 * n_cv), 1: n_total / (2 * n_fv)}
log(f'class_weight: {class_weight}')


class CSVBatchLogger(tf.keras.callbacks.Callback):
    """Logs every training batch (not just epoch-end) to CSV, so the curve
    is inspectable while the run is still in progress, and prints a GPU
    memory/utilization line periodically as an explicit in-band confirmation
    that training is actually running on GPU, not just that it was detected
    at start."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.f = open(path, 'w', newline='')
        self.writer = csv.writer(self.f)
        self.writer.writerow(['epoch', 'batch', 'step_global', 'loss', 'accuracy', 'wall_time_s'])
        self.global_step = 0
        self.t0 = time.time()
        self.epoch = 0

    def on_train_batch_end(self, batch, logs=None):
        self.global_step += 1
        self.writer.writerow([self.epoch, batch, self.global_step,
                               logs.get('loss'), logs.get('accuracy'),
                               f'{time.time() - self.t0:.1f}'])
        self.f.flush()
        if self.global_step % 25 == 0:
            gpu_mem = tf.config.experimental.get_memory_info('GPU:0')
            log(f'epoch {self.epoch} step {batch} (global {self.global_step}): '
                f'loss={logs.get("loss"):.4f} acc={logs.get("accuracy"):.4f} '
                f'gpu_mem_current={gpu_mem["current"] / 1e9:.2f}GB peak={gpu_mem["peak"] / 1e9:.2f}GB')

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch
        log(f'--- Epoch {epoch} starting ---')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        log(f'=== Epoch {epoch} done -- '
            f'train: loss={logs.get("loss"):.4f} acc={logs.get("accuracy"):.4f} | '
            f'VAL: val_loss={logs.get("val_loss")} val_acc={logs.get("val_accuracy")} '
            f'=== (full logs: {logs})')


csv_logger = CSVBatchLogger(LOG_CSV)
es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

log(f'Starting training: {EPOCHS} epochs x {STEPS_PER_EPOCH} steps '
    f'(batch={BATCH_SIZE}), validation_steps={VALIDATION_STEPS}...')
log(f'Estimated wall-clock at measured ~25 tiles/sec pipeline throughput: '
    f'~{EPOCHS * (STEPS_PER_EPOCH + VALIDATION_STEPS) * BATCH_SIZE / 25 / 60:.1f} min '
    f'(data-loading-bound, not GPU-compute-bound)')

t_start = time.time()
history = model.fit(
    train_ds,
    steps_per_epoch=STEPS_PER_EPOCH,
    validation_data=val_ds,
    validation_steps=VALIDATION_STEPS,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[csv_logger, es],
    verbose=0,
)
log(f'Training complete in {time.time() - t_start:.1f}s')

model.save_weights(MODEL_OUT)
log(f'Saved head weights to {MODEL_OUT}')

log('Final history: ' + json.dumps({k: [float(x) for x in v] for k, v in history.history.items()}))
log('IMAGE_STAGE5_TRAINING_COMPLETE.')
