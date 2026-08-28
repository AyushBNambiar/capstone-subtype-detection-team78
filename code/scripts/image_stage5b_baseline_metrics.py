"""
Stage 5b: retroactive MCC/AUC/Recall for the stage-5 full-data (EM-included,
confound-affected) baseline, on a bounded 1600-tile sample from its original
test split -- same sample size and methodology as image_stage10's per-fold
CV evaluation, so the two are directly comparable. Keras only tracked
loss/accuracy natively during stage 5's training; these three need explicit
computation from real predictions, done here rather than estimated.
"""
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import matthews_corrcoef, roc_auc_score, recall_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import list_tile_paths, build_dataset_from_lists

RESULTS_DIR = "/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results"
MODEL_WEIGHTS = os.path.join(RESULTS_DIR, "image_stage5_head.weights.h5")
OUT_JSON = os.path.join(RESULTS_DIR, "image_stage5_baseline_metrics.json")
N_EVAL_TILES = 1600
BATCH_SIZE = 32


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


gpus = tf.config.list_physical_devices('GPU')
log(f'GPU devices: {gpus}')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

if not os.path.exists(MODEL_WEIGHTS):
    log(f'FATAL: {MODEL_WEIGHTS} not found.')
    sys.exit(1)


def build_model():
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(2, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)


log('Building model, loading stage-5 head weights...')
model = build_model()
model.load_weights(MODEL_WEIGHTS)

log(f'Building bounded eval set ({N_EVAL_TILES} tiles from stage-5 test split, EM-included)...')
fp, lb = list_tile_paths('test', seed=42)
fp, lb = fp[:N_EVAL_TILES], lb[:N_EVAL_TILES]
ds = build_dataset_from_lists(fp, lb, batch_size=BATCH_SIZE, augment=False)

t0 = time.time()
y_proba = model.predict(ds, verbose=0)[:, 1]
y_true = np.array(lb[:len(y_proba)])
y_pred = (y_proba >= 0.5).astype(int)
log(f'Predicted {len(y_true)} tiles in {time.time()-t0:.1f}s')

mcc = matthews_corrcoef(y_true, y_pred)
auc = roc_auc_score(y_true, y_proba)
recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
acc = accuracy_score(y_true, y_pred)
log(f'stage5 baseline (bounded {len(y_true)}-tile sample): MCC={mcc:.4f} AUC={auc:.4f} Recall={recall:.4f} Acc={acc:.4f}')

with open(OUT_JSON, 'w') as f:
    json.dump(dict(mcc=float(mcc), auc=float(auc), recall=float(recall), accuracy=float(acc),
                    n_tiles=int(len(y_true)), note='EM-included, confound-affected full-data baseline (stage 5)'),
              f, indent=2)
log(f'Saved {OUT_JSON}')
log('IMAGE_STAGE5B_BASELINE_METRICS_COMPLETE.')
