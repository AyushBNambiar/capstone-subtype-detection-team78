"""
Stage 6: mandatory EM-vs-non-EM subgroup evaluation (per the decision already
recorded in docs/image_branch_tss_site_confound_check.md): TCGA-EM-* is 100%
fvPTC (37/37 cases) and 0% cvPTC in this cohort, and separately shown to be
near-perfectly ink-line-free (~32x lower line-artifact rate than non-EM
sites) -- both are technical/institutional shortcuts a CNN could exploit
instead of real morphology. This script evaluates the trained head
separately on EM-sourced vs non-EM-sourced TEST tiles: a meaningfully higher
score on EM tiles is direct evidence of site-shortcut exploitation, not
proof either way on its own, but required reporting per that doc's decision.
"""
import csv
import os
import sys
import time

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import (
    _index_tiles_by_case, SPLIT_CSV, LABEL_TO_IDX, IMG_SIZE,
    _load_and_normalize, _preprocess_effnet,
)

RESULTS_DIR = "/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results"
MODEL_WEIGHTS = os.path.join(RESULTS_DIR, "image_stage5_head.weights.h5")
BATCH_SIZE = 32


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def build_subgroup_dataset(site_filter, seed=99):
    """site_filter: 'EM' or 'non-EM'. Returns (dataset, n_tiles, n_cases)."""
    with open(SPLIT_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'test']
    if site_filter == 'EM':
        rows = [r for r in rows if r['tss_site'] == 'EM']
    else:
        rows = [r for r in rows if r['tss_site'] != 'EM']

    tile_index = _index_tiles_by_case()
    filepaths, labels = [], []
    for r in rows:
        case_tiles = tile_index.get(r['case_id'], [])
        filepaths.extend(case_tiles)
        labels.extend([LABEL_TO_IDX[r['label']]] * len(case_tiles))

    import random
    paired = list(zip(filepaths, labels))
    random.Random(seed).shuffle(paired)
    filepaths, labels = zip(*paired) if paired else ([], [])
    filepaths, labels = list(filepaths), list(labels)

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    ds = ds.map(_load_and_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(_preprocess_effnet, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, len(filepaths), len(rows)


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
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    gpus = tf.config.list_physical_devices('GPU')
    log(f'GPU devices: {gpus}')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if not os.path.exists(MODEL_WEIGHTS):
        log(f'FATAL: no trained weights found at {MODEL_WEIGHTS} -- run '
            f'image_stage5_train_stage1.py first.')
        sys.exit(1)

    log('Building model and loading trained head weights...')
    model = build_model()
    model.load_weights(MODEL_WEIGHTS)

    # Cap per-subgroup evaluation size for speed (same ~25 tiles/sec Macenko
    # bottleneck as training) -- 1000 tiles/subgroup is enough for a
    # meaningful accuracy estimate without a multi-hour eval pass.
    MAX_EVAL_TILES = 1000

    results = {}
    for group in ['EM', 'non-EM']:
        ds, n_tiles, n_cases = build_subgroup_dataset(group)
        n_use = min(n_tiles, MAX_EVAL_TILES)
        steps = max(1, n_use // BATCH_SIZE)
        log(f'{group}: {n_cases} test cases, {n_tiles} tiles total, '
            f'evaluating on {steps * BATCH_SIZE} tiles ({steps} steps)...')
        t0 = time.time()
        loss, acc = model.evaluate(ds.take(steps), verbose=0)
        log(f'{group}: loss={loss:.4f} acc={acc:.4f} ({time.time()-t0:.1f}s)')
        results[group] = dict(loss=loss, acc=acc, n_cases=n_cases, n_tiles_total=n_tiles, n_tiles_eval=steps*BATCH_SIZE)

    log('')
    log('=== EM vs non-EM subgroup comparison ===')
    log(f'EM:     acc={results["EM"]["acc"]:.4f}  loss={results["EM"]["loss"]:.4f}  '
        f'({results["EM"]["n_cases"]} cases, {results["EM"]["n_tiles_eval"]} tiles evaluated)')
    log(f'non-EM: acc={results["non-EM"]["acc"]:.4f}  loss={results["non-EM"]["loss"]:.4f}  '
        f'({results["non-EM"]["n_cases"]} cases, {results["non-EM"]["n_tiles_eval"]} tiles evaluated)')
    gap = results["EM"]["acc"] - results["non-EM"]["acc"]
    log(f'Accuracy gap (EM - non-EM): {gap:+.4f}')
    if abs(gap) > 0.05:
        log('FLAG: >5 percentage point gap -- per docs/image_branch_tss_site_confound_check.md, '
            'this is reportable evidence of possible site-shortcut exploitation, not filed away as a caveat.')
    else:
        log('Gap is small (<=5 points) -- supporting (not conclusive, n is small either way) evidence '
            'the model is not strongly relying on the EM site shortcut.')
    log('IMAGE_STAGE6_EM_SUBGROUP_EVAL_COMPLETE.')
