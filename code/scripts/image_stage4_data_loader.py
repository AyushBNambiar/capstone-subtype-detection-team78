"""
Stage 4: tf.data pipeline for the EfficientNetB0 image branch.

Loads tiles from Dataset/TCGA_Tiles/{cvPTC,fvPTC}/, applies Macenko stain
normalization on-the-fly per tile (NOT precomputed to a second copy on disk
-- see macenko_stain_norm.py's docstring), basic geometric augmentation for
the train split, and resizes to EfficientNetB0's native 224x224 input.

Case membership (train/test) comes from the existing case-level split
(Dataset/Datasets/image_branch_case_split.csv, 107 train / 27 test cases) --
tile files are globbed per case from their label subfolder, so the split is
case-level (no case's tiles leak across train/test), not tile-level.
"""
import csv
import random
from pathlib import Path

import tensorflow as tf

from macenko_stain_norm import macenko_normalize

TILES_ROOT = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/TCGA_Tiles")
SPLIT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_case_split.csv")
LABEL_TO_IDX = {'cvPTC': 0, 'fvPTC': 1}
IMG_SIZE = 224


def _index_tiles_by_case(tiles_root=None):
    """Single directory scan per label folder (~185k/165k files each) --
    globbing per-case (134 separate scans) was measured to take >2 minutes
    and counting, since Path.glob re-scans the whole directory listing on
    every call. One os.scandir pass + in-memory grouping is the fix.

    tiles_root: override for TILES_ROOT (default), so callers working from a
    partial local copy of the tile set (e.g. a confound-controlled pool
    mirrored off the USB drive) don't have to touch the module-level
    default other scripts still rely on for the full tile set."""
    import os
    tiles_root = tiles_root or TILES_ROOT
    index = {}  # case_id -> list of filepaths
    for label in LABEL_TO_IDX:
        with os.scandir(tiles_root / label) as it:
            for entry in it:
                if not entry.name.endswith('.png'):
                    continue
                case_id = entry.name.split('_x')[0]
                index.setdefault(case_id, []).append(entry.path)
    return index


def list_tile_paths(split, seed=42):
    """Returns (filepaths, labels) for every tile belonging to cases in the
    given split ('train' or 'test'), pre-shuffled at the Python level.

    BUG FOUND (2026-08-24), fixed here: the split CSV's rows are sorted by
    class (all cvPTC cases, then all fvPTC cases), so building the list by
    iterating CSV rows in order -- as this function originally did --
    produced one giant contiguous ~152,679-tile cvPTC block followed by a
    ~119,607-tile fvPTC block. A downstream tf.data shuffle_buffer of 4000
    (build_dataset) can only ever contain whichever class is currently
    streaming past it, so with steps_per_epoch=300 (9,600 tiles/epoch) and
    validation entirely unshuffled, both a real training run's train batches
    AND its validation batches were confirmed (by direct inspection) to be
    100% cvPTC / 0% fvPTC -- a monoclass stream trained against a monoclass
    validation set, which is why a first real run hit val_accuracy=1.0 /
    val_loss~=0 within one epoch: a constant-output classifier trivially
    "wins" against an accidentally-monoclass validation set. That is NOT
    evidence of learning (real or shortcut-based) -- shuffling here, before
    the list is handed to tf.data at all, so the base order itself isn't
    class-grouped, is the fix (not relying on a buffer to overcome a
    massively-grouped input order it was never large enough to fix).
    """
    with open(SPLIT_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == split]

    tile_index = _index_tiles_by_case()
    filepaths, labels = [], []
    for r in rows:
        case_tiles = tile_index.get(r['case_id'], [])
        filepaths.extend(case_tiles)
        labels.extend([LABEL_TO_IDX[r['label']]] * len(case_tiles))

    paired = list(zip(filepaths, labels))
    random.Random(seed).shuffle(paired)
    filepaths, labels = zip(*paired)
    return list(filepaths), list(labels)


def _macenko_and_resize(img_uint8):
    """Runs on the numpy side via tf.py_function: normalize (falls back to
    the original tile if normalization fails, same convention as the QA
    script) then resize to IMG_SIZE. Resizing AFTER normalization (not
    before) so Macenko's OD/pixel statistics see the tile at its native
    tiling resolution, not a downsampled version."""
    norm, _ok = macenko_normalize(img_uint8.numpy())
    return norm


def _load_and_normalize(filepath, label):
    raw = tf.io.read_file(filepath)
    img = tf.io.decode_png(raw, channels=3)  # uint8, native tile size
    img = tf.py_function(func=_macenko_and_resize, inp=[img], Tout=tf.uint8)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method='bilinear')
    return img, label


def _augment(img, label):
    """Geometric-only augmentation (flips + 90-degree rotations) -- no color
    jitter, since Macenko normalization already handles color consistency
    and stacking color augmentation on top of it would fight that."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    img = tf.image.rot90(img, k)
    return img, label


def _preprocess_effnet(img, label):
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img, label


def build_dataset(split, batch_size=32, shuffle_buffer=4000, augment=None, seed=42):
    """augment=None -> auto (True for 'train', False otherwise). Returns
    (dataset, n_tiles)."""
    if augment is None:
        augment = (split == 'train')

    # list_tile_paths pre-shuffles at the Python level (seeded) -- fixes the
    # class-grouped-CSV bug (see its docstring). For train, the tf.data
    # .shuffle() on top gives additional per-epoch reshuffling; for val/test
    # the pre-shuffled order is left as-is (deterministic, reproducible
    # across runs given the same seed) rather than reshuffled every call.
    filepaths, labels = list_tile_paths(split, seed=seed)
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if split == 'train':
        ds = ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_load_and_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(_preprocess_effnet, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()  # see build_dataset_from_lists' docstring (2026-08-27) -- same corrupt-tile protection
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, len(filepaths)


if __name__ == '__main__':
    for split in ['train', 'test']:
        fp, lb = list_tile_paths(split)
        n_cv = sum(1 for l in lb if l == 0)
        n_fv = sum(1 for l in lb if l == 1)
        print(f'{split}: {len(fp)} tiles (cvPTC={n_cv}, fvPTC={n_fv})')


# --- CV-fold-aware variants (Stage 9/10: confound-controlled flat 5-fold CV) ---
# Added rather than modifying list_tile_paths/build_dataset above, which
# other scripts (image_stage5, image_stage6) depend on unchanged.

CV_SPLIT_CSV = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_confound_cv_split.csv")


def list_tile_paths_cv(fold, subset, tile_index=None, seed=42, cv_split_csv=None):
    """subset='val' -> only cases in `fold`; subset='train' -> all other
    folds. tile_index: pass a pre-built _index_tiles_by_case() result to
    avoid re-scanning the ~350k-file tile directories on every call (5 folds
    x 2 subsets = 10 calls if left to scan independently)."""
    if tile_index is None:
        tile_index = _index_tiles_by_case()
    csv_path = cv_split_csv or CV_SPLIT_CSV
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if subset == 'val':
        rows = [r for r in rows if int(r['cv_fold']) == fold]
    else:
        rows = [r for r in rows if int(r['cv_fold']) != fold]

    filepaths, labels = [], []
    for r in rows:
        case_tiles = tile_index.get(r['case_id'], [])
        filepaths.extend(case_tiles)
        labels.extend([LABEL_TO_IDX[r['label']]] * len(case_tiles))

    paired = list(zip(filepaths, labels))
    random.Random(seed + fold).shuffle(paired)
    filepaths, labels = zip(*paired) if paired else ([], [])
    return list(filepaths), list(labels)


def build_dataset_from_lists(filepaths, labels, batch_size=32, shuffle_buffer=4000, augment=False, seed=42):
    """Same processing pipeline as build_dataset() (Macenko -> [augment] ->
    EfficientNet preprocessing -> batch -> prefetch), but takes an explicit
    (filepaths, labels) pair instead of a 'train'/'test' split name -- lets
    CV callers supply per-fold lists built via list_tile_paths_cv().

    BUG FOUND (2026-08-27), fixed here: a real corrupt PNG (bad IDAT
    checksum, confirmed corrupt on the USB source too -- not a copy
    artifact) crashed a live training run mid-fold with an uncaught
    DecodePng InvalidArgumentError. It was in the same case (TCGA-DJ-A3UP)
    as one of the 7 already-known-bad tiles from image_stage10b's one-time
    verify pass, meaning that pass's coverage wasn't exhaustive -- there may
    be others like it. `.ignore_errors()` makes any single bad tile
    (decode failure or otherwise) get silently dropped from the stream
    instead of crashing the whole run; losing a handful of tiles out of a
    ~230k-tile pool is negligible for both step count and class balance."""
    ds = tf.data.Dataset.from_tensor_slices((list(filepaths), list(labels)))
    if augment:
        ds = ds.shuffle(min(shuffle_buffer, max(len(filepaths), 1)), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_load_and_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(_preprocess_effnet, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
