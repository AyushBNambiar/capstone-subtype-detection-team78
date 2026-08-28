"""
Stage 10b: one-off diagnostic -- verify every tile file in the 76-case
confound-controlled pool actually decodes as a valid image, after
image_stage10_confound_cv_train.py crashed on a real DecodePng error
("Unknown image file format") partway through fold 0 epoch 3
(2026-08-24). TF's batched pipeline error didn't surface which file caused
it, so this finds it directly with PIL.Image.verify() (fast, catches
truncation/corruption without a full decode) in a multiprocessing pool.
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_stage4_data_loader import _index_tiles_by_case

CV_SPLIT_CSV = "/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets/image_branch_confound_cv_split_v2.csv"


def check_one(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return None
    except Exception as e:
        size = os.path.getsize(path) if os.path.exists(path) else -1
        header = b''
        try:
            with open(path, 'rb') as f:
                header = f.read(16)
        except Exception:
            pass
        return (path, size, header.hex(), repr(e))


if __name__ == '__main__':
    with open(CV_SPLIT_CSV) as f:
        pool_case_ids = set(r['case_id'] for r in csv.DictReader(f))
    print(f'Pool: {len(pool_case_ids)} cases', flush=True)

    tile_index = _index_tiles_by_case()
    all_files = []
    for cid in pool_case_ids:
        all_files.extend(tile_index.get(cid, []))
    print(f'Total tile files to verify: {len(all_files)}', flush=True)

    t0 = time.time()
    bad = []
    with Pool(processes=20) as p:
        for i, result in enumerate(p.imap_unordered(check_one, all_files, chunksize=200)):
            if result is not None:
                bad.append(result)
                print(f'BAD FILE: {result}', flush=True)
            if (i + 1) % 50000 == 0:
                print(f'  checked {i+1}/{len(all_files)} ({time.time()-t0:.1f}s elapsed)', flush=True)

    print(f'\nDone in {time.time()-t0:.1f}s. Bad files found: {len(bad)}')
    for b in bad:
        print(' ', b)
    print('IMAGE_STAGE10B_VERIFY_COMPLETE.')
