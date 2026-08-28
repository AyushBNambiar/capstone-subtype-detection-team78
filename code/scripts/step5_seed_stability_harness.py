"""
Prerequisite A of the fine-tuning plan: a seeded, repeated-CV evaluation
harness.

Neither numpy nor TF/Keras random seeds were fixed anywhere in
step4_cnn_bottleneck_model.py (only StratifiedKFold and PCA were seeded) --
only the fold *split* was reproducible, not the Dense head's weight
init/dropout. This is why re-running the same hyperparameter sweep twice
picked two different "winning" configs (both far above baseline, but not a
fair basis for comparing configs against each other).

This script wraps step4's run_cv() in an outer loop over a fixed list of
seeds, keeping StratifiedKFold's split fixed (random_state=42 throughout) so
only training randomness varies across repeats. For a given config it
reports mean +/- std of MCC/AUC/fvPTC-recall over `n_folds x n_seeds` runs.
Every later stage in the fine-tuning plan (Stage 1a/1b/1c, Stage 3, Stage 4)
should be compared under this harness, not a single run, before being
called an improvement.
"""
import numpy as np

from step4_cnn_bottleneck_model import run_cv

SEEDS = [0, 1, 2, 3, 4]


def seeded_cv(config, seeds=SEEDS, **run_cv_kwargs):
    """Runs run_cv(**config) once per seed, returns per-(seed,fold) arrays."""
    all_mcc, all_auc, all_recall1 = [], [], []
    for seed in seeds:
        print(f'  -- seed {seed} --')
        fold_mcc, fold_auc, fold_recall1 = run_cv(
            **config, seed=seed, return_folds=True, **run_cv_kwargs)
        all_mcc.extend(fold_mcc)
        all_auc.extend(fold_auc)
        all_recall1.extend(fold_recall1)
    return np.array(all_mcc), np.array(all_auc), np.array(all_recall1)


def summarize(name, mcc, auc, recall1, n_seeds=len(SEEDS)):
    n_folds = len(mcc) // n_seeds
    n_collapsed = int(np.sum(mcc == 0.0))
    print(f'{name}: n_runs={len(mcc)} (={n_folds} folds x {n_seeds} seeds)')
    print(f'  MCC:    {mcc.mean():.4f} +/- {mcc.std():.4f}  (min={mcc.min():.4f}, max={mcc.max():.4f})')
    print(f'  AUC:    {auc.mean():.4f} +/- {auc.std():.4f}')
    print(f'  Recall: {recall1.mean():.4f} +/- {recall1.std():.4f}')
    print(f'  Runs with exact MCC=0.0 (potential collapse): {n_collapsed}/{len(mcc)}')
    return dict(name=name, mcc_mean=mcc.mean(), mcc_std=mcc.std(),
                auc_mean=auc.mean(), auc_std=auc.std(),
                recall_mean=recall1.mean(), recall_std=recall1.std(),
                n_collapsed=n_collapsed, n_runs=len(mcc))


if __name__ == '__main__':
    import sys
    import time
    import json
    import csv
    from pathlib import Path
    from config import THYROID_PATH, RESULTS_PATH

    # BUG FOUND (2026-08-28): step4_cnn_bottleneck_model's module-level
    # `embeddings`/`y` globals are the UNFILTERED (raw 485,577-probe)
    # dataset, not the filtered 394,337-probe set this harness's documented
    # baseline (MCC 0.5289+/-0.1117 -- docs/HANDOVER_PROJECT_CONTEXT.md,
    # docs/methylation_branch_ig_reduced_probeset_experiment.md) is actually
    # based on. Calling seeded_cv(baseline_config) with no override -- as
    # this block used to do -- would silently reproduce a DIFFERENT number
    # against the wrong dataset. Loading the filtered set explicitly and
    # passing it through run_cv's embeddings=/y= override, same pattern
    # step8c_compare_probesets.py already uses.
    filtered_data = np.load(Path(THYROID_PATH, 'FilteredSubtypeFinalData.npy'))
    y_filtered = filtered_data['y_subtype_train'].astype(int)
    embeddings_filtered = np.load(Path(THYROID_PATH, 'filtered_subtype_train_embeddings.npy')).astype(np.float32)
    print(f'Filtered embeddings: {embeddings_filtered.shape}, '
          f'cvPTC={int((y_filtered==0).sum())}, fvPTC={int((y_filtered==1).sum())}')

    # Optional: --seeds-subset N runs only the first N seeds (for timing
    # probes before committing to the full 5-seed run).
    seeds_to_run = SEEDS
    if '--seeds-subset' in sys.argv:
        n = int(sys.argv[sys.argv.index('--seeds-subset') + 1])
        seeds_to_run = SEEDS[:n]

    baseline_config = dict(pca_dim=50, hidden_dim=16, l2=0.01, dropout=0.3, lr=1e-3)
    print(f'=== Seeded CV baseline (FILTERED 394,337-probe set), seeds={seeds_to_run}: {baseline_config} ===')
    t0 = time.time()
    mcc, auc, recall1 = seeded_cv(baseline_config, seeds=seeds_to_run, embeddings=embeddings_filtered, y=y_filtered)
    elapsed = time.time() - t0
    summary = summarize('baseline (pca50/hid16/l2.01/do.3/lr1e-3, filtered probes)', mcc, auc, recall1, n_seeds=len(seeds_to_run))
    summary = {k: (float(v) if hasattr(v, 'item') else v) for k, v in summary.items()}
    print(f'\nElapsed: {elapsed:.1f}s for {len(seeds_to_run)} seed(s) '
          f'({elapsed/len(seeds_to_run):.1f}s/seed average)')

    print('\n=== Summary ===')
    print(summary)

    # Save output (2026-08-28) -- this script previously saved nothing;
    # every prior "5 seeds x 5 folds" number in the docs came only from
    # reading stdout at the time, not from a persisted file.
    out = dict(
        config=baseline_config,
        seeds_run=list(seeds_to_run),
        per_run_mcc=[float(v) for v in mcc], per_run_auc=[float(v) for v in auc],
        per_run_recall=[float(v) for v in recall1],
        summary=summary,
        elapsed_s=elapsed,
        recorded_reference=dict(mcc_mean=0.5289, mcc_std=0.1117, auc_mean=0.8471,
                                 auc_std=0.0434, recall_mean=0.7299, recall_std=0.1198,
                                 note='docs/HANDOVER_PROJECT_CONTEXT.md Sec.1 -- full 5-seed run'),
        run_timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
    )
    out_path = Path(RESULTS_PATH, 'step5_seed_stability_harness_result.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Saved {out_path}')

    csv_path = Path(RESULTS_PATH, 'step5_seed_stability_harness_runs.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run_idx', 'seed', 'fold', 'mcc', 'auc', 'recall'])
        for i, (m, a, r) in enumerate(zip(mcc, auc, recall1)):
            seed = seeds_to_run[i // 5]
            fold = i % 5
            w.writerow([i, seed, fold, m, a, r])
    print(f'Saved {csv_path}')
