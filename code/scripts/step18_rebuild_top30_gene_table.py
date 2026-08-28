"""
Stage 18: rebuild the face-validity check's full top-30 gene table.

docs/methylation_branch_shap_ig_explainability_check.md's top-30 table was
only ever saved to /tmp/top30_gene_annotations.json (2026-08-21) -- gone
after this machine's subsequent reboots, only the top-10 (+2 extra rows)
published inline in that doc's markdown survived. This rebuilds the full
table from artifacts that DO still exist: the probe ranking CSV
(Dataset/Datasets/ig_full_92/probe_ranking_by_mean_abs_ig.csv, untouched
since 2026-08-22) and the now-downloaded Illumina 450K manifest
(Dataset/Datasets/GPL13534_HumanMethylation450_15017482_v.1.1.csv,
2026-08-28), saved properly this time -- not to /tmp.
"""
import csv
import json
from pathlib import Path

DATASETS = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Datasets")
RESULTS_DIR = Path("/media/pesu-rf/CapstoneSSD1/Capstone_Team78/Dataset/Results")
RANKING_CSV = DATASETS / "ig_full_92" / "probe_ranking_by_mean_abs_ig.csv"
MANIFEST_CSV = DATASETS / "GPL13534_HumanMethylation450_15017482_v.1.1.csv"
OUT_JSON = RESULTS_DIR / "top30_gene_annotations.json"
OUT_CSV = RESULTS_DIR / "top30_gene_annotations.csv"

# --- Load manifest: probe_id -> (gene names, region) ---
# The manifest has 7 metadata header lines before the real column header row.
print(f"Loading manifest {MANIFEST_CSV} ...")
probe_to_gene = {}
with open(MANIFEST_CSV, encoding='latin-1') as f:
    reader = csv.reader(f)
    header = None
    for row in reader:
        if row and row[0] == 'IlmnID':
            header = row
            idx_name = header.index('Name')
            idx_gene = header.index('UCSC_RefGene_Name')
            idx_group = header.index('UCSC_RefGene_Group')
            continue
        if header is None:
            continue
        if not row or not row[0].startswith('cg'):
            continue  # stop at control-probe section / trailing rows
        name = row[idx_name]
        gene = row[idx_gene] if idx_gene < len(row) else ''
        group = row[idx_group] if idx_group < len(row) else ''
        probe_to_gene[name] = (gene, group)
print(f"Loaded {len(probe_to_gene)} probe->gene mappings from manifest.")

# --- Load ranking, take top 30 real probes, map to genes ---
print(f"Loading ranking {RANKING_CSV} ...")
with open(RANKING_CSV) as f:
    rows = [r for r in csv.DictReader(f) if r['is_real_probe'] == 'True']
rows.sort(key=lambda r: -float(r['mean_abs_ig']))
top30 = rows[:30]

table = []
for rank, r in enumerate(top30, start=1):
    probe_id = r['probe_id']
    gene, region = probe_to_gene.get(probe_id, ('', ''))
    table.append(dict(
        rank=rank, probe=probe_id, mean_abs_ig=float(r['mean_abs_ig']),
        gene=gene if gene else None, region=region if region else None,
    ))

print("\n=== Full top-30 (rank, probe, gene, region, mean|IG|) ===")
for row in table:
    print(f"  {row['rank']:>2}. {row['probe']}  gene={row['gene']!s:<20} region={row['region']!s:<12} mean|IG|={row['mean_abs_ig']:.5f}")

# --- Cross-check against the doc's already-published rows (10/10 + 2 extra) ---
published = {
    1: ('cg18547371', 'SSBP4'), 2: ('cg14973055', 'DNAI2'), 4: ('cg06384607', 'TBXA2R'),
    5: ('cg08269485', 'HCCA2'), 6: ('cg15720535', 'AGPAT2'), 7: ('cg22956254', 'GDF3'),
    8: ('cg18547299', 'PODNL1'), 9: ('cg04697056', 'FAT1'), 10: ('cg18825419', 'ABI1'),
    17: ('cg17771652', 'VCAN'), 19: ('cg10587913', 'HOXC9'),
}
print("\n=== Cross-check against doc's published rows ===")
n_match = 0
for rank, (exp_probe, exp_gene) in published.items():
    got = table[rank - 1]
    probe_ok = got['probe'] == exp_probe
    gene_ok = (got['gene'] or '').split(';')[0] == exp_gene or exp_gene in (got['gene'] or '')
    ok = probe_ok and gene_ok
    n_match += ok
    print(f"  rank {rank}: expected {exp_probe}/{exp_gene}, got {got['probe']}/{got['gene']}  {'MATCH' if ok else 'MISMATCH'}")
print(f"{n_match}/{len(published)} published rows matched exactly.")

with open(OUT_JSON, 'w') as f:
    json.dump(table, f, indent=2)
print(f"\nSaved {OUT_JSON}")

with open(OUT_CSV, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['rank', 'probe', 'gene', 'region', 'mean_abs_ig'])
    w.writeheader()
    w.writerows(table)
print(f"Saved {OUT_CSV}")
