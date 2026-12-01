#!/usr/bin/env bash
# Prepare the rerun of every OEDB-dependent result with a new OEDB release.
#
#   bash scripts/prepare_oedb_rerun.sh 2026-11-03
#
# 1. backs up the OEDB-derived data files and every OEDB-dependent result folder,
# 2. rebuilds the OEDB quality-control flags, the overlap table and unified_md.csv from the new
#    release (the in-house fold file, including fold_carbonates, is kept unchanged),
# 3. writes the job list that reruns every OEDB-dependent run with its original arguments.
# The OEDB predictor, the rerun jobs and the Raman analysis are then submitted with SLURM
# (commands printed at the end).
set -euo pipefail

REL=${1:?usage: prepare_oedb_rerun.sh <release, e.g. 2026-11-03>}
MD=oedb-electrolytes-v${REL}.csv
RAMAN=oedb-experimental-v${REL}.csv
for f in "data/$MD" "data/$RAMAN" data/solvent_db_1_clean.csv data/folds_inhouse.csv; do
  [[ -f $f ]] || { echo "missing: $f" >&2; exit 1; }
done

OLD=oedb_v2026-05-11
echo "== 1. backup of the previous OEDB-derived files and results"
mkdir -p "backup_${OLD}/data"
for f in oedb_qc.csv overlap_comparison.csv unified_md.csv; do
  [[ -f data/$f && ! -f backup_${OLD}/data/$f ]] && cp "data/$f" "backup_${OLD}/data/"
done
[[ -d data/oedb_features && ! -d backup_${OLD}/data/oedb_features ]] && cp -r data/oedb_features "backup_${OLD}/data/"
[[ -d results/raman && ! -d backup_${OLD}/results/raman ]] && mkdir -p "backup_${OLD}/results" && cp -r results/raman "backup_${OLD}/results/"
python scripts/rerun_oedb_dependent.py --results results --backup "backup_${OLD}/results"
cp data/folds_inhouse.csv "backup_${OLD}/data/folds_inhouse.csv"

echo "== 2. QC flags, overlap table and unified table from ${MD}"
python scripts/compare_oedb.py --base data --oedb "$MD" --qc-only      # QC flags first
python scripts/build_unified_and_folds.py --base data --oedb "$MD"       # unified table (needs the flags)
python scripts/compare_oedb.py --base data --oedb "$MD"                  # overlap table (needs the unified table)
cmp -s data/folds_inhouse.csv "backup_${OLD}/data/folds_inhouse.csv" && echo "fold file unchanged" \
  || { echo "fold file changed: restore it from backup_${OLD}/data and stop" >&2; exit 1; }
python - "$MD" << 'PY'
import sys
import pandas as pd
md = sys.argv[1]
q = pd.read_csv("data/oedb_qc.csv"); o = pd.read_csv(f"data/{md}")
flag = set(q.loc[q.qc_flag, "ID"].astype(str)); li = o[o.Cation == "Li"]
kept = li[~li.ID.astype(str).isin(flag)]
print(f"OEDB rows {len(o)}, flagged {len(flag)}; Li rows {len(li)}, flagged Li {len(li) - len(kept)}, "
      f"Li kept {len(kept)}, Li solvents kept {kept['Solvent SMILES'].nunique()}")
PY

echo "== 3. job list for the rerun"
python scripts/rerun_oedb_dependent.py --results results --jobs scripts/slurm/jobs_oedb_rerun.txt
N=$(grep -cv '^\s*\(#\|$\)' scripts/slurm/jobs_oedb_rerun.txt)

cat << EOF

Next, submit (GPU; the predictor first, the reruns and the Raman analysis after it):
  P=\$(sbatch --parsable -p gpupart --gres=gpu:a100:1 scripts/slurm/gpu_job.sbatch bash scripts/run_oedb_features.sh predictor)
  sbatch -p gpupart --gres=gpu:a100:1 --dependency=afterok:\$P --array=1-${N}%8 scripts/slurm/array_job.sbatch scripts/slurm/jobs_oedb_rerun.txt
  sbatch -p gpupart --gres=gpu:a100:1 --dependency=afterok:\$P scripts/slurm/gpu_job.sbatch \\
    elecgnn raman --raman data/${RAMAN} --md data/${MD} --unified data/unified_md.csv --predict --out results/raman

When all jobs have finished:
  python scripts/external_ce_bootstrap.py --results results --out results/lce_ext13/bootstrap.csv
  sbatch -p amdpart scripts/slurm/cpu_job.sbatch python scripts/make_figures.py --results results --data data \
    --out figures --schematic figures/Figure1a.png --oedb-raman ${RAMAN}
EOF
