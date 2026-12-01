#!/usr/bin/env bash
# Check the public release the way a reader would: fresh clone, environment, tests, one short
# training run and a paired comparison with a result folder of the paper (SI Section 10).
#
#   bash check_release.sh --results /path/to/results            # creates a fresh conda environment
#   bash check_release.sh --results /path/to/results --env /path/to/existing/env
#
# --results is the results/ folder of the Zenodo data deposit (or of the working copy).
set -euo pipefail

REPO=https://github.com/minhee2043/elecgnn
RESULTS=""; ENV_PATH=""; WORK=${TMPDIR:-/tmp}/elecgnn_release_check
# the fresh environment lives OUTSIDE the clone, so that linting the clone does not lint the environment
FRESH_ENV=${TMPDIR:-/tmp}/elecgnn_release_env
while [[ $# -gt 0 ]]; do
  case $1 in
    --results) RESULTS=$(readlink -f "$2"); shift 2 ;;
    --env) ENV_PATH=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
[[ -n $RESULTS && -d $RESULTS/ether_seeds/gat_none ]] || { echo "--results must contain ether_seeds/gat_none" >&2; exit 1; }
ok() { echo "  [ok] $*"; }; fail() { echo "  [FAIL] $*"; FAILED=1; }; FAILED=0

echo "== 1. fresh clone"
rm -rf "$WORK" && git clone -q "$REPO" "$WORK" && cd "$WORK" && ok "cloned $(git log -1 --format='%h %s')"

echo "== 2. files that the paper says are in the repository"
for f in environment.yml pyproject.toml README.md CITATION.cff LICENSE data/solvent_db_1_clean.csv \
         data/solvent_db_changelog.csv data/folds_inhouse.csv data/unified_md.csv data/LCE_test13.csv; do
  [[ -f $f ]] && ok "$f" || fail "$f missing"
done
python - << 'PY' && ok "fold columns" || fail "fold columns"
import pandas as pd
cols = set(pd.read_csv("data/folds_inhouse.csv", nrows=1).columns)
need = {"fold_random_s0", "fold_random_s1", "fold_random_s2", "fold_solvent", "fold_class", "fold_ethers", "fold_carbonates"}
missing = need - cols
assert not missing, f"missing fold columns: {sorted(missing)}"
PY

echo "== 3. environment"
if [[ -z $ENV_PATH ]]; then
  ENV_PATH=$FRESH_ENV; rm -rf "$ENV_PATH"
  conda env create -q -p "$ENV_PATH" -f environment.yml && ok "environment created from environment.yml" || fail "conda env create"
else
  conda run -p "$ENV_PATH" pip install -q -e ".[dev,figures,baselines]" && ok "package installed into $ENV_PATH"
fi
RUN="conda run --no-capture-output -p $ENV_PATH"

echo "== 4. lint and tests"
$RUN ruff check . > "$WORK/ruff.log" 2>&1 && ok "ruff check" || { fail "ruff check"; tail -n 15 "$WORK/ruff.log"; }
$RUN pytest -q 2>&1 | tail -1 | grep -q "passed" && ok "pytest: $($RUN pytest -q 2>&1 | tail -1)" || fail "pytest"

echo "== 5. one short training run on the shared folds (SI Section 10 command, 2 seeds, 50 epochs)"
$RUN elecgnn train --task ioncon --data data/unified_md.csv --split file \
  --folds-file data/folds_inhouse.csv --fold-col fold_ethers --test-folds 0 \
  --seeds 0 1 --model gat --epochs 50 --out "$WORK/check_run" >/dev/null 2>&1 \
  && [[ -f $WORK/check_run/fold_metrics.csv ]] && ok "training run written" || fail "training run"

echo "== 6. paired comparison with a result of the paper"
$RUN elecgnn compare "$WORK/check_run" "$RESULTS/ether_seeds/gat_none" --metric MAE_log10 \
  && ok "elecgnn compare" || fail "elecgnn compare"

echo
[[ $FAILED == 0 ]] && echo "RELEASE CHECK PASSED" || echo "RELEASE CHECK FAILED (see [FAIL] lines)"
