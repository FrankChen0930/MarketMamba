#!/usr/bin/env bash
# CPU-only local chain. No scheduler registration or data acquisition.
set -uo pipefail
checkout=${LIVE_REFERENCE_CHECKOUT:-/home/frank/projects/MarketMamba}
python=${LIVE_REFERENCE_PYTHON:-/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python}
root=${LIVE_REFERENCE_ROOT:-/home/frank/projects/MarketMamba/.artifacts/live-reference/current}
log=${LIVE_REFERENCE_LOG:-/home/frank/projects/MarketMamba/.artifacts/live-reference/nightly.log}
lock=${LIVE_REFERENCE_LOCK:-/home/frank/projects/MarketMamba/.artifacts/live-reference/.nightly.lock}
prices=${LIVE_REFERENCE_PRICES:-/home/frank/projects/MarketMamba/Data/processed_v6/prices_raw.parquet}
worktree=${LIVE_REFERENCE_WORKTREE:-/home/frank/projects/MarketMamba/.worktrees/live-results}
repository=${LIVE_REFERENCE_REPOSITORY:-/home/frank/projects/MarketMamba}
dry=0
flags=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1; flags+=(--dry-run) ;;
        --no-push) flags+=(--no-push) ;;
        *) echo "Unknown option: $arg" >&2; exit 64 ;;
    esac
done
mkdir -p "$(dirname "$log")" "$(dirname "$lock")" || exit 1
stamp() { date --iso-8601=seconds; }
record() { printf '%s %s\n' "$(stamp)" "$*" >> "$log"; }
exec 9>"$lock"
if ! flock -n 9; then record 'SKIP step=lock exit=75 already_running'; exit 75; fi
cd "$checkout" || exit 1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$checkout:$checkout/V6"
export MARKETMAMBA_DATA_ROOT=${MARKETMAMBA_DATA_ROOT:-/tmp/marketmamba-live-reference-runtime}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Staging on the same filesystem; failures never enter the results worktree.
mkdir -p "$root" || exit 1
stage=$(mktemp -d "$root/.nightly-stage.XXXXXX") || exit 1
trap 'rm -rf -- "$stage"' EXIT
step() {
    local name=$1
    shift
    record "step=$name start dry_run=$dry"
    "$@" > "$stage/$name.log" 2>&1
    local code=$?
    cat "$stage/$name.log" >> "$log"
    record "step=$name exit=$code"
    return "$code"
}
record "START checkout=$checkout root=$root data_root=$MARKETMAMBA_DATA_ROOT prices=$(realpath "$prices") dry_run=$dry"
step run "$python" -m tools.live_reference run --as-of auto --root "$root"
run_code=$?
if ((run_code != 0)); then
    # Exit 2 alone is insufficient: require CLI JSON and matching durable BLOCKED result.
    if ((run_code != 2)); then exit "$run_code"; fi
    step blocked-check "$python" -c '
import json,sys
from pathlib import Path
lines=Path(sys.argv[1]).read_text().splitlines()
r=json.loads(lines[-1]);p=Path(sys.argv[2])/"daily"/r["as_of"]/"result.json"
s=json.loads(p.read_text())
assert r["status"]==s["status"]=="BLOCKED" and s["date"]==r["as_of"]
' "$stage/run.log" "$root" || exit 2
fi
as_of=$(TZ=Asia/Taipei date +%F)
step paper "$python" -m tools.live_reference_paper --root "$root" --prices "$prices" --as-of "$as_of" || exit $?
step publish "$python" -m tools.live_reference_publish --root "$root" --out "$stage/package" || exit $?
# dry-run artifacts have a distinct namespace and never replace the shared package.
output=${LIVE_REFERENCE_PUBLISH:-/home/frank/projects/MarketMamba/.artifacts/live-reference/publish}
if ((dry)); then output=${LIVE_REFERENCE_DRY_OUTPUT:-$root/nightly-dry-run/publish}; fi
mkdir -p "$output" || exit 1
step local-package rsync -a --delete "$stage/package/" "$output/" || exit $?
step release "$python" -m tools.live_reference_publish --release-package "$stage/package" \
    --repository "$repository" --worktree "$worktree" "${flags[@]}" || exit $?
record "END exit=$run_code output=$output"
printf '%s\n' "nightly exit=$run_code log=$log output=$output"
exit "$run_code"
