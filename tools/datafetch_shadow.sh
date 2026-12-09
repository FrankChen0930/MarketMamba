#!/usr/bin/env bash
# Manual shadow only. No scheduler, notification, production write, or switching.
set -euo pipefail
ROOT=/home/frank/projects/MarketMamba
ART="$ROOT/.artifacts/datafetch-migration-20261204"
PY=/home/frank/.venvs/marketmamba-fetch/bin/python
TARGET_DATE=$(TZ=Asia/Taipei date +%F)
if [ "$#" -gt 0 ]; then
    if [ "$#" -ne 2 ] || [ "$1" != "--target-date" ]; then
        echo 'usage: datafetch_shadow.sh [--target-date YYYY-MM-DD]'; exit 2
    fi
    TARGET_DATE=$2
fi
# Validate before creating outputs or running the fetcher.
"$PY" -c 'import datetime,sys; d=datetime.date.fromisoformat(sys.argv[1]); assert d.isoformat()==sys.argv[1]' "$TARGET_DATE"
mkdir -p "$ART/shadow-data/logs"
exec 9>"$ART/shadow-data/manual-shadow.lock"
flock -n 9 || { echo "STOP: another shadow process holds lock"; exit 2; }
LOG="$ART/shadow-data/logs/fetch-$(date -u +%Y%m%dT%H%M%SZ).log"
set +e
PYTHONDONTWRITEBYTECODE=1 "$PY" "$ROOT/tools/datafetch_shadow_runner.py" --target-date "$TARGET_DATE" >"$LOG" 2>&1
FETCH_RC=$?
"$PY" "$ROOT/tools/datafetch_shadow_compare.py" --formal /mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6 --shadow "$ART/shadow-data/processed_v6" --target-date "$TARGET_DATE" --days 5 --output "$ART/compare-$(date -u +%Y%m%dT%H%M%SZ).json" >>"$LOG" 2>&1
COMPARE_RC=$?
printf 'fetch_exit=%s compare_exit=%s log=%s\n' "$FETCH_RC" "$COMPARE_RC" "$LOG"
if [ "$FETCH_RC" -ne 0 ]; then exit "$FETCH_RC"; fi
exit "$COMPARE_RC"
