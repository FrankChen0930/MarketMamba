#!/usr/bin/env python3
"""Read-only recent-date parquet comparison. Differences are observations, not acceptance."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _load(path, days, target_date=None):
    # Project only the date column first; avoid materializing years of numeric
    # history twice on the 11-GiB WSL host. Row-group filters retain exact values.
    names = pq.read_schema(path).names
    date_col = next((c for c in ("Date", "date", "Week") if c in names), None)
    if date_col is None:
        raise ValueError("no Date/date/Week column")
    date_frame = pd.read_parquet(path, columns=[date_col])
    raw_dates = date_frame[date_col] if date_col in date_frame else pd.Series(date_frame.index)
    normalized = pd.to_datetime(raw_dates, errors="raise")
    if normalized.isna().any():
        raise ValueError("null date key")
    if target_date is None:
        mask = normalized.isin(sorted(normalized.unique())[-days:])
    else:
        end = pd.Timestamp(target_date)
        mask = normalized.between(end - pd.Timedelta(days=days-1), end)
    selected = raw_dates[mask].drop_duplicates().tolist()
    frame = pd.read_parquet(path, filters=[(date_col,"in",selected)]) if selected else pd.read_parquet(path).iloc[:0]
    if "Date" not in frame and "Week" in frame:
        frame = frame.rename(columns={"Week": "Date"})
    if "Date" not in frame and "date" in frame:
        frame = frame.rename(columns={"date": "Date"})
    if "Date" not in frame and frame.index.name in ("Date", "date"):
        frame = frame.reset_index().rename(columns={"date": "Date"})
    if "Date" not in frame:
        raise ValueError("no Date/date column or named index")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    if frame["Date"].isna().any():
        raise ValueError("null date key")
    return frame


def compare_directories(formal, shadow, days=5, target_date=None):
    if days < 1:
        raise ValueError("days must be positive")
    formal, shadow = Path(formal).resolve(), Path(shadow).resolve()
    if not formal.is_dir() or not shadow.is_dir():
        raise ValueError("both input directories must exist")
    result = {"observed_at": datetime.now(timezone.utc).isoformat(), "formal": str(formal),
              "shadow": str(shadow), "latest_distinct_dates": days,
              "evidence_class": "SHADOW_ENGINEERING_ONLY", "files": []}
    names = sorted({p.name for root in (formal, shadow) for p in root.glob("*.parquet")})
    if target_date is not None:
        try:
            from tools.datafetch_shadow_runner import WRITABLE, target_date as validate_date
        except ModuleNotFoundError as exc:
            if exc.name != 'tools':
                raise
            from datafetch_shadow_runner import WRITABLE, target_date as validate_date
        validate_date(target_date)
        names = sorted(f'{name}_raw.parquet' for name in WRITABLE)
        result.update(target_date=target_date, window='inclusive_calendar_days')
    for name in names:
        a, b = formal / name, shadow / name
        r = {"file": name}
        result["files"].append(r)
        if not a.exists() or not b.exists():
            r["status"] = "missing_formal" if not a.exists() else "missing_shadow"
            continue
        try:
            sa, sb = pq.read_schema(a), pq.read_schema(b)
            r.update(schema_equal=sa.equals(sb, check_metadata=False), formal_schema=str(sa.remove_metadata()),
                     shadow_schema=str(sb.remove_metadata()), formal_total_rows=pq.read_metadata(a).num_rows,
                     shadow_total_rows=pq.read_metadata(b).num_rows)
            fa, fb = _load(a, days, target_date), _load(b, days, target_date)
            dates = sorted(set(fa.Date) | set(fb.Date))[-days:]
            fa, fb = fa[fa.Date.isin(dates)].copy(), fb[fb.Date.isin(dates)].copy()
            r.update(dates=[str(d) for d in dates], formal_recent_rows=len(fa), shadow_recent_rows=len(fb),
                     formal_daily_rows={str(k): int(v) for k,v in fa.groupby("Date").size().items()},
                     shadow_daily_rows={str(k): int(v) for k,v in fb.groupby("Date").size().items()})
            if ("stock_id" in fa) != ("stock_id" in fb):
                r["status"] = "key_schema_mismatch"
                continue
            keys = ["Date", "stock_id"] if "stock_id" in fa else ["Date"]
            # Native long-form rows need additional dimensions; do not collapse them.
            dimensions = {"financials_raw.parquet": ["type"], "balance_sheet_raw.parquet": ["type"],
                          "cashflow_raw.parquet": ["type"], "trading_status_raw.parquet": ["status", "market"],
                          "futures_institutional_raw.parquet": ["futures_id", "institutional_investors"],
                          "options_institutional_raw.parquet": ["option_id", "call_put", "institutional_investors"]}
            for col in dimensions.get(name, []):
                if col not in fa or col not in fb:
                    raise ValueError(f"missing native key dimension: {col}")
                keys.append(col)
            r["key_columns"] = keys
            if fa[keys].isna().any().any() or fb[keys].isna().any().any():
                r["status"] = "null_keys"
                continue
            if "stock_id" in keys:
                fa["stock_id"] = fa.stock_id.astype(str)
                fb["stock_id"] = fb.stock_id.astype(str)
            r["formal_duplicate_rows"] = int(fa.duplicated(keys, keep=False).sum())
            r["shadow_duplicate_rows"] = int(fb.duplicated(keys, keep=False).sum())
            if r["formal_duplicate_rows"] or r["shadow_duplicate_rows"]:
                r["status"] = "ambiguous_duplicate_keys"
                continue
            fa, fb = fa.set_index(keys), fb.set_index(keys)
            common = fa.index.intersection(fb.index)
            r.update(formal_only_keys=len(fa.index.difference(fb.index)),
                     shadow_only_keys=len(fb.index.difference(fa.index)), common_keys=len(common), changed_values={})
            r["formal_only_key_examples"] = [str(k) for k in fa.index.difference(fb.index)[:5]]
            r["shadow_only_key_examples"] = [str(k) for k in fb.index.difference(fa.index)[:5]]
            r["changed_value_examples"] = {}
            r["formal_only_columns"] = sorted(set(fa.columns)-set(fb.columns))
            r["shadow_only_columns"] = sorted(set(fb.columns)-set(fa.columns))
            max_abs = {}
            for col in sorted(set(fa.columns) & set(fb.columns)):
                x, y = fa.loc[common, col], fb.loc[common, col]
                equal = (x.eq(y) | (x.isna() & y.isna())).fillna(False)
                count = int((~equal).sum())
                if count:
                    r["changed_values"][col] = count
                    changed_keys = equal.index[~equal][:5]
                    r["changed_value_examples"][col] = [{"key":str(k), "formal":str(x.loc[k]), "shadow":str(y.loc[k])} for k in changed_keys]
                    if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                        delta = (x.astype(float)-y.astype(float)).abs().replace([np.inf,-np.inf], np.nan).dropna()
                        max_abs[col] = float(delta.max()) if len(delta) else None
            r["numeric_max_abs_delta"] = max_abs
            r["status"] = "compared"
        except Exception as exc:
            r.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--formal", required=True, type=Path)
    ap.add_argument("--shadow", required=True, type=Path)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--target-date")
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    # Never write the report into either input tree.
    dest = a.output.resolve()
    if any(dest.is_relative_to(p.resolve()) for p in (a.formal,a.shadow)):
        ap.error("output must be outside both parquet input directories")
    r = compare_directories(a.formal,a.shadow,a.days,a.target_date)
    dest.write_text(json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    statuses = {s:sum(x["status"]==s for x in r["files"]) for s in sorted({x["status"] for x in r["files"]})}
    print(json.dumps({"output":str(dest),"files":len(r["files"]),"statuses":statuses},ensure_ascii=False))
    return int(any(x["status"] in {"error","key_schema_mismatch","null_keys","ambiguous_duplicate_keys"} for x in r["files"]))


if __name__ == "__main__":
    raise SystemExit(main())
