#!/usr/bin/env python3
"""Isolated launcher for read-only operational code; not a production entrypoint."""
from __future__ import annotations
import ast
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import logging
import os
from pathlib import Path
import runpy
import shutil
import sys
import types

MAIN = Path("/home/frank/projects/MarketMamba")
SOURCE = Path("/mnt/d/Desktop/work/ProjectForMe/MarketMamba")
ART = MAIN / ".artifacts/datafetch-migration-20261204"
SHADOW = ART / "shadow-data"
WRITABLE = "balance_sheet cashflow daytrade dividend financials foreign_shareholding futures_institutional holdings institutional macro margin market_value options_institutional per prices revenue securities trading_status".split()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def target_date(value):
    parsed = datetime.strptime(value, "%Y-%m-%d")
    if parsed.strftime("%Y-%m-%d") != value:
        raise ValueError("target date must be YYYY-MM-DD")
    return value


def copy_baseline(src, dst, day, *, trim):
    """Always refresh; preserve Arrow schema and record both source/baseline hashes."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    entry = {"source": str(src.resolve()), "shadow": str(dst.resolve()),
             "size": src.stat().st_size, "sha256": digest(src), "copied": True}
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(dst.name + '.baseline.tmp')
    if trim:
        table = pq.read_table(src)
        dc = next((c for c in ('Date', 'date', 'Week') if c in table.column_names), None)
        if dc is None:
            raise ValueError(f"no date column: {src}")
        dates = pd.to_datetime(table[dc].to_pandas(), errors='raise')
        if dates.isna().any():
            raise ValueError(f"null baseline date: {src}")
        kept = table.filter(pa.array(dates < pd.Timestamp(day)))
        pq.write_table(kept, temporary)
        entry.update(baseline_rows=kept.num_rows, removed_rows=table.num_rows-kept.num_rows)
    else:
        shutil.copy2(src, temporary)
        if digest(temporary) != entry['sha256']:
            raise RuntimeError('copy hash mismatch')
    if digest(src) != entry['sha256']:
        raise RuntimeError('formal input changed while preparing baseline; STOP')
    temporary.replace(dst)
    entry['baseline_sha256'] = digest(dst)
    return entry


def inject_target_date(ns, fetcher, source, day):
    """Patch isolated function globals only; never alter operational source files."""
    import pandas as pd
    tree = ast.parse(source)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'check_freshness'), None)
    refs = [] if fn is None else [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
        and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'ref'
        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == '_max_date']
    if len(refs) != 1:
        raise RuntimeError('freshness reference contract changed; STOP')
    refs[0].value = ast.Name(id='_shadow_reference_date', ctx=ast.Load())
    scope = ns['check_freshness'].__globals__
    scope['_shadow_reference_date'] = pd.Timestamp(day)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<shadow-freshness>', 'exec'), scope)
    ns['check_freshness'] = scope['check_freshness']
    original = fetcher.run_daily_update
    def fetch_for_date(*args, **kwargs):
        if args or ('target_date' in kwargs and kwargs['target_date'] != day):
            raise RuntimeError('conflicting shadow target date; STOP')
        return original(target_date=day, **{k:v for k,v in kwargs.items() if k != 'target_date'})
    fetcher.run_daily_update = fetch_for_date


def guard(event, args):
    paths = []
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode,str) and any(c in mode for c in "wax+")) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing: paths = [path]
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime", "os.truncate"}:
        paths = [args[0]]
    elif event in {"os.rename", "os.link", "os.symlink"}:
        paths = [args[0],args[1]]
    elif event in {"subprocess.Popen", "os.system", "os.posix_spawn"}:
        raise PermissionError("shadow forbids child processes")
    for path in paths:
        if isinstance(path,int): continue
        p = Path(os.fsdecode(path)).resolve()
        if not p.is_relative_to(SHADOW.resolve()):
            raise PermissionError(f"shadow write denied: {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target-date', type=target_date,
                    default=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d'))
    args = ap.parse_args()
    now = datetime.now(ZoneInfo("Asia/Taipei"))
    if (22,30) <= (now.hour,now.minute) < (23,0):
        raise SystemExit("STOP: 22:30–23:00 Asia/Taipei DataFetch window; rerun after 23:00")
    # No scheduler commands and no access to another WSL distro.
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try: raw = cmdline.read_bytes().replace(b"\0",b" ").decode(errors="replace")
        except (FileNotFoundError,PermissionError,ProcessLookupError): continue
        if "run_v62_daily.py" in raw and "--fetch-only" in raw and "datafetch_shadow" not in raw:
            raise SystemExit("STOP: fetch-only process observed; wait for completion")
    processed = SOURCE / "Data/processed_v6"
    SHADOW.mkdir(parents=True, exist_ok=True)
    target = SHADOW / "processed_v6"
    files = [(processed / f"{name}_raw.parquet", target / f"{name}_raw.parquet", "fetch_writable") for name in WRITABLE]
    files += [(processed / "stock_info.parquet", target / "stock_info.parquet", "readonly_universe_dependency"),
              (SOURCE / "Data/cache_v6/ticker_universe.parquet", SHADOW / "cache_v6/ticker_universe.parquet", "readonly_universe_cache")]
    if any(not src.is_file() for src,_,_ in files):
        raise SystemExit("STOP: inventory input missing")
    required = sum(src.stat().st_size for src,_,_ in files)
    if shutil.disk_usage(SHADOW).free < required * 4 + 2**30:
        raise SystemExit("STOP: insufficient headroom for shadow copy and parquet rewrites")
    inventory = []
    for src,dst,kind in files:
        entry = copy_baseline(src, dst, args.target_date, trim=kind == 'fetch_writable')
        entry['role'] = kind
        inventory.append(entry)
    stamp = now.strftime("%Y%m%dT%H%M%S%z")
    record = {"observed_at":now.isoformat(),"source_checkout":str(SOURCE),"data_realpath":str(processed.resolve()),
              "python":sys.version,"executable":sys.executable,"copy_bytes":required,"inventory":inventory,
              "target_date":args.target_date,
              "evidence_class":"SHADOW_ENGINEERING_ONLY", "status":"STARTED"}
    source_paths = [SOURCE / "V6/run_v62_daily.py",SOURCE / "V6/marketmamba/config.py"]
    source_paths += list((SOURCE / "V6/marketmamba/data").glob("*.py"))
    record["source_hashes"] = {str(p):digest(p) for p in source_paths}
    manifest = SHADOW / f"run-{stamp}.json"
    manifest.write_text(json.dumps(record,indent=2)+"\n")
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(SHADOW / "tmp"),
                      XDG_CACHE_HOME=str(SHADOW / "xdg-cache"), MPLCONFIGDIR=str(SHADOW / "mpl-cache"))
    for name in ["tmp","xdg-cache","mpl-cache","models","results"]:
        (SHADOW / name).mkdir(exist_ok=True)
    sys.addaudithook(guard)
    os.chdir(SOURCE)
    sys.path.insert(0,str(SOURCE / "V6"))
    # Config has no supported path override. Replace only path assignments before
    # executing its directory-creation loop, retaining original token loading.
    config_path = SOURCE / "V6/marketmamba/config.py"
    tree = ast.parse(config_path.read_text(),filename=str(config_path))
    paths = {"DATA_DIR":SHADOW, "PROCESSED_DIR":target,"MODELS_DIR":SHADOW/"models","RESULTS_DIR":SHADOW/"results"}
    replaced = set()
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name = node.targets[0].id
            if name in paths:
                node.value = ast.parse(f"Path({str(paths[name])!r})",mode="eval").body
                replaced.add(name)
    if replaced != set(paths): raise RuntimeError("config path contract changed; STOP")
    import marketmamba
    cfg = types.ModuleType("marketmamba.config")
    cfg.__file__ = str(config_path)
    sys.modules[cfg.__name__] = cfg
    exec(compile(ast.fix_missing_locations(tree),str(config_path),"exec"),cfg.__dict__)
    marketmamba.config = cfg
    # Redact credential values from every Python log/print without persisting secrets.
    secrets = [v for k,v in os.environ.items() if len(v)>=6 and any(x in k.upper() for x in ("TOKEN","PASSWORD","SECRET","API_KEY"))]
    class RedactedStream:
        def __init__(self, stream): self.stream = stream
        def write(self, value):
            for secret in secrets: value = value.replace(secret,"[REDACTED]")
            return self.stream.write(value)
        def flush(self): return self.stream.flush()
        def __getattr__(self, name): return getattr(self.stream,name)
    sys.stdout, sys.stderr = RedactedStream(sys.stdout), RedactedStream(sys.stderr)
    import yfinance
    yfinance.set_tz_cache_location(str(SHADOW / "yfinance-cache"))
    code = 99
    try:
        ns = runpy.run_path(str(SOURCE / "V6/run_v62_daily.py"),run_name="shadow_fetch")
        from marketmamba.data import fetcher
        inject_target_date(ns, fetcher, (SOURCE / 'V6/run_v62_daily.py').read_text(), args.target_date)
        def log_notify(title, body):
            logging.warning("[shadow notification suppressed] %s: %s",title,body)
            return False
        ns["main"].__globals__["notify"] = log_notify
        sys.argv = [str(SOURCE / "V6/run_v62_daily.py"),"--fetch-only"]
        code = ns["main"]()
        return code
    finally:
        record["exit_code"] = code
        record["finished_at"] = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()
        record["formal_data_unchanged"] = all(digest(Path(e["source"])) == e["sha256"] for e in inventory)
        record["formal_source_unchanged"] = all(digest(Path(p)) == h for p,h in record["source_hashes"].items())
        record["imported_third_party_modules"] = sorted({m.split(".")[0] for m,v in sys.modules.items() if "site-packages" in str(getattr(v,"__file__",""))})
        record["status"] = "COMPLETED" if code==0 else "FAILED"
        manifest.write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps({k:record[k] for k in ["exit_code","formal_data_unchanged","formal_source_unchanged","status"]}))


if __name__ == "__main__":
    raise SystemExit(main())
