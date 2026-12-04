#!/usr/bin/env python3
"""Isolated launcher for read-only operational code; not a production entrypoint."""
from __future__ import annotations
import ast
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
        entry = {"source":str(src.resolve()),"shadow":str(dst.resolve()),"role":kind,
                 "size":src.stat().st_size,"sha256":digest(src)}
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
            if digest(dst) != entry["sha256"]: raise RuntimeError("copy hash mismatch")
            entry["copied"] = True
        else: entry["copied"] = False
        inventory.append(entry)
    stamp = now.strftime("%Y%m%dT%H%M%S%z")
    record = {"observed_at":now.isoformat(),"source_checkout":str(SOURCE),"data_realpath":str(processed.resolve()),
              "python":sys.version,"executable":sys.executable,"copy_bytes":required,"inventory":inventory,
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
