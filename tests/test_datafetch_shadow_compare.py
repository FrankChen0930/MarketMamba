"""Synthetic parquet verification; never reads operational Data."""
import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("shadow_compare", Path(__file__).resolve().parents[1] / "tools/datafetch_shadow_compare.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def write(root, rows, name="prices_raw.parquet"):
    root.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / name, index=False)


def test_recent_keys_values_and_schema(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, {"Date": ["2026-12-01", "2026-12-02"], "stock_id": ["1", "1"], "x": [100., 2.]})
    write(b, {"Date": ["2026-12-01", "2026-12-02", "2026-12-02"], "stock_id": ["1", "1", "2"], "x": [999., 3., 4.]})
    r = m.compare_directories(a, b, days=1)["files"][0]
    assert r["formal_recent_rows"] == 1
    assert r["shadow_recent_rows"] == 2
    assert r["shadow_only_keys"] == 1
    assert r["changed_values"] == {"x": 1}
    assert r["schema_equal"]


def test_macro_null_equal_and_missing_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = {"Date": pd.to_datetime(["2026-12-02"]), "x": [float("nan")]}
    write(a, rows, "macro_raw.parquet"); write(b, rows, "macro_raw.parquet")
    write(a, rows, "missing.parquet")
    out = {x["file"]: x for x in m.compare_directories(a, b)["files"]}
    assert out["macro_raw.parquet"]["changed_values"] == {}
    assert out["macro_raw.parquet"]["key_columns"] == ["Date"]
    assert out["missing.parquet"]["status"] == "missing_shadow"


def test_duplicates_and_corrupt_fail_closed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = {"Date": ["2026-12-02"] * 2, "stock_id": ["1"] * 2, "x": [1, 2]}
    write(a, rows); write(b, rows)
    assert m.compare_directories(a, b)["files"][0]["status"] == "ambiguous_duplicate_keys"
    (b / "prices_raw.parquet").write_text("corrupt")
    assert m.compare_directories(a, b)["files"][0]["status"] == "error"


def test_invalid_days(tmp_path):
    with pytest.raises(ValueError): m.compare_directories(tmp_path, tmp_path, days=0)


def test_target_window_excludes_future_and_old_rows(tmp_path):
    a,b = tmp_path / 'a', tmp_path / 'b'
    rows = {'Date': ['2026-11-29', '2026-11-30', '2026-12-04', '2026-12-05'],
            'x': [1., 2., 3., 4.]}
    write(a, rows); write(b, rows)
    out = m.compare_directories(a, b, days=5, target_date='2026-12-04')
    result = next(r for r in out['files'] if r['file'] == 'prices_raw.parquet')
    assert result['formal_recent_rows'] == 2
    assert result['dates'] == ['2026-11-30 00:00:00', '2026-12-04 00:00:00']
    day = next(r for r in m.compare_directories(a,b,days=1,target_date='2026-12-04')['files'] if r['file']=='prices_raw.parquet')
    assert day['formal_recent_rows'] == 1


def test_weekly_and_long_form_keys(tmp_path):
    a,b = tmp_path / "a", tmp_path / "b"
    rows = {"Week": ["2026-12-01"], "stock_id": ["1"], "ratio": [0.1]}
    write(a, rows, "holdings_raw.parquet"); write(b, rows, "holdings_raw.parquet")
    rows = {"Date": ["2026-12-01"]*2, "stock_id": ["1"]*2, "type": ["EPS","Revenue"], "value": [1.,2.]}
    write(a, rows, "financials_raw.parquet"); write(b, rows, "financials_raw.parquet")
    out = m.compare_directories(a,b)
    assert all(x["status"] == "compared" for x in out["files"])
    assert all(x["changed_values"] == {} for x in out["files"])


def test_schema_and_null_keys(tmp_path):
    a,b = tmp_path / "a", tmp_path / "b"
    write(a, {"Date": ["2026-12-01"], "stock_id": ["1"], "x": [1]})
    write(b, {"Date": ["2026-12-01"], "stock_id": ["1"], "x": [1.0], "new": [2]})
    r = m.compare_directories(a,b)["files"][0]
    assert not r["schema_equal"] and r["shadow_only_columns"] == ["new"]
    write(b, {"Date": ["2026-12-01"], "stock_id": [None], "x": [1]})
    assert m.compare_directories(a,b)["files"][0]["status"] == "null_keys"


def test_shadow_write_guard(tmp_path):
    spec = importlib.util.spec_from_file_location("shadow_runner", Path(__file__).resolve().parents[1] / "tools/datafetch_shadow_runner.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    runner.SHADOW = tmp_path / "shadow"
    runner.guard("open", (str(runner.SHADOW / "out"), "w", 0))
    with pytest.raises(PermissionError): runner.guard("open", (str(tmp_path / "formal"), "w", 0))
    with pytest.raises(PermissionError): runner.guard("os.rename", (str(runner.SHADOW / "in"), str(tmp_path / "formal"), -1, -1))
    with pytest.raises(PermissionError): runner.guard("subprocess.Popen", ("bad",))
    runner.guard("open", (str(tmp_path / "formal"), "r", 0))


def test_cli_differences_are_reported_without_equality_gate(tmp_path):
    import subprocess
    import sys
    import json
    a,b = tmp_path / "a", tmp_path / "b"
    write(a, {"Date": ["2026-12-01"], "stock_id": ["1"], "x": [1.]})
    write(b, {"Date": ["2026-12-01"], "stock_id": ["1"], "x": [2.]})
    before = {p:p.read_bytes() for r in (a,b) for p in r.iterdir()}
    out = tmp_path / "report.json"
    run = subprocess.run([sys.executable,str(Path(m.__file__)),"--formal",str(a),"--shadow",str(b),"--output",str(out)],capture_output=True,text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads(out.read_text())
    assert report["files"][0]["changed_values"] == {"x":1}
    assert report["files"][0]["changed_value_examples"]["x"][0]["shadow"] == "2.0"
    assert all(p.read_bytes() == data for p,data in before.items())


def test_cli_rejects_output_inside_input_tree(tmp_path):
    import subprocess
    import sys
    a,b = tmp_path / "a", tmp_path / "b"
    a.mkdir();b.mkdir()
    out = a / "report.json"
    run = subprocess.run([sys.executable,str(Path(m.__file__)),"--formal",str(a),"--shadow",str(b),"--output",str(out)],capture_output=True,text=True)
    assert run.returncode == 2 and not out.exists()


def test_date_index_parquet_and_date_filter(tmp_path):
    a,b = tmp_path / "a", tmp_path / "b"
    a.mkdir();b.mkdir()
    frame = pd.DataFrame({"Date":pd.to_datetime(["2026-11-01","2026-12-01"]),"x":[1.,2.]}).set_index("Date")
    frame.to_parquet(a / "macro_raw.parquet");frame.to_parquet(b / "macro_raw.parquet")
    r = m.compare_directories(a,b,days=1)["files"][0]
    assert r["status"] == "compared" and r["formal_recent_rows"] == 1
    assert r["common_keys"] == 1 and r["changed_values"] == {}


def test_invalid_date_is_reported_without_coercion(tmp_path):
    a,b = tmp_path / "a", tmp_path / "b"
    rows = {"date":["2026-12-01","None"],"stock_id":["1","2"]}
    write(a,rows,"stock_info.parquet");write(b,rows,"stock_info.parquet")
    r = m.compare_directories(a,b)["files"][0]
    assert r["status"] == "error" and "ValueError" in r["error"]
