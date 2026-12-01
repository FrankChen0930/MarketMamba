"""Synthetic timing-only engineering estimates; no historical results opened."""
import json
import pytest
from tools import p4e_preflight as f


def test_gpu_estimate_uses_observed_gpu_rates_not_cpu_ratio(tmp_path,monkeypatch):
    monkeypatch.setattr(f.p4e,'private_dir',lambda p:tmp_path)
    cpu=tmp_path/'cpu';cpu.mkdir();(cpu/'timing.json').write_text(json.dumps({'mean_step_seconds':99.}))
    prior=tmp_path/'prior.json';prior.write_text(json.dumps({'fits':[{'gpu':'Tesla T4','steps':400,'mean_step_seconds':.5}]*14}))
    r=f.gpu_estimate(cpu,prior,tmp_path)
    assert r['max_training_steps']==76800
    assert r['training_compute_hours']==pytest.approx([10.6666666667]*2)
    assert r['planning_GPU_hours']==pytest.approx([13.3333333333,21.3333333333])
    assert not r['research_metrics_computed']
    prior.write_text(json.dumps({'fits':[]}))
    with pytest.raises(ValueError,match='timing support'):f.gpu_estimate(cpu,prior,tmp_path)
