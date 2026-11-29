import numpy as np
import json
import pytest
from tools import p4e_evaluate as ev


def fixture():
    keys=np.array([(t,s) for t in range(40) for s in range(25)])
    rng=np.random.default_rng(7);y=rng.normal(size=len(keys));y[-4:]=np.nan
    scores={('gru',s):rng.normal(size=len(keys)) for s in (17,29)}
    scores.update({('b190',s):rng.normal(size=len(keys)) for s in (17,29,43)})
    return keys,y,scores


def test_full_support_seed_and_tail_fail_closed():
    keys,y,scores=fixture();out=ev.daily(keys,y,scores,40)
    assert out['scheduled']==40 and len(out['correlation'])==40
    assert out['mature_counts'][-1]==21
    scores.pop(('gru',29))
    with pytest.raises(ValueError,match='seed'):ev.daily(keys,y,scores,40)
    keys,y,scores=fixture();scores['gru',29]=scores['gru',29][:-1]
    with pytest.raises(ValueError,match='support'):ev.daily(keys,y,scores,40)
    keys,y,scores=fixture();keys[-1]=keys[-2]
    with pytest.raises(ValueError,match='keys'):ev.daily(keys,y,scores,40)


def test_rank_seed_then_rerank_models_after_maturity():
    keys,y,scores=fixture();out=ev.daily(keys,y,scores,40)
    from scipy.stats import rankdata
    ix=np.flatnonzero((keys[:,0]==39)&np.isfinite(y))
    def model(name,seeds):
        return rankdata(np.mean([rankdata(scores[name,s][ix])/len(ix) for s in seeds],axis=0))/len(ix)
    a=model('gru',(17,29));b=model('b190',(17,29,43))
    assert out['ensemble'][-1]==pytest.approx(ev._spearman((a+b)/2,y[ix]))
    assert out['correlation'][-1]==pytest.approx(ev._spearman(a,b))


def test_bootstrap_centered_p_holm_and_sparse_axis():
    x=np.linspace(-.02,.06,80);x[15:20]=np.nan
    result=ev.bootstrap(np.column_stack([x,x*.5]))
    rng=np.random.default_rng(17);means=[]
    for _ in range(1000):
        pick=((rng.integers(0,80,4)[:,None]+np.arange(20))%80).ravel()[:80]
        means.append(np.nanmean(x[pick]))
    mean=np.nanmean(x);p=(1+np.count_nonzero(np.abs(np.array(means)-mean)>=abs(mean)-1e-15))/1001
    assert result['raw_p'][0]==p
    assert result['ci'][0]==pytest.approx(np.percentile(means,[2.5,97.5]))
    assert ev.holm([.03,.04])==pytest.approx([.06,.06])
    assert ev.holm([.001,.04])==pytest.approx([.002,.04])
    assert result['valid_days']==[75,75]
    with pytest.raises(ValueError,match='paired'):ev.bootstrap(np.full((40,2),np.nan))


def test_two_periods_annual_coverage_and_no_result_selection():
    days=np.array([f'{y}-01-{d:02d}' for y in range(2015,2027) for d in (2,3,4,5)],dtype='datetime64[D]')
    rng=np.random.default_rng(8);keys=np.array([(t,s) for t in range(len(days)) for s in range(25)])
    y=rng.normal(size=len(keys));y[-8:]=np.nan
    scores={('gru',s):rng.normal(size=len(keys)) for s in (17,29)}
    scores.update({('b190',s):rng.normal(size=len(keys)) for s in (17,29,43)})
    result=ev.summary(ev.daily(keys,y,scores,len(days)),days)
    assert set(result['periods'])=={'2015-2020','2021-2026'} and len(result['annual'])==12
    assert result['annual']['2026']['valid_days']==3
    assert result['annual']['2026']['reasons']['FEWER_THAN_20_MATURE']==1
    assert result['annual']['2026']['immature_rows']==8
    assert not result['independent_confirmation']
    for period in result['periods'].values():
        assert len(period['comparison']['holm_adjusted_p'])==2
        assert period['coverage']==1.


def test_original_baseline_seal_rejects_missing_jobs(tmp_path,monkeypatch):
    from tools import p4e
    path=tmp_path/'seal.json';path.write_text(json.dumps(dict(status='COMPLETE_HISTORICAL_ONLY',job_manifests=[])))
    monkeypatch.setattr(p4e,'BASELINE_SEAL',path)
    monkeypatch.setattr(p4e,'BASELINE_SEAL_SHA',ev.digest(path)['sha256'])
    with pytest.raises(ValueError,match='seal'):ev.baseline_seal()


def test_on_disk_24_fits_and_original_b190_scores_synthetic_only(tmp_path,monkeypatch):
    """Exercise the reader, not just formulas. All score bytes are synthetic."""
    from tools import p4e,p4e_train,step3,step3_runner
    matrix=tmp_path/'matrix';matrix.mkdir();parent_root=tmp_path/'parent';parent_root.mkdir()
    run=tmp_path/'run';run.mkdir();calendar=np.array([f'{y}-01-{d:02d}' for y in range(2015,2027) for d in (2,3,4,5)],dtype='datetime64[D]')
    np.save(matrix/'calendar.npy',calendar);np.save(matrix/'dates.npy',np.repeat(calendar,25));np.save(matrix/'ends.npy',np.arange(25,len(calendar)*25+1,25))
    parent=dict(files={},jobs={});seals={};rng=np.random.default_rng(31)
    for year in range(2015,2027):
        start=(year-2015)*4;keys=np.array([(t,s) for t in range(start,start+4) for s in range(25)])
        labels=rng.normal(size=len(keys))
        for role,array in [('keys',keys),('eval_labels',labels)]:
            path=parent_root/f'{role}_{year}.npy';np.save(path,array);parent['files'][f'{role}_{year}']=dict(path=str(path))
        for seed in (17,29):
            binding=dict(matrix_identity='fixture',contract_sha256=p4e.contract()['contract_sha256'],year=year,seed=seed,mode='FORMAL')
            import io
            payloads={name:b'synthetic' for name in ('BEST.pt','metrics.json','telemetry.json','environment.json')}
            for name,array in [('keys.npy',keys),('labels.npy',labels),('scores.npy',rng.normal(size=len(keys)))]:
                stream=io.BytesIO();np.save(stream,array);payloads[name]=stream.getvalue()
            p4e_train.publish_result(run/f'{year}-{seed}',binding,payloads)
        for seed in (17,29,43):
            name=step3.job_id(year,seed,'B');job=parent_root/'fits'/name;job.mkdir(parents=True)
            request=dict(input_identity=p4e.PARENT_SHA,**{k:'fixture' for k in ('sample_sha256','target_sha256','keys_sha256','fit_sha256','eval_sha256')})
            parent['jobs'][name]=request.copy();np.save(job/'keys.npy',keys);np.save(job/'prediction.npy',rng.normal(size=len(keys)))
            (job/'manifest.json').write_text(json.dumps(dict(request=request)))
            seals[name]=dict(request=request,sha256=ev.digest(job/'manifest.json')['sha256'])
    done=dict(matrix_identity='fixture',contract_sha256=p4e.contract()['contract_sha256'],fit_count=24,
        fits={f"{j['year']}-{j['seed']}":ev.digest(run/f"{j['year']}-{j['seed']}"/'completed.json') for j in p4e.queue()})
    (run/'completed.json').write_text(json.dumps(done))
    monkeypatch.setattr(p4e,'PARENT',parent_root/'bundle.json')
    monkeypatch.setattr(p4e,'parent_manifest',lambda:parent)
    monkeypatch.setattr(p4e,'validate_matrix',lambda _:dict(identity='fixture'))
    monkeypatch.setattr(ev,'baseline_seal',lambda:seals)
    monkeypatch.setattr(step3_runner,'resume',lambda *args:True)
    def output(path):
        path.mkdir();return path
    monkeypatch.setattr(p4e,'private_dir',output)
    report=ev.evaluate(run,matrix,tmp_path/'evaluation')
    assert len(report['periods'])==2 and (tmp_path/'evaluation/manifest.json').exists()
    # A missing fit must fail before evaluation, rather than shrink the family.
    (run/'2015-29/completed.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):ev.evaluate(run,matrix,tmp_path/'never-written')
    assert not (tmp_path/'never-written').exists()


def test_rehearsal_admission_no_research_metrics():
    from tools.p4e_evaluate import rehearsal_support
    keys=np.array([[1,0],[1,1]],dtype='int64');labels=np.array([.1,np.nan]);scores=np.array([2.,3.])
    r=rehearsal_support(keys,labels,scores,keys,labels)
    assert r['rows']==2 and r['mature_rows']==1 and not r['research_metrics_computed']
    with pytest.raises(ValueError,match='support'):rehearsal_support(keys,labels,scores,keys+1,labels)
