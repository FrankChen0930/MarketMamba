"""F3 bounded reference-line contracts; fixtures confer no trading authority."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools import live_reference_features as features


def sources():
    days = pd.bdate_range('2026-11-23', periods=5)
    frames = {}
    for name in features.DAILY_SOURCES:
        f = pd.DataFrame({'Date': days})
        for c in features.DAILY_PAYLOADS[name]:
            f[c] = np.arange(5) + 100.
        frames[name] = f
    frames['holdings'] = pd.DataFrame({'Week': days[:1], 'stock_id': ['1101'], 'Retail_Hold_Ratio': [30.]})
    frames['macro']['CNN_FearGreed'] = 40.
    frames['macro']['TW_Biz_Signal'] = 23.
    frames['macro']['FED_Rate'] = 4.
    return days, frames


def test_us_holiday_uses_original_helper_then_lagus():
    days, frames = sources()
    frames['macro'].loc[3:, ['SPX','VIX','TNX','Gold','Oil','USD_TWD']] = np.nan
    report = features.source_gate(frames, days[-1], calendar=days)
    assert report['reasons'] == []
    assert report['lagus_source_session'] == '2026-11-26'
    from marketmamba.data.feature_engineer import _merge_macro
    oracle = _merge_macro(pd.DataFrame({'Date': days}), frames['macro'])
    for c in features.LAG_US:
        assert np.float32(report['lagus_values'][c]).tobytes() == np.float32(oracle[c].iloc[-2]).tobytes()


def test_weekly_ffill_not_daily_publication_and_missing_still_blocks():
    days, frames = sources()
    assert features.source_gate(frames, days[-1], calendar=days)['reasons'] == []
    frames['holdings']['Retail_Hold_Ratio'] = np.nan
    assert 'holdings:NO_FFILL_OBSERVATION' in features.source_gate(frames, days[-1], calendar=days)['reasons']
    frames['margin'] = frames['margin'].iloc[:-1]
    assert 'margin:MISSING_T' in features.source_gate(frames, days[-1], calendar=days)['reasons']


def test_nonfinite_lagged_macro_is_blocked_and_serializable():
    days,frames=sources()
    frames['macro'].loc[2,'SPX']=0.
    gate=features.source_gate(frames,days[-1],calendar=days)
    assert 'macro:NONFINITE_AFTER_HELPER_LAGUS' in gate['reasons']
    assert gate['lagus_values']['SPX_Return'] is None
    json.dumps(gate,allow_nan=False)


def test_backfill_idempotence_and_blocked_stops_cursor(tmp_path):
    from tools.live_reference import run_days
    days = ['2026-11-23','2026-11-24','2026-11-25']
    seen = []
    def produce(day):
        seen.append(day)
        return {'status': 'BLOCKED' if day == days[1] else 'OK', 'rows': []}
    run_days(tmp_path, days, produce)
    assert seen == days[:2]
    assert json.loads((tmp_path/'state.json').read_text())['last_success'] == days[0]
    seen.clear()
    run_days(tmp_path, days, lambda day: seen.append(day) or {'status':'OK','rows':[]})
    assert seen == days[1:]
    run_days(tmp_path, days, lambda _: pytest.fail('duplicate'))


def test_atomic_interruption_does_not_advance_state(tmp_path, monkeypatch):
    from tools import live_reference as live
    original = live.os.replace
    def fail(src, dst):
        if Path(dst).name == '2026-11-23':
            raise OSError('interrupted')
        return original(src, dst)
    monkeypatch.setattr(live.os, 'replace', fail)
    with pytest.raises(OSError, match='interrupted'):
        live.run_days(tmp_path, ['2026-11-23'], lambda _: {'status':'OK','rows':[]})
    assert not (tmp_path/'state.json').exists()
    assert not (tmp_path/'daily/2026-11-23').exists()
    monkeypatch.setattr(live.os, 'replace', original)
    live.run_days(tmp_path, ['2026-11-23'], lambda _: {'status':'OK','rows':[]})
    assert (tmp_path/'daily/2026-11-23/result.json').exists()


def test_late_uses_explicit_next_session_and_taipei():
    from tools.live_reference import is_late
    assert not is_late('2026-11-27T23:59:00+08:00', '2026-11-30')
    assert not is_late('2026-11-30T00:59:59+00:00', '2026-11-30')
    assert is_late('2026-11-30T01:00:00+00:00', '2026-11-30')
    with pytest.raises(ValueError):
        is_late('2026-11-30T08:00:00', '2026-11-30')


def test_public_allowlist_and_deterministic_ties():
    from tools.live_reference import rank_scores, public_projection
    scores = rank_scores(['2330','1101'], np.ones((2,3)))
    assert scores.stock_id.tolist() == ['1101','2330']
    payload = {'date':'2026-11-27','status':'OK','model_id':'fixture','generated_at':'2026-11-28T00:00:00+08:00','late':False,
               'rows':[{'stock_id':'1101','name':'台泥','rank':1,'percentile':1.,'tradable':False,
                        'monthly_yoy':1.,'TEJ':'private','score':.9,'features':[1.]}]}
    row = public_projection(payload)['rows'][0]
    assert set(row) == {'date','stock_id','name','rank','percentile','tradable','model_id','generated_at','late','data_gaps'}
    assert 'score' not in json.dumps(row) and 'TEJ' not in json.dumps(row)


@pytest.mark.parametrize('failed_name',['latest.json','state.json'])
def test_public_or_cursor_interruption_recovers_private_day(tmp_path, monkeypatch, failed_name):
    from tools import live_reference as live
    original=live.os.replace
    def fail(src,dst):
        if Path(dst).name==failed_name:raise OSError('interrupted')
        return original(src,dst)
    monkeypatch.setattr(live.os,'replace',fail)
    with pytest.raises(OSError):
        live.run_days(tmp_path,['2026-11-23'],lambda _: {'status':'OK','rows':[]})
    assert (tmp_path/'daily/2026-11-23/result.json').exists()
    assert not (tmp_path/'state.json').exists()
    monkeypatch.setattr(live.os,'replace',original)
    live.run_days(tmp_path,['2026-11-23'],lambda _: pytest.fail('must recover committed private day'))
    assert json.loads((tmp_path/'state.json').read_text())['last_success']=='2026-11-23'


def test_approved_proxy_uses_adjusted_close_and_volume():
    from tools.live_reference import tradability
    days=pd.bdate_range('2026-10-01',periods=21)
    prices=pd.DataFrame({'Date':days,'stock_id':'1101','Close':100.,'Volume':1_000_000.})
    assert tradability(prices,days[-1],['1101'])['1101'][0] is True
    prices['Trading_money']=20_000_000.
    assert tradability(prices,days[-1],['1101'])['1101'][0] is True
    prices.loc[20,'Trading_money']=9_000_000.
    assert tradability(prices,days[-1],['1101'])['1101'][0] is True
    prices.loc[20,'Close']=9.
    assert tradability(prices,days[-1],['1101'])['1101'][0] is False


def test_training_rank_and_maturity_boundary():
    from tools.step3 import h20_labels, sample_training
    valid=np.ones((45,2),bool);prices=np.arange(90).reshape(45,2)+10.
    y=h20_labels(prices,prices+1.,valid)
    assert np.isfinite(y[:25]).all() and np.isnan(y[25:]).all()
    assert y[24,0]==(prices[44,0]+1.)/prices[25,0]-1
    rows,target=sample_training(np.arange(4),np.array([4.,4.,2.,8.]),np.array([0,0,1,1]),17)
    np.testing.assert_array_equal(target,np.array([0.,0.,-.25,.25],np.float32))


def test_model_group_cannot_choose_seed_or_mix_recipe():
    from tools.live_reference import validate_model_group
    from tools.step3 import PARAMS
    group=[dict(seed=s,params={**PARAMS,'random_state':s},feature_order=['x'],cutoff='2026-10-30',
                matrix_manifest={'sha256':'matrix'},source_data={'sha256':'data'}) for s in (17,29,43)]
    validate_model_group(group,['x'])
    with pytest.raises(ValueError,match='seeds'):
        validate_model_group([group[0]]*3,['x'])
    group[-1]['params']['learning_rate']=.1
    with pytest.raises(ValueError,match='recipe'):
        validate_model_group(group,['x'])


def test_feature_failure_is_blocked_and_orphan_stage_is_not_complete(tmp_path):
    from tools.live_reference import reference_payload,run_days
    class Broken:
        model_id='fixture'
        def __call__(self,_):raise ValueError('missing source')
    stage=tmp_path/'daily/.2026-11-23.orphan';stage.mkdir(parents=True)
    (stage/'result.json').write_text('{partial')
    payload=reference_payload(Broken(),'2026-11-23')
    assert payload['status']=='BLOCKED' and payload['rows']==[] and payload['late'] is None
    run_days(tmp_path,['2026-11-23'],lambda _:payload)
    assert not (tmp_path/'state.json').exists()
    run_days(tmp_path,['2026-11-23'],lambda _: {'status':'OK','rows':[]})
    assert json.loads((tmp_path/'state.json').read_text())['last_success']=='2026-11-23'


def test_complete_matrix_is_verified_without_overwriting_history(tmp_path):
    from tools import live_reference_train as train
    source=tmp_path/'sources.json';source.write_text('{}')
    data=tmp_path/'B190.npy';np.save(data,np.ones((1,190),np.float32))
    marker=tmp_path/'matrix_complete.json'
    marker.write_text(json.dumps({'status':'COMPLETE','shape':[1,190],'sources':train.identity(source),'files':[train.identity(data)]}))
    original=marker.read_bytes();train.matrix(tmp_path)
    assert marker.read_bytes()==original
    data.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='identity'):
        train.matrix(tmp_path)


def test_cli_completed_date_does_not_refresh_changed_sources(tmp_path,monkeypatch,capsys):
    from tools import live_reference as live
    live.run_days(tmp_path,['2026-11-23'],lambda _: {'status':'OK','rows':[]})
    (tmp_path/'reference_model.json').write_text('{}')
    monkeypatch.setattr(live,'current_matrix',lambda *_:pytest.fail('completed date must not rebuild features'))
    monkeypatch.setattr(sys,'argv',['live_reference','run','--root',str(tmp_path),'--as-of','2026-11-23'])
    live.main()
    assert json.loads(capsys.readouterr().out)['count']==0


def test_zero_support_cannot_pass_and_blocked_profile_writes_no_scores(tmp_path,monkeypatch):
    from tools import live_reference as live
    from tools.live_reference_train import finite_prediction_support
    assert not finite_prediction_support(np.empty((0,3)))
    np.save(tmp_path/'raw_calendar.npy',pd.to_datetime(['2026-11-23']).to_numpy())
    (tmp_path/'reference_model.json').write_text(json.dumps({'engineering_validation':'BLOCKED','matrix_dir':str(tmp_path),
        'model_ids':['s17','s29','s43'],'blockers':['NO_W60_ELIGIBLE_ROWS']}))
    monkeypatch.setattr(sys,'argv',['live_reference','run','--root',str(tmp_path),'--as-of','2026-11-23'])
    with pytest.raises(SystemExit) as error:live.main()
    assert error.value.code==2
    payload=json.loads((tmp_path/'daily/2026-11-23/result.json').read_text())
    assert payload['status']=='BLOCKED' and payload['rows']==[]
    assert not (tmp_path/'state.json').exists() and not (tmp_path/'public/latest.json').exists()
