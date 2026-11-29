import datetime as dt
import json

from tools import live_reference_notify as n

TPE = n.TAIPEI


class Cal:
    closures = {'2026-12-25'}

    def is_session(self, day):
        d = dt.date.fromisoformat(str(day)[:10])
        return d.weekday() < 5 and str(d) not in self.closures


def at(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=TPE)


def test_expected_session_respects_data_ready_time_weekends_and_holidays():
    c = Cal()
    assert n.expected_session(c, at('2026-11-30T20:00')) == '2026-11-27'  # Mon before data ready -> Fri
    assert n.expected_session(c, at('2026-11-30T23:45')) == '2026-11-30'
    assert n.expected_session(c, at('2026-11-29T12:00')) == '2026-11-27'  # Sunday
    assert n.expected_session(c, at('2026-12-26T10:00')) == '2026-12-24'  # Sat after holiday Fri


def test_collect_alerts_fail_blocked_stale_and_quiet_when_current():
    c = Cal()
    now = at('2026-12-01T10:00')
    quiet = n.collect_alerts(status={'reference_status': 'OK'}, state={'last_success': '2026-11-30'},
                             failed_step='', exit_code='', calendar=c, now=now)
    assert quiet == []
    alerts = dict(n.collect_alerts(status={'reference_status': 'BLOCKED', 'reasons': ['x'], 'latest_attempt_date': '2026-11-30'},
                                   state={'last_success': '2026-11-27'}, failed_step='run', exit_code='1',
                                   calendar=c, now=now))
    assert set(alerts) == {'fail:run:2026-12-01', 'blocked:2026-11-30', 'stale:2026-11-30'}


def test_send_webhook_and_bot_and_noconfig():
    calls = []

    class Resp:
        status = 204
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def opener(req, timeout):
        calls.append((req.full_url, dict(req.header_items()), json.loads(req.data)))
        return Resp()

    assert n.send('hi', {'DISCORD_WEBHOOK_URL': 'https://example.invalid/w'}, opener)
    assert n.send('hi', {'DISCORD_BOT_TOKEN': 't', 'DISCORD_CHANNEL_ID': '42'}, opener)
    assert calls[1][0].endswith('/channels/42/messages') and calls[1][1]['Authorization'] == 'Bot t'
    assert not n.send('hi', {}, opener)
    assert calls[0][2] == {'content': 'hi'}


def test_main_without_config_is_noop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(n, 'CONFIG', tmp_path / 'missing.env')
    monkeypatch.setattr(n, 'send', lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not send')))
    assert n.main(['--root', str(tmp_path)]) == 0
    assert 'NO_CONFIG' in capsys.readouterr().out


def test_load_config_parses_quotes_and_comments(tmp_path):
    p = tmp_path / 'd.env'
    p.write_text('# c\nDISCORD_BOT_TOKEN="abc"\nDISCORD_CHANNEL_ID=1\n')
    assert n.load_config(p) == {'DISCORD_BOT_TOKEN': 'abc', 'DISCORD_CHANNEL_ID': '1'}
