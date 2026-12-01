"""Discord failure alerts for the nightly reference line (paper-only).

Reads credentials from a local file that never enters git:
  ~/.config/marketmamba/discord.env   (chmod 600)
with either
  DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
or
  DISCORD_BOT_TOKEN=...  and  DISCORD_CHANNEL_ID=...

Alerts are de-duplicated per key in <root>/notify_sent.json, so hourly catch-up
runs do not repeat the same message. Missing config is a logged no-op.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import urllib.request
from pathlib import Path

TAIPEI = dt.timezone(dt.timedelta(hours=8))
CONFIG = Path(os.environ.get('MARKETMAMBA_DISCORD_ENV', str(Path.home() / '.config/marketmamba/discord.env')))
DATA_READY = dt.time(23, 30)  # DataFetch 22:30 + chain; before this, today's signal is not yet due


def load_config(path=None):
    path = CONFIG if path is None else path
    if not Path(path).is_file():
        return {}
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def send(text, config, opener=urllib.request.urlopen):
    body = json.dumps({'content': text[:1900]}).encode()
    headers = {'Content-Type': 'application/json', 'User-Agent': 'MarketMamba-notify (personal research)'}
    if config.get('DISCORD_WEBHOOK_URL'):
        url = config['DISCORD_WEBHOOK_URL']
    elif config.get('DISCORD_BOT_TOKEN') and config.get('DISCORD_CHANNEL_ID'):
        url = f"https://discord.com/api/v10/channels/{config['DISCORD_CHANNEL_ID']}/messages"
        headers['Authorization'] = f"Bot {config['DISCORD_BOT_TOKEN']}"
    else:
        return False
    req = urllib.request.Request(url, data=body, headers=headers, method='POST')
    with opener(req, timeout=20) as resp:
        return 200 <= resp.status < 300


def expected_session(calendar, now):
    """Latest session whose signal should already exist at `now` (Asia/Taipei)."""
    day = now.date()
    if not (calendar.is_session(str(day)) and now.time() >= DATA_READY):
        day = day - dt.timedelta(days=1)
        while not calendar.is_session(str(day)):
            day -= dt.timedelta(days=1)
    return str(day)


def collect_alerts(*, status, state, failed_step, exit_code, calendar, now):
    """Return [(dedup_key, message)]. Pure; no I/O."""
    alerts = []
    today = str(now.date())
    if failed_step:
        alerts.append((f'fail:{failed_step}:{today}',
                       f'⚠️ MarketMamba 參考線失敗：步驟 `{failed_step}` exit={exit_code}（{now:%m/%d %H:%M}）。log：.artifacts/live-reference/nightly.log'))
    if status and status.get('reference_status') == 'BLOCKED':
        reasons = '; '.join(map(str, status.get('reasons') or []))[:300] or '未提供原因'
        alerts.append((f"blocked:{status.get('latest_attempt_date') or today}",
                       f'⛔ MarketMamba 參考線 BLOCKED：{reasons}'))
    expected = expected_session(calendar, now)
    last = (state or {}).get('last_success', '')
    if last < expected:
        alerts.append((f'stale:{expected}',
                       f'⏰ MarketMamba 參考線尚未產出 {expected} 的訊號（最後成功：{last or "無"}）。若筆電剛開機，補跑完成後會自動恢復。'))
    return alerts


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/home/frank/projects/MarketMamba/.artifacts/live-reference/current'))
    p.add_argument('--status', type=Path, default=Path('/home/frank/projects/MarketMamba/.artifacts/live-reference/publish/data/reference/status.json'))
    p.add_argument('--failed-step', default='')
    p.add_argument('--exit-code', default='')
    p.add_argument('--test', action='store_true', help='send a test message and exit')
    a = p.parse_args(argv)
    config = load_config()
    if not config:
        print(json.dumps({'notify': 'NO_CONFIG', 'path': str(CONFIG)}))
        return 0
    now = dt.datetime.now(TAIPEI)
    if a.test:
        ok = send(f'✅ MarketMamba 通知測試（{now:%Y-%m-%d %H:%M}）', config)
        print(json.dumps({'notify': 'TEST', 'sent': ok}))
        return 0 if ok else 1
    from tools.live_reference_calendar import ReferenceCalendar
    read = lambda path: json.loads(path.read_text()) if path.is_file() else None
    alerts = collect_alerts(status=read(a.status), state=read(a.root / 'state.json'), failed_step=a.failed_step,
                            exit_code=a.exit_code, calendar=ReferenceCalendar(), now=now)
    sent_path = a.root / 'notify_sent.json'
    sent = read(sent_path) or {}
    out = []
    for key, msg in alerts:
        if key in sent:
            continue
        try:
            ok = send(msg, config)
        except Exception as exc:  # never fail the nightly chain because of notification
            ok = False
            print(json.dumps({'notify_error': str(exc)[:200]}))
        if ok:
            sent[key] = now.isoformat()
            out.append(key)
    tmp = sent_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(sent, ensure_ascii=False, indent=1))
    os.replace(tmp, sent_path)
    print(json.dumps({'notify': 'OK', 'alerts': [k for k, _ in alerts], 'sent': out}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
