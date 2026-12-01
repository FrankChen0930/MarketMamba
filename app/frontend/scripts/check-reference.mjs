import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { parseRanking, parseStatus, parsePaper, freshness } from '../src/api/referenceContract.mjs';
import axios from 'axios';
import { fetchReference } from '../src/api/reference.js';
import { companyName, filterRanking, rebalanceEstimate } from '../src/api/referenceView.mjs';

const fixture = JSON.parse(await readFile(new URL('./fixtures/reference-v2.json', import.meta.url)));
const calendar = JSON.parse(await readFile(new URL('../src/api/referenceCalendar.json', import.meta.url)));
const publicNames = JSON.parse(await readFile(new URL('../../backend/ticker_mapping.json', import.meta.url)));
const bundledNames = JSON.parse(await readFile(new URL('../src/api/referenceNames.json', import.meta.url)));
let checks = 0;
function check(name, fn) { fn(); checks++; console.log(`PASS ${name}`); }
check('打包名稱只含 repo 公開對照，且與產生器來源一致', () => {
  const expected = {};
  for (const [ticker, value] of Object.entries(publicNames).sort(([a], [b]) => a.localeCompare(b, 'en'))) {
    if (typeof value === 'string' && value.trim()) expected[ticker.replace(/\.(TW|TWO)$/, '')] ??= value.trim();
  }
  assert.deepEqual(bundledNames, expected);
});
check('公司名稱後備：空白與缺值用公開表，未知保留空，JSON 名稱優先', () => {
  assert.equal(companyName({ stock_id: '2330', name: '' }), '台積電');
  assert.equal(companyName({ stock_id: '2330', name: '  ' }), '台積電');
  assert.equal(companyName({ stock_id: '2330' }), '台積電');
  assert.equal(companyName({ stock_id: '2330', name: '公開名稱' }), '公開名稱');
  assert.equal(companyName({ stock_id: 'UNKNOWN' }), '');
  const named = structuredClone(fixture.holdings);
  named.rows[0].name = '公司名稱';
  assert.equal(parsePaper(named, 'holdings')[0].name, '公司名稱');
  named.rows[0].name = null;
  assert.throws(() => parsePaper(named, 'holdings'));
});
check('搜尋同時支援代號與後備公司名稱，可交易篩選不改排序', () => {
  const rows = [{ stock_id: '2330', name: '', tradable: true }, { stock_id: '2454', name: '', tradable: false }];
  assert.deepEqual(filterRanking(rows, '台積', true), [rows[0]]);
  assert.deepEqual(filterRanking(rows, '2454', true), []);
  assert.deepEqual(filterRanking(rows, '聯發', false), [rows[1]]);
});
check('換股只採有身份日曆與 ledger event；舊 v2／跨未知年份保守未知', () => {
  const status = { ...fixture.status, last_rebalance_date: '2026-11-30', paper_as_of: '2026-11-30' };
  const due = rebalanceEstimate(status, fixture.latest, calendar);
  assert.equal(due.remaining, 20);
  assert.equal(due.date, '2026-12-29');
  assert.equal(rebalanceEstimate({ ...status, paper_as_of: '2026-12-01' }, fixture.latest, calendar).remaining, 19);
  assert.equal(rebalanceEstimate({ ...status, paper_as_of: '2026-12-29' }, fixture.latest, calendar).date, null);
  assert.equal(rebalanceEstimate({ ...status, last_rebalance_date: null }, fixture.latest, calendar).date, null);
  assert.equal(rebalanceEstimate(status, { ...fixture.latest, calendar_source: null }, calendar).date, null);
  assert.equal(rebalanceEstimate({ ...status, last_rebalance_date: '2027-12-31' }, fixture.latest, calendar).date, null);
});
const homeSource = await readFile(new URL('../src/pages/Home.jsx', import.meta.url), 'utf8');
const shellSource = await readFile(new URL('../src/components/AppLayout.jsx', import.meta.url), 'utf8');
const referenceSource = await readFile(new URL('../src/pages/Reference.jsx', import.meta.url), 'utf8');
check('首頁與共用頁框不呼叫停更 API，主導覽只留三頁', () => {
  assert.doesNotMatch(homeSource + shellSource + referenceSource, /api\/(v62|market)|fetchV62|fetchMarket|fetchTicker/);
  assert.match(homeSource, /<Reference overview/);
  for (const path of ['/breadth', '/conviction', '/legacy', '/quant', '/market']) assert.ok(!shellSource.includes(`to: '${path}'`));
  for (const path of ['/', '/reference', '/research']) assert.ok(shellSource.includes(`to: '${path}'`));
});
check('真實 v2 欄式排名與每日檔', () => {
  const ranking = parseRanking(fixture.latest);
  assert.equal(ranking.rows[0].stock_id, '3081');
  assert.equal(ranking.rows[0].percentile, 1);
  assert.deepEqual(ranking.rows, parseRanking(fixture.daily).rows);
});
check('狀態、NAV、持股與交易解析', () => {
  assert.equal(parseStatus(fixture.status).reference_status, 'OK');
  assert.equal(parsePaper(fixture.nav, 'nav')[0].nav, 1035083.3733885149);
  assert.equal(parsePaper(fixture.holdings, 'holdings')[0].book, 'strategy');
  assert.equal(parsePaper(fixture.trades, 'trades')[0].side, 'BUY');
});
check('拒絕錯版本、不等長、無效旗標與非有限數字', () => {
  assert.throws(() => parseRanking({ ...fixture.latest, schema_version: 1 }));
  assert.throws(() => parseRanking({ ...fixture.latest, rows: { ...fixture.latest.rows, rank: [] } }));
  const bad = structuredClone(fixture.latest); bad.rows.tradable[0] = null;
  assert.throws(() => parseRanking(bad));
  assert.throws(() => parsePaper({ schema_version: 2, rows: [{ ...fixture.nav.rows[0], nav: null }] }, 'nav'));
});
check('3 個交易日未過期，4 個交易日過期，台北收盤邊界', () => {
  assert.equal(freshness(fixture.latest, calendar, new Date('2026-12-03T14:00:00+08:00')).state, 'fresh');
  assert.equal(freshness(fixture.latest, calendar, new Date('2026-12-04T13:29:59+08:00')).sessions, 3);
  assert.equal(freshness(fixture.latest, calendar, new Date('2026-12-04T13:30:00+08:00')).state, 'stale');
});
check('週末、官方休市與跨年', () => {
  const latest = { ...fixture.latest, date: '2026-12-24' };
  assert.equal(freshness(latest, calendar, new Date('2026-12-28T14:00:00+08:00')).sessions, 1);
  assert.equal(freshness({ ...latest, date: '2026-12-31' }, calendar, new Date('2027-01-04T14:00:00+08:00')).sessions, 1);
});
check('未知日曆、年份、未來日期與無訊號均不推定新鮮', () => {
  assert.equal(freshness({ ...fixture.latest, calendar_source: null }, calendar).state, 'unknown');
  assert.equal(freshness(fixture.latest, calendar, new Date('2028-01-01')).state, 'unknown');
  assert.equal(freshness(fixture.latest, calendar, new Date('2026-11-01')).state, 'unknown');
  assert.equal(freshness({ ...fixture.latest, date: null }, calendar).state, 'unknown');
});
check('空資料及 BLOCKED 保留語義', () => {
  const empty = { ...fixture.latest, date: null, generated_at: null, late: null, rows: Object.fromEntries(Object.keys(fixture.latest.rows).map(k => [k, []])) };
  assert.deepEqual(parseRanking(empty).rows, []);
  assert.deepEqual(parsePaper({ schema_version: 2, rows: [] }, 'nav'), []);
  assert.equal(parseStatus({ ...fixture.status, reference_status: 'BLOCKED', reasons: ['NO_SIGNALS'] }).reference_status, 'BLOCKED');
});
check('T6 模擬退出可沒有對應訊號日；無效負值不可通過', () => {
  const exit = { ...fixture.trades.rows[0], side: 'SELL', reason: 'T6_LAST_CLOSE', signal_date: null };
  assert.equal(parsePaper({ schema_version: 2, rows: [exit] }, 'trades')[0].signal_date, null);
  assert.throws(() => parsePaper({ schema_version: 2, rows: [{ ...fixture.holdings.rows[0], shares: -1 }] }, 'holdings'));
});
check('排名同分以代號排序；無效日期與日曆身份變更為未知', () => {
  const latest = structuredClone(fixture.latest);
  latest.rows.rank[1] = latest.rows.rank[0];
  latest.rows.stock_id[0] = '9999';
  assert.equal(parseRanking(latest).rows[0].stock_id, fixture.latest.rows.stock_id[1]);
  assert.equal(freshness({ ...latest, date: '2026-99-99' }, calendar).state, 'unknown');
  latest.calendar_source.files[0].sha256 = '0'.repeat(64);
  assert.equal(freshness(latest, calendar).state, 'unknown');
});

// Axios adapter stubs exercise the real loader without sockets or network access.
const originalAdapter = axios.defaults.adapter;
let documents, failedPaths, requested;
function reset() {
  documents = Object.fromEntries(Object.entries(fixture.files).map(([key, { path }]) => [path, structuredClone(fixture[key])]));
  failedPaths = new Set(); requested = [];
}
axios.defaults.adapter = async config => {
  const path = new URL(config.url).pathname.split('/data/reference/')[1];
  requested.push(path);
  if (failedPaths.has(path)) throw new Error('模擬讀取失敗');
  assert.ok(documents[path], `unexpected path ${path}`);
  return { data: documents[path], status: 200, statusText: 'OK', headers: {}, config };
};
async function asyncCheck(name, fn) { reset(); await fn(); checks++; console.log(`PASS ${name}`); }
try {
  await asyncCheck('先讀 status，再讀完整公開包與每日檔', async () => {
    const data = await fetchReference();
    assert.equal(requested[0], 'status.json');
    assert.equal(requested.length, 6);
    assert.equal(data.latest.rows.length, 4);
    assert.deepEqual(data.errors, {});
  });
  await asyncCheck('BLOCKED 保留舊成功日；不升格成當日成功', async () => {
    documents['status.json'].reference_status = 'BLOCKED';
    documents['status.json'].reasons = ['SOURCE_INCOMPLETE'];
    const data = await fetchReference();
    assert.equal(data.status.reference_status, 'BLOCKED');
    assert.equal(data.latest.date, '2026-11-30');
  });
  await asyncCheck('status 失敗即停止；不讀舊排名補成功', async () => {
    failedPaths.add('status.json');
    await assert.rejects(fetchReference());
    assert.deepEqual(requested, ['status.json']);
  });
  await asyncCheck('部分紙本資料失敗，其他區仍可讀取', async () => {
    failedPaths.add('paper/nav.json');
    const data = await fetchReference();
    assert.ok(data.errors.nav);
    assert.equal(data.nav, undefined);
    assert.ok(data.latest.rows.length > 0);
  });
  await asyncCheck('status 與 latest 日期不同則拒絕排名', async () => {
    documents['status.json'].latest_signal_date = '2026-11-27';
    const data = await fetchReference();
    assert.ok(data.errors.latest);
    assert.equal(data.latest, undefined);
  });
  await asyncCheck('latest 與 daily 內容不同、daily 抓取失敗則拒絕排名', async () => {
    documents['daily/2026-11-30.json'].rows.percentile[0] = 0.5;
    let data = await fetchReference();
    assert.ok(data.errors.latest); assert.equal(data.latest, null);
    reset(); failedPaths.add('daily/2026-11-30.json');
    data = await fetchReference();
    assert.ok(data.errors.latest); assert.equal(data.latest, null);
  });
  await asyncCheck('無訊號與待開盤空帳本仍能載入，不虛構 NAV', async () => {
    documents['status.json'] = { ...fixture.status, reference_status: 'BLOCKED', latest_signal_date: null, paper_status: 'PENDING_OPEN' };
    documents['latest.json'] = { ...fixture.latest, date: null, generated_at: null, late: null, rows: Object.fromEntries(Object.keys(fixture.latest.rows).map(k => [k, []])) };
    for (const path of ['paper/nav.json', 'paper/holdings.json', 'paper/trades.json']) documents[path].rows = [];
    const data = await fetchReference();
    assert.equal(data.latest.rows.length, 0); assert.equal(data.nav.length, 0);
    assert.equal(requested.length, 5);
  });
} finally { axios.defaults.adapter = originalAdapter; }
console.log(`${checks} checks passed; fixture source ${fixture.source_commit}; original ranking ${fixture.files.latest.original_rows} rows; calendar ${calendar.closures.length} closures`);
