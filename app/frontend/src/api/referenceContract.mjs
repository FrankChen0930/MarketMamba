const columns = ['stock_id', 'name', 'rank', 'percentile', 'tradable', 'data_gaps'];
const isNumber = value => typeof value === 'number' && Number.isFinite(value);
const isDate = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(`${value}T00:00:00Z`)) && new Date(`${value}T00:00:00Z`).toISOString().slice(0, 10) === value;
function requireValue(condition, message) {
  if (!condition) throw new Error(message);
}
function version(data) { requireValue(data?.schema_version === 2, '不支援的公開資料版本（需要 schema v2）'); }

export function parseStatus(data) {
  version(data);
  requireValue(['OK', 'BLOCKED'].includes(data.reference_status) && Array.isArray(data.reasons) && data.reasons.every(r => typeof r === 'string'), '狀態資料格式錯誤');
  requireValue(data.latest_signal_date === null || isDate(data.latest_signal_date), '訊號日期格式錯誤');
  requireValue(typeof data.paper_status === 'string' && (data.paper_as_of === null || isDate(data.paper_as_of)), '模擬狀態格式錯誤');
  if (data.last_rebalance_date !== undefined) requireValue(data.last_rebalance_date === null || isDate(data.last_rebalance_date), '換股事件日期格式錯誤');
  const policy = data.policy;
  requireValue(policy && ['initial_capital', 'top_n', 'rebalance_sessions', 'commission', 'sell_tax', 'slippage'].every(k => isNumber(policy[k]) && policy[k] >= 0), '模擬政策缺失');
  requireValue(typeof policy.fractional_shares === 'boolean' && typeof policy.missing_price_policy === 'string' && typeof policy.evidence_class === 'string', '模擬政策旗標缺失');
  return data;
}

export function parseRanking(data) {
  version(data);
  requireValue(columns.every(k => Array.isArray(data.rows?.[k])), '排名欄位缺失');
  const length = data.rows.stock_id.length;
  requireValue(columns.every(k => data.rows[k].length === length), '排名欄式陣列長度不一致');
  requireValue(data.date === null || isDate(data.date), '排名日期格式錯誤');
  requireValue(data.date !== null || length === 0, '無訊號日期卻含有排名');
  if (data.date !== null) {
    requireValue(typeof data.late === 'boolean' && typeof data.generated_at === 'string' && /(?:Z|[+-]\d{2}:\d{2})$/.test(data.generated_at) && Number.isFinite(Date.parse(data.generated_at)), '產生時間或遲到旗標缺失');
    requireValue(typeof data.model_id === 'string', '模型身份缺失');
  }
  if (data.rows.close !== undefined) requireValue(Array.isArray(data.rows.close) && data.rows.close.length === length && data.rows.close.every(v => v === null || (isNumber(v) && v > 0)) && data.price_basis === 'signal_session_close', '原始收盤價格式錯誤');
  const rows = Array.from({ length }, (_, i) => ({ ...Object.fromEntries(columns.map(k => [k, data.rows[k][i]])), ...(data.rows.close === undefined ? {} : { close: data.rows.close[i] }) }));
  const ids = new Set();
  for (const row of rows) {
    requireValue(typeof row.stock_id === 'string' && row.stock_id.length > 0 && !ids.has(row.stock_id) && typeof row.name === 'string' && Number.isInteger(row.rank) && row.rank > 0 && typeof row.tradable === 'boolean' && Number.isInteger(row.data_gaps) && row.data_gaps >= 0 && (row.percentile === null || (isNumber(row.percentile) && row.percentile >= 0 && row.percentile <= 1)), '排名列格式錯誤');
    ids.add(row.stock_id);
  }
  rows.sort((a, b) => a.rank - b.rank || a.stock_id.localeCompare(b.stock_id, 'en'));
  return { ...data, rows };
}

export function parsePaper(data, kind) {
  version(data);
  requireValue(Array.isArray(data.rows), '模擬資料列缺失');
  const numeric = { nav: ['nav', 'benchmark_nav', 'return_since_inception', 'benchmark_return_since_inception'], holdings: ['shares', 'market_value'], trades: ['shares', 'price', 'notional', 'commission', 'tax'] }[kind];
  requireValue(Boolean(numeric), '未知模擬資料種類');
  for (const row of data.rows) {
    requireValue(numeric.every(k => isNumber(row[k])), '模擬資料包含無效數字');
    const nonNegative = kind === 'nav' ? ['nav', 'benchmark_nav'] : numeric;
    requireValue(nonNegative.every(k => row[k] >= 0), '模擬資料包含無效負值');
    if (kind !== 'holdings') requireValue(isDate(row.date), '模擬日期格式錯誤');
    if (kind !== 'nav') requireValue(['strategy', 'benchmark'].includes(row.book) && typeof row.stock_id === 'string', '模擬帳本格式錯誤');
    if (kind !== 'nav') requireValue(row.shares > 0, '模擬股數必須大於零');
    if (kind !== 'nav' && row.name !== undefined) requireValue(typeof row.name === 'string', '公司名稱格式錯誤');
    if (kind === 'holdings') requireValue(row.market_value > 0, '持股估值必須大於零');
    if (kind === 'holdings' && ['cost_price', 'last_price', 'unrealized_return'].some(k => row[k] !== undefined)) requireValue(row.price_basis === 'signal_session_close' && row.market_value_basis === 'adjusted_ledger', '持股價格口徑缺失');
    if (kind === 'holdings') for (const key of ['cost_price', 'last_price', 'unrealized_return']) if (row[key] !== undefined) requireValue(row[key] === null || (isNumber(row[key]) && (key === 'unrealized_return' || row[key] > 0)), '持股原始價格式錯誤');
    if (kind === 'trades') requireValue(row.price > 0 && ['BUY', 'SELL'].includes(row.side) && ['REBALANCE', 'T6_LAST_CLOSE'].includes(row.reason) && (row.signal_date === null || isDate(row.signal_date)), '交易紀錄格式錯誤');
  }
  return kind === 'nav' ? [...data.rows].sort((a, b) => a.date.localeCompare(b.date)) : data.rows;
}

// Completed Taiwan sessions only. Source identities must match the public header.
// Observed makeup dates not available in the public bundle are not inferred.
export function freshness(latest, calendar, now = new Date()) {
  const unknown = { state: 'unknown', sessions: null };
  if (!latest?.date || !isDate(latest.date) || !Number.isFinite(now.getTime())) return unknown;
  const source = latest.calendar_source;
  if (!source || source.policy !== 'weekday_minus_official_closures_observed_makeup' || !Array.isArray(source.files) || calendar.files.length !== source.files.length || !calendar.files.every(file => source.files.some(f => f.name === file.name && f.sha256 === file.sha256))) return unknown;
  const taipei = new Date(now.getTime() + 8 * 60 * 60 * 1000);
  const today = taipei.toISOString().slice(0, 10);
  if (latest.date > today) return unknown;
  const end = new Date(`${today}T00:00:00Z`);
  if (taipei.getUTCHours() * 60 + taipei.getUTCMinutes() < 810) end.setUTCDate(end.getUTCDate() - 1);
  const cursor = new Date(`${latest.date}T00:00:00Z`);
  if (![cursor.getUTCFullYear(), taipei.getUTCFullYear()].every(y => calendar.supported_years.includes(y))) return unknown;
  const closures = new Set(calendar.closures);
  let sessions = 0;
  cursor.setUTCDate(cursor.getUTCDate() + 1);
  for (; cursor <= end; cursor.setUTCDate(cursor.getUTCDate() + 1)) {
    if (![0, 6].includes(cursor.getUTCDay()) && !closures.has(cursor.toISOString().slice(0, 10))) sessions++;
  }
  return { state: sessions > 3 ? 'stale' : 'fresh', sessions };
}
