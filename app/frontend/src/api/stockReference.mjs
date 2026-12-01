import axios from 'axios';
import { REFERENCE_URL } from './reference.js';
import { parseRanking } from './referenceContract.mjs';

const numeric = v => typeof v === 'number' && Number.isFinite(v);
const date = v => typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) && new Date(`${v}T00:00:00Z`).toISOString().slice(0, 10) === v;
const codePattern = /^[A-Za-z0-9]+$/;
export function stockLinks(code, market) {
  if (!codePattern.test(code)) throw new Error('股票代號格式錯誤');
  return { yahoo: `https://tw.stock.yahoo.com/quote/${code}`, goodinfo: `https://goodinfo.tw/tw/StockDetail.asp?STOCK_ID=${code}`, tradingview: `https://www.tradingview.com/symbols/${market === 'TPEX' ? 'TPEX' : 'TWSE'}-${code}/` };
}

export function parseCandles(candles) {
  if (!Array.isArray(candles)) throw new Error('K 線資料格式錯誤');
  let previous = '';
  for (const c of candles) {
    if (!date(c.date) || c.date <= previous || !['open', 'high', 'low', 'close', 'volume'].every(k => numeric(c[k])) || c.low <= 0 || c.volume < 0 || c.low > Math.min(c.open, c.close) || c.high < Math.max(c.open, c.close)) throw new Error('K 線價格或日期錯誤');
    previous = c.date;
  }
  return candles;
}

export function parseStock(data, code) {
  if (data?.schema_version !== 2 || data.stock_id !== code || 'candles' in data || !date(data.as_of) || !Array.isArray(data.rank_history)) throw new Error('個股資料格式錯誤');
  if (data.rank_history.some(r => !date(r.date) || r.date > data.as_of || !Number.isInteger(r.rank) || r.rank < 1 || (r.percentile !== null && (!numeric(r.percentile) || r.percentile < 0 || r.percentile > 1)))) throw new Error('個股歷史格式錯誤');
  for (const [section, fields] of [['fundamentals', ['pe', 'pb', 'dividend_yield']], ['chips', ['foreign_net_20d', 'trust_net_20d', 'margin_change_20d']]]) {
    if (!data[section] || !fields.every(k => data[section][k] === null || numeric(data[section][k]))) throw new Error('摘要資料格式錯誤');
  }
  return data;
}

export function latestQuote(candles) {
  if (!candles?.length) return null;
  parseCandles(candles);
  const last = candles.at(-1), prior = candles.at(-2);
  return { date: last.date, price: last.close, change: prior ? (last.close - prior.close) / prior.close : null };
}

export async function loadQuote(code, fetchKline) {
  return (await loadStockChart(code, fetchKline)).quote;
}

const RENDER_API = 'https://marketmamba-api.onrender.com/api';
let warmup;
export function warmRender(get = axios.get) {
  // A best-effort request once per page lifetime, including React StrictMode.
  warmup ??= Promise.resolve().then(() => get(`${RENDER_API}/health`, { timeout: 60000 })).catch(() => null);
  return warmup;
}

export async function fetchRenderKline(code, range = '6mo', get = axios.get) {
  if (!codePattern.test(code) || !['3mo', '6mo', '1y', '2y'].includes(range)) throw new Error('K 線參數錯誤');
  return (await get(`${RENDER_API}/market/kline/${code}`, { params: { range }, timeout: 90000 })).data;
}

export async function loadStockChart(code, fetchKline = fetchRenderKline, range = '6mo') {
  try {
    // Fetch preceding sessions so MA60 is warm before the visible period.
    const requestRange = { '3mo': '6mo', '6mo': '1y', '1y': '2y' }[range];
    if (!requestRange) throw new Error('K 線期間錯誤');
    const candles = parseCandles((await fetchKline(code, requestRange))?.candles);
    return { remote: candles, quote: latestQuote(candles), error: !candles.length };
  } catch { return { remote: [], quote: null, error: true }; }
}

// Cache promises by publication identity; shared daily files are fetched once
// across modal openings. A manual page refresh with new identity invalidates it.
const requests = new Map();
export function clearStockCache() { requests.clear(); }
function get(path, identity) {
  const key = `${identity}/${path}`;
  if (!requests.has(key)) {
    // Bound memory even when a page stays open across many manual publications.
    if (requests.size >= 5000) requests.delete(requests.keys().next().value);
    const request = axios.get(`${REFERENCE_URL}${path}`, { timeout: 15000, params: { v: identity } }).then(r => r.data).catch(error => { if (requests.get(key) === request) requests.delete(key); throw error; });
    requests.set(key, request);
  }
  return requests.get(key);
}

export async function fetchStockSnapshot(code, identity) {
  stockLinks(code);
  try { return parseStock(await get(`stocks/${code}.json`, identity), code); } catch { return null; }
}

export async function fetchRankHistory(code, identity) {
  stockLinks(code);
  const index = await get('stocks/index.json', identity);
  if (index?.schema_version !== 2 || !Array.isArray(index.dates) || !index.dates.every(date)) throw new Error('歷史索引尚未提供');
  const rows = [], queue = [...index.dates];
  let failed = 0;
  await Promise.all(Array.from({ length: Math.min(6, queue.length) }, async () => {
    while (queue.length) {
      const day = queue.shift();
      try {
        const ranking = parseRanking(await get(`daily/${day}.json`, identity));
        if (ranking.date !== day) throw new Error('日期不一致');
        const row = ranking.rows.find(r => r.stock_id === code);
        if (row) rows.push({ date: day, rank: row.rank, percentile: row.percentile });
      } catch { failed++; }
    }
  }));
  return { rows: rows.sort((a, b) => a.date.localeCompare(b.date)), failed };
}
