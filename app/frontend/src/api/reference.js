import axios from 'axios';
import { parseStatus, parseRanking, parsePaper } from './referenceContract.mjs';

export const REFERENCE_URL = 'https://raw.githubusercontent.com/FrankChen0930/MarketMamba/live-results/data/reference/';

export async function fetchReference(signal) {
  const get = async path => (await axios.get(`${REFERENCE_URL}${path}`, { signal, timeout: 20000, params: { t: Date.now() } })).data;
  // Status controls whether an older successful ranking can be presented as current.
  const status = parseStatus(await get('status.json'));
  const result = { status, errors: {} };
  const requests = [
    ['latest', 'latest.json', parseRanking],
    ['nav', 'paper/nav.json', d => parsePaper(d, 'nav')],
    ['holdings', 'paper/holdings.json', d => parsePaper(d, 'holdings')],
    ['trades', 'paper/trades.json', d => parsePaper(d, 'trades')],
  ];
  const responses = await Promise.allSettled(requests.map(async ([key, path, parse]) => {
    const data = parse(await get(path));
    if (key === 'latest' && data.date !== status.latest_signal_date) throw new Error('狀態與訊號日期不一致，請重新載入');
    if (key === 'nav' && data.some(row => !status.paper_as_of || row.date > status.paper_as_of)) throw new Error('NAV 超過模擬估值日期，請重新載入');
    return data;
  }));
  responses.forEach((response, i) => {
    const key = requests[i][0];
    if (response.status === 'fulfilled') result[key] = response.value;
    else result.errors[key] = response.reason?.message || '讀取失敗';
  });
  if (result.latest?.date) {
    try {
      const daily = parseRanking(await get(`daily/${result.latest.date}.json`));
      if (daily.date !== result.latest.date || daily.generated_at !== result.latest.generated_at || daily.model_id !== result.latest.model_id || daily.late !== result.latest.late || JSON.stringify(daily.calendar_source) !== JSON.stringify(result.latest.calendar_source) || JSON.stringify(daily.rows) !== JSON.stringify(result.latest.rows)) throw new Error('最新檔與每日檔不一致，請重新載入');
    } catch (error) {
      result.errors.latest = error.message || '每日檔讀取失敗';
      result.latest = null;
    }
  }
  return result;
}
