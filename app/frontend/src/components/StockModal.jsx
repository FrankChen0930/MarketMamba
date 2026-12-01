import { useEffect, useMemo, useRef, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { X, ExternalLink } from 'lucide-react';
import KLineChart from './KLineChart';
import { fetchStockSnapshot, fetchRankHistory, stockLinks, loadStockChart } from '../api/stockReference.mjs';
import { companyName } from '../api/referenceView.mjs';
import './StockModal.css';

const empty = [];
const num = v => typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('zh-TW', { maximumFractionDigits: 2 }) : '—';
const pct = v => typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : '—';

export default function StockModal({ stock, onClose, signalDate, identity = 'legacy', holdings = empty, trades = empty }) {
  const dialog = useRef(null);
  const [state, setState] = useState({ loading: true });
  const [chart, setChart] = useState({ loading: true });
  const [range, setRange] = useState('6mo');
  const [retry, setRetry] = useState(0);
  const code = stock.stock_id;
  useEffect(() => {
    const element = dialog.current;
    const previous = document.activeElement;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    element.showModal();
    return () => { document.body.style.overflow = overflow; element.close(); previous?.focus(); };
  }, []);
  useEffect(() => {
    let cancelled = false;
    fetchStockSnapshot(code, identity).then(async snapshot => {
      if (cancelled) return;
      setState(s => ({ ...s, snapshot, loading: false }));
      if (!snapshot) {
        try {
          const history = await fetchRankHistory(code, identity);
          if (!cancelled) setState(s => ({ ...s, history }));
        } catch { if (!cancelled) setState(s => ({ ...s, historyError: true })); }
      }
    });
    return () => { cancelled = true; };
  }, [code, identity]);
  useEffect(() => {
    let cancelled = false;
    loadStockChart(code, undefined, range).then(result => {
      if (!cancelled) setChart({ ...result, loading: false });
    });
    return () => { cancelled = true; };
  }, [code, range, retry]);
  const reloadChart = nextRange => {
    setChart({ loading: true });
    setRange(nextRange);
    setRetry(n => n + 1);
  };
  const snapshot = state.snapshot;
  const links = stockLinks(code, snapshot?.market);
  const myHoldings = holdings.filter(r => r.stock_id === code);
  const myTrades = trades.filter(r => r.stock_id === code);
  const history = snapshot?.rank_history || state.history?.rows || empty;
  const candles = chart.remote || empty;
  const events = useMemo(() => [
    ...history.map(r => ({ date: r.date, label: `訊號 #${r.rank}` })),
    ...(signalDate && !history.some(r => r.date === signalDate) ? [{ date: signalDate, label: '訊號' }] : []),
    ...trades.filter(r => r.stock_id === code).map(r => ({ date: r.date, label: `${r.book === 'strategy' ? '策略' : '基準'}${r.side === 'BUY' ? '買進' : '賣出'}` })),
  ], [signalDate, history, trades, code]);
  const f = snapshot?.fundamentals, chips = snapshot?.chips;
  return <dialog ref={dialog} className="stock-dialog" aria-labelledby="stock-title" onCancel={e => { e.preventDefault(); onClose(); }} onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
    <header className="stock-modal-header"><div><p className="reference-eyebrow">個股研究觀察 · 原始價</p><h2 id="stock-title">{code} {companyName(stock) || '名稱未提供'}</h2></div><button autoFocus type="button" className="stock-close" aria-label="關閉股票視窗" onClick={onClose}><X size={24} /></button></header>
    <div className="stock-modal-body">
      <div className="stock-quote"><strong>最新價 {num(chart.quote?.price)}</strong><span>漲跌幅 {pct(chart.quote?.change)}</span><small>{chart.loading ? '後端喚醒中，首次約 30–60 秒' : chart.quote ? `行情日 ${chart.quote.date} · Yahoo 原始價，非即時報價` : '— 行情端點休眠或失敗，不影響研究資料'}</small></div>
      <nav className="stock-links" aria-label="外部看盤網站">{Object.entries(links).map(([name, href]) => <a key={name} href={href} target="_blank" rel="noopener noreferrer">{name === 'yahoo' ? 'Yahoo 奇摩股市' : name === 'goodinfo' ? 'Goodinfo' : 'TradingView'} <ExternalLink size={14} /></a>)}</nav>
      {!snapshot?.market && <p className="reference-note">市場別未知，TradingView 暫以 TWSE 連結；請優先使用 Yahoo。</p>}
      {state.loading && <p role="status">讀取公開個股摘要…</p>}
      <p className="reference-note">K 線來源：Yahoo 原始價／Render · 最後資料日 {candles.at(-1)?.date || '—'}。基本面與歷史快照截至 {snapshot?.as_of || '—'}。</p>
      {chart.loading && <p role="status">後端喚醒中，首次約 30–60 秒</p>}
      {(chart.loading || chart.error) && <button type="button" onClick={() => reloadChart(range)}>重試 K 線</button>}
      <KLineChart candles={candles} events={events} range={range} onRangeChange={reloadChart} />
      <section><h3>模型觀點</h3><p>訊號日 {signalDate || '—'}；以下排名為最近成功訊號，並非即時預測。</p><dl className="reference-facts">
        <div><dt>今日排名／秩百分位</dt><dd>{num(stock.rank)} ／ {pct(stock.percentile)}</dd></div>
        <div><dt>可交易篩選</dt><dd>{stock.tradable === true ? '符合（不保證成交）' : stock.tradable === false ? '不符合' : '—'}</dd></div>
        <div><dt>缺來源種類數</dt><dd>{num(stock.data_gaps)}</dd></div>
        <div><dt>訊號日原始收盤</dt><dd>{num(stock.close)}</dd></div>
      </dl>
      {myHoldings.length ? myHoldings.map(r => <p key={r.book}>{r.book === 'strategy' ? '策略持股' : '等權基準持股'} · 成本 {num(r.cost_price)} ／ 最新交易日現價 {num(r.last_price)} ／ 未實現 {pct(r.unrealized_return)}</p>) : <p>未在已載入的模擬持股中；帳本缺失時不推定零持股。</p>}
      <p className="reference-note">成本採模擬帳本成交價（含滑價）；若後續除權息造成歷史還原價修訂，保留成交時成本版本。未實現依帳本市值與成本計算，非含息總報酬。最新現價採 FinMind 向後還原序列的最新日收盤，該日等於原始價。</p></section>
      <section><h3>歷次訊號排名走勢</h3>{history.length ? <><div className="stock-rank-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={history}><XAxis dataKey="date" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} /><YAxis reversed allowDecimals={false} tick={{ fill: 'var(--text-secondary)' }} /><Tooltip contentStyle={{ background: 'var(--bg-panel)', color: 'var(--text-primary)' }} /><Line name="排名" dataKey="rank" stroke="var(--accent-blue)" dot isAnimationActive={false} connectNulls={false} /></LineChart></ResponsiveContainer></div><details><summary>排名逐日數值（{history.length} 筆）</summary><ul>{history.map(r => <li key={r.date}>{r.date} · 第 {r.rank} 名 · {pct(r.percentile)}</li>)}</ul></details></> : <p>— 尚無可讀取的排名歷史。</p>}{(state.historyError || state.history?.failed > 0) && <p role="status">部分歷史讀取失敗，缺日不推定沒有訊號。</p>}</section>
      <section><h3>基本面與籌碼 · 公開來源</h3>{snapshot ? <><p className="reference-note">TWSE／TPEx／FinMind 公開資料；估值日 {f.date || '—'}，法人日 {chips.date || '—'}，融資日 {chips.margin_date || '—'}。最新修訂值非 PIT 證據。</p><dl className="reference-facts">{[
        ['本益比', num(f.pe)], ['股價淨值比', num(f.pb)], ['殖利率', f.dividend_yield === null ? '—' : `${num(f.dividend_yield)}%`],
        [`外資近 20 日買賣超（股；${chips.sessions} 日支援）`, num(chips.foreign_net_20d)], [`投信近 20 日買賣超（股；${chips.sessions} 日支援）`, num(chips.trust_net_20d)], [`融資餘額 20 日變化（張；${chips.margin_sessions} 期間）`, num(chips.margin_change_20d)],
      ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl><p className="reference-note">月營收尚未提供；公開輸出不使用 TEJ 營收。</p></> : <p>僅前 100 名與持股提供。此檔摘要未提供或讀取失敗，K 線仍可獨立載入。</p>}</section>
      <section><h3>訊號／模擬交易日期</h3><p>本次訊號：{signalDate || '—'}</p>{myTrades.length ? <ul>{myTrades.map((r, i) => <li key={i}>{r.date} · {r.book === 'strategy' ? '策略' : '基準'} {r.side === 'BUY' ? '買進' : '賣出'} · 訊號日 {r.signal_date || '—'}</li>)}</ul> : <p>無已載入的模擬交易。</p>}</section>
      <p className="reference-warning">僅供研究與模擬參考，非投資建議；不代表真實可成交。</p>
    </div>
  </dialog>;
}
