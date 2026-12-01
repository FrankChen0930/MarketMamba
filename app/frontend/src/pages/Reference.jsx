import { useEffect, useState } from 'react';
import { ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { RefreshCw, TriangleAlert, ArrowUpRight, Search, CalendarClock } from 'lucide-react';
import { Link } from 'react-router-dom';
import { companyName, filterRanking, rebalanceEstimate } from '../api/referenceView.mjs';
import { fetchReference, REFERENCE_URL } from '../api/reference';
import { freshness } from '../api/referenceContract.mjs';
import calendar from '../api/referenceCalendar.json';
import './Reference.css';
import '../components/StockModal.css';
import { stockLinks, clearStockCache, warmRender } from '../api/stockReference.mjs';
import StockModal from '../components/StockModal';

function StockCode({ row, onOpen }) {
  return <span className="stock-code"><button type="button" className="stock-open" onClick={() => onOpen(row)} aria-label={`開啟 ${row.stock_id} ${companyName(row)} 研究視窗`}>{row.stock_id}</button><a className="stock-external" href={stockLinks(row.stock_id).yahoo} target="_blank" rel="noopener noreferrer" aria-label={`${row.stock_id} Yahoo 股市（另開分頁）`}><ArrowUpRight size={14} aria-hidden="true" /></a></span>;
}

const number = value => typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('zh-TW', { maximumFractionDigits: 2 }) : '—';
const percent = value => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : '—';
const bookName = value => value === 'strategy' ? '策略' : '等權基準';
const timestamp = value => value ? new Date(value).toLocaleString('zh-TW', { timeZone: 'Asia/Taipei', hour12: false }) + '（台北）' : '—';

function DataTable({ caption, columns, rows, onOpen }) {
  if (!rows?.length) return <p className="reference-empty">尚無{caption}，不推定已建倉或有成交。</p>;
  return <div className="reference-scroll" tabIndex={0} role="region" aria-label={`${caption}，可水平捲動`}>
    <table className="reference-table"><caption>{caption}（{rows.length} 筆）</caption>
      <thead><tr>{columns.map(([key, label]) => <th scope="col" key={key}>{label}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={`${row.book || ''}-${row.stock_id || ''}-${index}`}>
        {columns.map(([key, label, format]) => <td key={key} data-label={label}>{key === 'stock_id' && onOpen ? <StockCode row={row} onOpen={onOpen} /> : format ? format(row[key], row) : row[key] || '—'}</td>)}
      </tr>)}</tbody>
    </table>
  </div>;
}

function ReadError({ error }) { return error ? <p className="reference-warning" role="alert">讀取失敗：{error}。請重新載入。</p> : null; }

export default function Reference({ overview = false }) {
  const [request, setRequest] = useState(0);
  const [selectedStock, setSelectedStock] = useState(null);
  const [state, setState] = useState({ loading: true });
  const [allRanks, setAllRanks] = useState(false);
  const [book, setBook] = useState('strategy');
  const [query, setQuery] = useState('');
  const [tradableOnly, setTradableOnly] = useState(false);
  useEffect(() => {
    void warmRender();
    const controller = new AbortController();
    fetchReference(controller.signal).then(data => {
      if (!controller.signal.aborted) setState({ data, checkedAt: new Date(), loading: false });
    }).catch(error => {
      if (!controller.signal.aborted) setState({ error: error.message || '公開資料無法讀取', loading: false });
    });
    return () => controller.abort();
  }, [request]);
  const reload = () => { clearStockCache(); setSelectedStock(null); setState({ loading: true }); setRequest(n => n + 1); };
  const { data, loading, error, checkedAt } = state;
  const status = data?.status;
  const latest = data?.latest;
  const age = freshness(latest, calendar, checkedAt);
  const nav = data?.nav;
  const lastNav = nav?.at(-1);
  const policy = status?.policy;
  const ranking = (latest?.rows || []).map(row => ({ ...row, name: companyName(row) }));
  const filtered = filterRanking(ranking, query, tradableOnly);
  const holdings = data?.holdings?.map(row => ({ ...row, name: companyName(row) }));
  const selectedHoldings = holdings?.filter(row => row.book === book);
  const trades = data?.trades?.map(row => ({ ...row, name: companyName(row) }));
  const next = rebalanceEstimate(status, latest, calendar);
  const excess = lastNav ? lastNav.return_since_inception - lastNav.benchmark_return_since_inception : null;
  const weightNav = book === 'strategy' ? lastNav?.nav : lastNav?.benchmark_nav;
  const weights = [...(selectedHoldings || [])].sort((a, b) => b.market_value - a.market_value || a.stock_id.localeCompare(b.stock_id, 'en')).slice(0, 10);
  const strategyHoldings = holdings?.filter(row => row.book === 'strategy');
  const blocked = status?.reference_status === 'BLOCKED';
  const tone = blocked || age.state === 'stale' ? 'bad' : latest?.late || age.state === 'unknown' ? 'warn' : 'good';
  const statusLabel = blocked ? 'BLOCKED · 本次受阻' : age.state === 'stale' ? '資料過期' : age.state === 'unknown' ? '新鮮度未知' : latest?.late ? 'OK · 訊號遲到' : 'OK · 資料正常';
  return <div className={`reference-page${overview ? ' reference-overview' : ''}`}>

    {selectedStock && <StockModal key={`${selectedStock.stock_id}-${latest?.generated_at}`} stock={{ ...selectedStock, ...(latest?.rows.find(r => r.stock_id === selectedStock.stock_id) || {}) }} onClose={() => setSelectedStock(null)} signalDate={latest?.date} identity={latest?.generated_at || 'empty'} holdings={data?.holdings} trades={data?.trades} />}
    <header className="reference-header">
      <div><p className="reference-eyebrow">MarketMamba · 每日研究觀察</p><h1>{overview ? '把每一次選擇，留給時間驗證。' : '參考線'}</h1><p>B190 LightGBM · 每日排名與模擬投組</p></div>
      <button type="button" className="reference-button" onClick={reload} disabled={loading}><RefreshCw size={16} aria-hidden="true" />{loading ? '載入中…' : '重新載入'}</button>
    </header>
    <aside className="reference-warning" role="note"><TriangleAlert size={18} aria-hidden="true" /><div><strong>僅供研究與模擬參考，非投資建議。</strong><br />參考線非 PIT 認證；模擬投組非可執行，不代表真實可成交或經驗證交易績效。不得用於調整前瞻家族。</div></aside>
    {loading && <p role="status" className="reference-empty">正在讀取公開狀態、排名及模擬帳本…</p>}
    <ReadError error={error} />
    {data && <>
      <section className="reference-brief panel" aria-label="今日重點">
        <div className="reference-signal"><span className={`reference-badge ${tone}`} role="status">{statusLabel}</span><p>最新成功訊號日</p><strong>{status.latest_signal_date || '尚無訊號'}</strong><small>模擬估值截至 {status.paper_as_of || '未知'} · {status.paper_status}</small></div>
        <div className="reference-next"><CalendarClock size={24} aria-hidden="true" /><div><span>下次換股 · 預估</span><strong>{next.date || status.pending_open || '未知／尚未建倉'}</strong><small>以既有日曆與最近換股事件推估；非成交承諾</small></div></div>
        {overview && <Link className="reference-button" to="/reference">完整參考線 <ArrowUpRight size={16} aria-hidden="true" /></Link>}
      </section>
      <section className="reference-kpis" aria-label="模擬投組重點">
        {[
          ['策略累積報酬', percent(lastNav?.return_since_inception), `基準 ${percent(lastNav?.benchmark_return_since_inception)}`, lastNav?.return_since_inception],
          ['相對基準超額', percent(excess), '策略減同可交易宇宙等權基準', excess],
          ['策略持股數', strategyHoldings ? number(strategyHoldings.length) : '—', '持股資料不可讀時不推定為零', null],
          ['距下次換股', next.remaining === null ? '—' : `${next.remaining} 交易日`, `截至估值日 ${status.paper_as_of || '未知'} · 預估`, null],
        ].map(([label, value, note, change]) => <article className="panel reference-kpi" key={label}><h2>{label}</h2><strong className={typeof change === 'number' ? change >= 0 ? 'reference-up' : 'reference-down' : ''}>{value}</strong><p>{note}</p></article>)}
      </section>
      <section className="reference-leaders" aria-labelledby="reference-top10">
        <div className="reference-section-heading"><div><h2 id="reference-top10">前 10 名觀察名單</h2><p>最新成功日排名 · {latest?.date || '未知'} · 非買進建議</p></div>{overview && <Link to="/reference#reference-ranks">搜尋完整排名 →</Link>}</div>
        <ReadError error={data.errors.latest} />
        <div className="reference-top-grid">{ranking.slice(0, 10).map(row => <article className="panel reference-stock" key={row.stock_id}><span className="reference-rank">{String(row.rank).padStart(2, '0')}</span><div><strong><StockCode row={row} onOpen={setSelectedStock} /> <span>{row.name || '名稱未提供'}</span></strong><p>秩百分位 {percent(row.percentile)}</p><small className={row.tradable ? 'reference-up' : 'reference-caution'}>{row.tradable ? '符合流動性篩選' : '不符合流動性篩選'}</small></div></article>)}</div>
        {!ranking.length && !data.errors.latest && <p className="reference-empty">尚無可呈現的排名。</p>}
      </section>
      <section className="panel reference-section" aria-labelledby="reference-status">
        <h2 id="reference-status">資料狀態</h2>
        <dl className="reference-facts">
          <div><dt>reference_status</dt><dd>{status.reference_status}{blocked ? ' · 本次受阻' : ''}</dd></div>
          <div><dt>最新成功訊號日</dt><dd>{status.latest_signal_date || '尚無訊號'}</dd></div>
          <div><dt>generated_at</dt><dd>{timestamp(latest?.generated_at)}</dd></div>
          <div><dt>late · 最新訊號是否遲到</dt><dd>{latest ? latest.late === null ? '尚無訊號' : latest.late ? '是（遲到）' : '否（準時）' : '無法判定'}</dd></div>
          <div><dt>過期判定</dt><dd className={age.state !== 'fresh' ? 'reference-caution' : ''}>{age.state === 'stale' ? '資料過期' : age.state === 'fresh' ? '未超過 3 個交易日' : '無法判定（不視為最新）'}{age.sessions !== null && ` · 已過 ${age.sessions} 個交易日`}</dd></div>
          <div><dt>本次讀取時間</dt><dd>{timestamp(checkedAt)}</dd></div>
        </dl>
        {blocked && <p role="alert" className="reference-warning">BLOCKED 原因：{status.reasons.join('、') || '未提供原因'}。下方若有排名，僅為最新成功日的舊訊號，不代表本次成功。</p>}
        <p className="reference-note">過期以台北時間已收盤（13:30）的交易日計，超過 3 日標示資料過期。日曆覆蓋 2026／2027，採契約三份日曆身份；公開包未提供臨時休市與補班實際價格日，遇此情況可能有誤差。身份變更或超出年份即無法判定。頁面不自動更新，請用「重新載入」重算。</p>
      </section>
      {!overview && <section className="panel reference-section" aria-labelledby="reference-ranks">
        <h2 id="reference-ranks">{blocked || age.state !== 'fresh' ? '最近成功日排名' : '今日排名'} <span>{latest?.date || '尚無日期'}</span></h2>
        <ReadError error={data.errors.latest} />
        <p className="reference-note">共 {ranking.length} 檔；percentile 是秩百分位，並非原始預測分數。可交易旗標僅為流動性篩選，不保證成交；缺來源種類數不代表品質保證。</p>
        <div className="reference-searchbar"><label className="reference-search"><Search size={18} aria-hidden="true" /><span className="sr-only">搜尋代號或公司名稱</span><input type="search" placeholder="搜尋代號或公司名稱" value={query} onChange={e => { setQuery(e.target.value); setAllRanks(false); }} /></label><label className="reference-check"><input type="checkbox" checked={tradableOnly} onChange={e => { setTradableOnly(e.target.checked); setAllRanks(false); }} />僅顯示符合可交易篩選</label><span role="status">{filtered.length} 檔符合</span></div>
        {!data.errors.latest && !filtered.length && ranking.length > 0 && <p className="reference-empty">沒有符合條件的股票，請調整搜尋或篩選。</p>}
        {!data.errors.latest && <DataTable onOpen={setSelectedStock} caption="參考排名" rows={allRanks ? filtered : filtered.slice(0, 50)} columns={[
          ['rank', '排名', number], ['stock_id', '代號'], ['name', '名稱'], ['close', '訊號日收盤', number], ['percentile', '秩百分位', percent],
          ['tradable', '可交易旗標', v => v ? '符合篩選' : '不符合'], ['data_gaps', '缺來源種類數', number],
        ]} />}
        {filtered.length > 50 && <button className="reference-button" type="button" aria-expanded={allRanks} onClick={() => setAllRanks(v => !v)}>{allRanks ? '收合為前 50 名' : `展開全部 ${filtered.length} 檔`}</button>}
      </section>}
      <section className="panel reference-section" aria-labelledby="reference-paper">
        <h2 id="reference-paper">模擬投組 <span>{status.paper_status}</span></h2>
        <p>模擬估值截至 {status.paper_as_of || '—'} · 開始日 {status.paper_start_date || '尚未建倉'} · 待成交日 {status.pending_open || '無'}</p>
        <ReadError error={data.errors.nav} />
        {lastNav ? <>
          <dl className="reference-facts">
            <div><dt>策略 NAV · {lastNav.date}</dt><dd>{number(lastNav.nav)} 元</dd></div><div><dt>策略累積報酬</dt><dd>{percent(lastNav.return_since_inception)}</dd></div>
            <div><dt>等權基準 NAV</dt><dd>{number(lastNav.benchmark_nav)} 元</dd></div><div><dt>等權基準累積報酬</dt><dd>{percent(lastNav.benchmark_return_since_inception)}</dd></div>
          </dl>
          <div className="reference-chart" role="img" aria-label={`模擬 NAV 與等權基準，共 ${nav.length} 個收盤估值點；完整數值見下方表格`}>
            <ResponsiveContainer width="100%" height="100%"><ComposedChart data={nav} margin={{ top: 12, right: 16, left: 8, bottom: 8 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="date" stroke="var(--text-secondary)" tick={{ fontSize: 11 }} /><YAxis width={78} stroke="var(--text-secondary)" tickFormatter={v => `${number(v / 10000)}萬`} />
              <Tooltip formatter={number} contentStyle={{ background: 'var(--bg-panel)', borderColor: 'var(--border)', color: 'var(--text-primary)' }} /><Legend />
              <Area type="linear" dataKey="nav" fill="var(--accent-blue)" fillOpacity={0.12} stroke="none" legendType="none" tooltipType="none" isAnimationActive={false} />
              <Line dataKey="nav" name="策略 NAV" stroke="var(--accent-blue)" dot={{ r: 3 }} isAnimationActive={false} connectNulls={false} />
              <Line dataKey="benchmark_nav" name="同可交易宇宙等權基準" stroke="var(--accent-amber)" strokeDasharray="5 4" dot={{ r: 3 }} isAnimationActive={false} connectNulls={false} />
            </ComposedChart></ResponsiveContainer>
          </div>
          {nav.length === 1 && <p className="reference-note">目前只有 1 個收盤估值點，尚無可連接的曲線。</p>}
          <details><summary>NAV 逐日數值</summary><DataTable onOpen={setSelectedStock} caption="每日收盤估值" rows={nav} columns={[
            ['date', '日期'], ['nav', '策略 NAV', number], ['benchmark_nav', '基準 NAV', number], ['return_since_inception', '策略累積報酬', percent], ['benchmark_return_since_inception', '基準累積報酬', percent],
          ]} /></details>
        </> : !data.errors.nav && <p className="reference-empty">尚無 NAV，不推定已建倉或績效為零。</p>}
        {!overview && <>
        <label className="reference-filter">查看帳本 <select value={book} onChange={e => setBook(e.target.value)}><option value="strategy">策略</option><option value="benchmark">等權基準</option></select></label>
        <h3>持股權重前 10 檔</h3>
        <p className="reference-note">持股估值 ÷ 同帳本 NAV，含現金分母；未重新正規化為 100%。NAV 與持股可能在不同發布瞬間讀取。</p>
        {!data.errors.holdings && weightNav > 0 && <div className="reference-weights">{weights.map(row => <div key={row.stock_id}><span>{row.stock_id} {row.name || '名稱未提供'}</span><meter aria-label={`${row.stock_id} ${row.name} 佔 NAV 權重`} min="0" max={Math.max(1, row.market_value / weightNav)} value={row.market_value / weightNav} /><strong>{percent(row.market_value / weightNav)}</strong></div>)}</div>}
        {(!weightNav || !selectedHoldings?.length) && <p className="reference-note">權重資料不足，不推定等權或零持股。</p>}
        <h3>持股表</h3><ReadError error={data.errors.holdings} />
        {!data.errors.holdings && <DataTable onOpen={setSelectedStock} caption={`${bookName(book)}持股`} rows={selectedHoldings} columns={[
          ['stock_id', '代號'], ['name', '公司名稱'], ['shares', '股數（含零股）', number], ['cost_price', '帳本成交成本', number], ['last_price', '最新交易日收盤', number], ['unrealized_return', '帳本未實現', percent], ['market_value', '還原價帳本估值（元）', number],
        ]} />}
        <h3>交易紀錄</h3><ReadError error={data.errors.trades} />
        {!data.errors.trades && <DataTable onOpen={setSelectedStock} caption={`${bookName(book)}模擬交易`} rows={trades?.filter(r => r.book === book)} columns={[
          ['date', '成交日'], ['signal_date', '訊號日'], ['stock_id', '代號'], ['name', '公司名稱'], ['side', '方向', v => v === 'BUY' ? '買入' : '賣出'], ['shares', '股數', number], ['price', '模擬價', number], ['notional', '金額', number], ['commission', '佣金', number], ['tax', '稅', number], ['reason', '原因'],
        ]} />}
        </>}
        {overview && <Link className="reference-button" to="/reference#reference-paper">查看持股與交易紀錄 <ArrowUpRight size={16} aria-hidden="true" /></Link>}
        <p className="reference-note">公開檔未提供現金餘額，持股估值合計不一定等於 NAV。各檔非交易式發布；已檢查狀態／最新日／每日檔一致性，仍無法完全排除跨檔更新期間差異。</p>
      </section>
      {!overview && <section className="panel reference-section" aria-labelledby="reference-model">
        <h2 id="reference-model">模型與模擬假設</h2>
        <p>B190 LightGBM（190 欄），h20 預測 20 日相對強弱；使用 fold2026、seed 17／29／43 秩平均，並非以最新資料重新訓練。模型識別：<span className="reference-id">{latest?.model_id || '尚無資料'}</span></p>
        <p>依公開 policy：本金 {number(policy.initial_capital)} 元，前 {number(policy.top_n)} 檔等權，每 {number(policy.rebalance_sessions)} 個交易日換股，{policy.fractional_shares ? '允許零股' : '不允許零股'}。佣金每邊 {(policy.commission * 100).toFixed(4)}%、賣方稅 {percent(policy.sell_tax)}、滑價每邊 {percent(policy.slippage)}。</p>
        <p>準時訊號於下一交易日開盤模擬成交；遲到／補跑只能於產生後第一個尚未開盤的交易日成交，不回填歷史。缺開盤價不虛構成交；缺收盤價依政策 {policy.missing_price_policy}，以最後收盤模擬退出並計成本，不保證真實可成交。</p>
        <p className="reference-note">成交金額代理：{status.amount_proxy}（還原收盤 × 股數，除息股可能低估）。證據類別：{status.evidence_class}；投組：{policy.evidence_class}。來源修訂、還原價與存續偏差仍存在。</p>
        <a href={`${REFERENCE_URL}status.json`} target="_blank" rel="noreferrer">查看公開資料來源（status.json）</a>
      </section>}
    </>}
  </div>;
}
