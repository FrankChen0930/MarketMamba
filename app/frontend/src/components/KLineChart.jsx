import { useEffect, useRef } from 'react';
import { init, dispose } from 'klinecharts';

const stamp = date => new Date(`${date}T00:00:00+08:00`).getTime();
const ranges = [['3mo', '3 個月', 3], ['6mo', '6 個月', 6], ['1y', '1 年', 12]];

export default function KLineChart({ candles = [], events = [], height = 340, range = '6mo', onRangeChange }) {
  const container = useRef(null);
  useEffect(() => {
    const element = container.current;
    const chart = init(element);
    if (!chart) return undefined;
    const theme = window.matchMedia('(prefers-color-scheme: light)');
    const style = () => {
      const css = getComputedStyle(element);
      const text = css.getPropertyValue('--text-secondary').trim() || '#7b8899';
      const border = css.getPropertyValue('--border').trim() || '#aaa';
      chart.setStyles({
        grid: { horizontal: { color: border }, vertical: { color: border } },
        candle: { bar: { upColor: '#e94363', downColor: '#159b72', upBorderColor: '#e94363', downBorderColor: '#159b72', upWickColor: '#e94363', downWickColor: '#159b72' }, tooltip: { text: { color: text } } },
        indicator: { tooltip: { text: { color: text } } },
        xAxis: { tickText: { color: text }, axisLine: { color: border } },
        yAxis: { tickText: { color: text }, axisLine: { color: border } },
      });
    };
    style(); theme.addEventListener('change', style);
    chart.createIndicator({ name: 'MA', calcParams: [5, 20, 60] }, false, { id: 'candle_pane' });
    chart.createIndicator('VOL', false, { height: 65 });
    // Keep the full series for MA60 warmup, then set the visible range.
    chart.applyNewData(candles.map(c => ({ ...c, timestamp: stamp(c.date) })));
    if (candles.length) {
      const cutoff = new Date(stamp(candles.at(-1).date));
      cutoff.setMonth(cutoff.getMonth() - ranges.find(r => r[0] === range)[2]);
      const visible = candles.filter(c => stamp(c.date) >= cutoff.getTime()).length;
      if (visible) chart.setBarSpace(Math.max(2, (element.clientWidth - 70) / visible));
    }
    const grouped = new Map();
    for (const e of events) grouped.set(e.date, [...(grouped.get(e.date) || []), e.label]);
    for (const [date, labels] of grouped) {
      const candle = candles.find(c => c.date === date);
      if (candle) chart.createOverlay({ name: 'simpleAnnotation', lock: true,
        points: [{ timestamp: stamp(date), value: candle.low }], extendData: labels.join('／'),
        styles: { text: { color: '#a05b00', backgroundColor: '#fff3cd' }, line: { color: '#b58013' } } });
    }
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(element);
    return () => { resize.disconnect(); theme.removeEventListener('change', style); dispose(element); };
  }, [candles, events, range]);
  return <section aria-label="原始價日 K 與成交量">
    <div className="stock-chart-controls"><span>日 K · MA5/20/60 · 成交量</span><div>{ranges.map(([key, label]) => <button type="button" key={key} aria-pressed={range === key} onClick={() => onRangeChange?.(key)}>{label}</button>)}</div></div>
    <div ref={container} style={{ height, width: '100%', touchAction: 'none' }} />
    {!candles.length && <p role="status">— 暫無 K 線，行情端點可能休眠或讀取失敗。</p>}
    <p className="reference-note">可拖曳、滾輪或雙指縮放；紅漲綠跌。標記僅表示訊號／模擬交易日期，不代表原始價成交。</p>
  </section>;
}
