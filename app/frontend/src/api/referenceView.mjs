import names from './referenceNames.json' with { type: 'json' };
import { freshness } from './referenceContract.mjs';

export function companyName(row) {
  return (typeof row.name === 'string' ? row.name.trim() : '') || names[row.stock_id] || '';
}

export function filterRanking(rows, query, tradableOnly) {
  const text = query.trim().toLocaleLowerCase('zh-TW');
  return rows.filter(row => (!tradableOnly || row.tradable) &&
    (!text || `${row.stock_id} ${companyName(row)}`.toLocaleLowerCase('zh-TW').includes(text)));
}

// This is an estimate from the last ledger event, not a scheduled execution.
// Calendar identity is checked by the same fail-closed freshness contract.
export function rebalanceEstimate(status, latest, calendar) {
  const unknown = { date: null, remaining: null };
  if (!status?.last_rebalance_date || !status.paper_as_of || !Number.isInteger(status.policy?.rebalance_sessions) || status.policy.rebalance_sessions <= 0) return unknown;
  const asOf = new Date(`${status.paper_as_of}T14:00:00+08:00`);
  if (freshness(latest, calendar, asOf).state === 'unknown') return unknown;
  const start = status.last_rebalance_date;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(start) || start > status.paper_as_of) return unknown;
  const cursor = new Date(`${start}T00:00:00Z`);
  if (!Number.isFinite(cursor.getTime()) || cursor.toISOString().slice(0, 10) !== start) return unknown;
  const closures = new Set(calendar.closures);
  const isSession = date => ![0, 6].includes(date.getUTCDay()) && !closures.has(date.toISOString().slice(0, 10));
  if (!calendar.supported_years.includes(cursor.getUTCFullYear()) || !isSession(cursor)) return unknown;
  let count = 0;
  let remaining = 0;
  while (count < status.policy.rebalance_sessions) {
    cursor.setUTCDate(cursor.getUTCDate() + 1);
    if (!calendar.supported_years.includes(cursor.getUTCFullYear())) return unknown;
    if (isSession(cursor)) {
      count++;
      if (cursor.toISOString().slice(0, 10) > status.paper_as_of) remaining++;
    }
  }
  const date = cursor.toISOString().slice(0, 10);
  if (date <= status.paper_as_of) return unknown;
  return { date, remaining };
}
