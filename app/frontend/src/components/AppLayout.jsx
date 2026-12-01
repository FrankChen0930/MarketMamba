import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { House, ChartLine, Microscope } from 'lucide-react';

const ICON = { size: 15, strokeWidth: 1.75 };
const TABS = [
  { to: '/', icon: <House {...ICON} />, label: '首頁', hint: '參考線總覽與今日重點' },
  { to: '/reference', icon: <ChartLine {...ICON} />, label: '參考線', hint: '研究排名與模擬投組' },
  { to: '/research', icon: <Microscope {...ICON} />, label: '研究紀錄', hint: '靜態歷史實驗與結論' },
];
const CURRENT_PATHS = ['/', '/reference', '/research'];

export default function AppLayout() {
  const { pathname } = useLocation();
  const stopped = !CURRENT_PATHS.some(path => pathname === path || (path === '/research' && pathname.startsWith('/research/')));
  return <div className="app-shell">
    <nav className="topbar">
        <a href="/" className="topbar-brand" style={{ textDecoration: 'none' }}>
          <div className="logo-mark">M</div>
          <div className="brand-text">
            <span className="brand-name">MarketMamba</span>
            <span className="brand-sub">台股研究與模擬參考</span>
          </div>
        </a>

        <div className="nav-tabs" role="navigation" aria-label="主導覽">
          {TABS.map(tab => (
            <NavLink
              key={tab.to} to={tab.to} end={tab.to === '/'}
              aria-label={tab.label}
              title={`${tab.label} — ${tab.hint}`}
              className={({ isActive }) => `nav-tab${isActive ? ' active' : ''}`}
            >
              <span className="tab-icon" aria-hidden="true">{tab.icon}</span>
              <span>{tab.label}</span>
            </NavLink>
          ))}
        </div>

    </nav>
    <main className="page-content">
      {stopped && <aside className="legacy-notice" role="note">此頁已停更，保留歷史內容供對照；資料與行情不代表目前狀態。最新研究排名與模擬投組請見 <NavLink to="/reference">參考線</NavLink>。</aside>}
      <Outlet />
    </main>
  </div>;
}
