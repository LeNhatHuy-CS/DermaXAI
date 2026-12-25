import { useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { Notification } from "../api/types";
import { DISCLAIMER, ROLE_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { Avatar, Icon, PrefToggles, type IconName } from "./ui";
import CommandPalette from "./CommandPalette";
import { t as tr, tServer } from "../lib/i18n";

/** cases: danh sách ca của vai trò đó, vẫn sáng khi đang mở một ca bên trong. */
type NavItem = { to: string; label: string; icon: IconName; end?: boolean; cases?: boolean };
type NavGroup = { title?: string; items: NavItem[] };

const NAV: Record<string, NavGroup[]> = {
  patient: [{ items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/patient", label: tr("Ca của tôi"), icon: "cases", end: true, cases: true }, { to: "/patient/cases/new", label: tr("Gửi ca mới"), icon: "plus" }, { to: "/patient/record", label: tr("Hồ sơ của tôi"), icon: "record" }] }],
  doctor: [
    { items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/doctor", label: tr("Danh sách ca"), icon: "cases", end: true, cases: true }, { to: "/records", label: tr("Hồ sơ bệnh án"), icon: "record" }, { to: "/demo-cases", label: tr("Ca mẫu Derm7pt"), icon: "samples" }] },
    { title: tr("Nghiên cứu"), items: [{ to: "/models", label: tr("So sánh mô hình"), icon: "models" }, { to: "/stats", label: tr("Thống kê"), icon: "stats" }] },
  ],
  admin: [
    { items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/admin/users", label: tr("Người dùng"), icon: "users" }, { to: "/admin/cases", label: tr("Ca khám"), icon: "folder", cases: true }, { to: "/records", label: tr("Hồ sơ bệnh án"), icon: "record" }, { to: "/admin/audit", label: tr("Nhật ký"), icon: "audit" }] },
    { title: tr("Nghiên cứu"), items: [{ to: "/demo-cases", label: tr("Ca mẫu Derm7pt"), icon: "samples" }, { to: "/models", label: tr("So sánh mô hình"), icon: "models" }, { to: "/stats", label: tr("Thống kê"), icon: "stats" }] },
  ],
};

/** Một ô lục giác bo góc và vị trí bảy ô: [x, y, sắc độ], 0 là ô giữa, 1 đến 4 từ sáng tới đậm. */
const LOGO_CELL = "M-2.6 -9.5Q0 -11 2.6 -9.5L6.93 -7Q9.53 -5.5 9.53 -2.5L9.53 2.5Q9.53 5.5 6.93 7L2.6 9.5Q0 11 -2.6 9.5L-6.93 7Q-9.53 5.5 -9.53 2.5L-9.53 -2.5Q-9.53 -5.5 -6.93 -7Z";
const LOGO_CELLS = [[21.12, 13.16, 1], [42.88, 13.16, 2], [10.25, 32, 2], [53.75, 32, 3], [21.12, 50.84, 3], [42.88, 50.84, 4], [32, 32, 0]] as const;

/** Logo: bảy ô tổ ong là 7 tiêu chí soi da (giống mạng sắc tố), ô giữa khác màu là vùng tổn thương.
    Màu đổi theo nền, xem .logo trong clinic.css. Bản tĩnh cho thẻ trình duyệt: public/favicon.svg. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg className="logo" viewBox="0 0 64 64" width={size} height={size} aria-hidden>
      {LOGO_CELLS.map(([x, y, tone]) => (
        <path key={`${x} ${y}`} d={LOGO_CELL} transform={`translate(${x} ${y})`} fill={`var(--logo-${tone})`} />
      ))}
    </svg>
  );
}

export function Brand({ to = "/", size }: { to?: string; size?: number }) {
  return (
    <Link to={to} className="brand">
      <Logo size={size} />
      <span>
        Derma<b>XAI</b>
      </span>
    </Link>
  );
}

/** Dải cảnh báo ở đầu mọi trang (B.1): luôn hiện đủ chữ, kể cả trên điện thoại. */
export function Disclaimer() {
  return (
    <p className="disclaimer">
      <Icon name="info" size={14} />
      <span>{tr(DISCLAIMER)}</span>
    </p>
  );
}

/** Đóng khi bấm ra ngoài hoặc nhấn Esc. */
function useDismiss(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && close();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);
  return ref;
}

function NotificationMenu() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<{ items: Notification[]; unread: number } | null>(null);
  const close = useCallback(() => setOpen(false), []);
  const ref = useDismiss(open, close);

  const load = useCallback((limit = 1) => api<{ items: Notification[]; unread: number }>("/notifications", { query: { limit } }).then(setData).catch(() => undefined), []);
  useEffect(() => {
    load();
    const t = setInterval(() => load(), 30000);
    return () => clearInterval(t);
  }, [load, location.pathname]);
  useEffect(() => {
    if (open) load(8);
  }, [open, load]);

  function go(n: Notification) {
    if (!n.is_read) api(`/notifications/${n.id}/read`, { method: "POST" }).then(() => load(8)).catch(() => undefined);
    setOpen(false);
    if (n.case_id) navigate(user?.role === "patient" ? `/patient/cases/${n.case_id}` : `/doctor/cases/${n.case_id}`);
  }

  const unread = data?.unread ?? 0;
  return (
    <div className="pop-anchor" ref={ref}>
      <button className="icon-btn" aria-label={tr("Thông báo, {n} chưa đọc", { n: unread })} aria-expanded={open} title={tr("Thông báo")} onClick={() => setOpen(!open)}>
        <Icon name="bell" size={18} />
        {unread > 0 && <span className="dot-count">{unread > 99 ? "99+" : unread}</span>}
      </button>
      {open && (
        <div className="popover popover-notif" role="dialog" aria-label={tr("Thông báo")}>
          <div className="popover-head">
            <strong>{tr("Thông báo")}</strong>
            {unread > 0 && (
              <button className="link-btn" onClick={() => api("/notifications/read-all", { method: "POST" }).then(() => load(8))}>
                {tr("Đánh dấu đã đọc")}
              </button>
            )}
          </div>
          {!data || data.items.length === 0 ? (
            <p className="popover-empty">{tr("Chưa có thông báo")}</p>
          ) : (
            <ul className="pop-notifs">
              {data.items.map((n) => (
                <li key={n.id}>
                  <button className={n.is_read ? "" : "is-unread"} onClick={() => go(n)}>
                    <span className="notif-dot" aria-hidden />
                    <span className="pop-notif-text">
                      <span>{tServer(n.title)}</span>
                      <span className="faint small">{dateVi(n.created_at, true)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          <Link className="popover-foot" to="/notifications" onClick={close}>
            {tr("Xem tất cả")}
          </Link>
        </div>
      )}
    </div>
  );
}

function UserMenu() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const ref = useDismiss(open, close);
  if (!user) return null;
  return (
    <div className="pop-anchor" ref={ref}>
      <button className="user-btn" aria-expanded={open} aria-haspopup="menu" onClick={() => setOpen(!open)}>
        <Avatar user={user} size={28} />
        <span className="user-btn-name">{user.full_name}</span>
        <Icon name="chevron" size={14} />
      </button>
      {open && (
        <div className="popover popover-menu" role="menu">
          <div className="menu-who">
            <Avatar user={user} size={36} />
            <div>
              <strong>{user.full_name}</strong>
              <span className="faint small">{user.email}</span>
            </div>
          </div>
          <div className="menu-sep" />
          <Link role="menuitem" className="menu-item" to="/settings" onClick={close}>
            <Icon name="user" /> {tr("Hồ sơ cá nhân")}
          </Link>
          <Link role="menuitem" className="menu-item" to="/settings/security" onClick={close}>
            <Icon name="shield" /> {tr("Bảo mật và đăng nhập")}
          </Link>
          <Link role="menuitem" className="menu-item" to="/settings/notifications" onClick={close}>
            <Icon name="bell" /> {tr("Tuỳ chọn thông báo")}
          </Link>
          <div className="menu-sep" />
          <button
            role="menuitem"
            className="menu-item"
            onClick={() => {
              logout();
              navigate("/login");
            }}
          >
            <Icon name="logout" /> {tr("Đăng xuất")}
          </button>
        </div>
      )}
    </div>
  );
}

/** Khung cho trang cần đăng nhập: thanh bên theo vai trò, thanh trên có thông báo và menu tài khoản. */
export default function Layout() {
  const { user } = useAuth();
  const location = useLocation();
  const [navOpen, setNavOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  useEffect(() => setNavOpen(false), [location.pathname]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!user) return null;
  const mustChange = user.settings?.must_change_password && !location.pathname.startsWith("/settings");
  const home = "/dashboard";
  const inCase = /^\/(doctor|patient)\/cases\/\d+/.test(location.pathname);

  return (
    <div className={`app ${navOpen ? "nav-open" : ""}`}>
      <aside className="sidebar" aria-label={tr("Điều hướng chính")}>
        <div className="sidebar-head">
          <Brand to={home} />
        </div>
        <nav className="side-nav">
          {NAV[user.role].map((group, i) => (
            <div className="side-group" key={i}>
              {group.title && <div className="side-title">{group.title}</div>}
              {group.items.filter((item) => item.to !== "/demo-cases" || user.demo_mode !== false).map((item) => (
                <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => `side-link ${isActive || (item.cases && inCase) ? "active" : ""}`}>
                  <Icon name={item.icon} />
                  <span>{item.label}</span>
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <NavLink to="/settings" className="side-link">
            <Icon name="settings" />
            <span>{tr("Cài đặt tài khoản")}</span>
          </NavLink>
          <p className="side-note">{tr("Bản demo khoá luận ·")} {ROLE_VI[user.role]}</p>
        </div>
      </aside>
      <div className="scrim" onClick={() => setNavOpen(false)} aria-hidden />
      <div className="app-main">
        <header className="appbar">
          <button className="icon-btn nav-toggle" aria-label={tr("Mở menu")} onClick={() => setNavOpen(true)}>
            <Icon name="menu" size={18} />
          </button>
          <button className="quick-search" onClick={() => setPaletteOpen(true)} aria-label={tr("Tìm nhanh")}>
            <Icon name="search" size={15} />
            <span>{tr("Tìm ca, hồ sơ, trang…")}</span>
            <kbd>Ctrl K</kbd>
          </button>
          <div className="appbar-right">
            <PrefToggles />
            <NotificationMenu />
            <UserMenu />
          </div>
        </header>
        <Disclaimer />
        {mustChange && (
          <div className="banner banner-warn">
            <Icon name="key" />
            <span>{tr("Tài khoản đang dùng mật khẩu tạm do quản trị viên cấp. Hãy đổi mật khẩu.")}</span>
            <Link to="/settings/security">{tr("Đổi mật khẩu")}</Link>
          </div>
        )}
        <Outlet />
      </div>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}
