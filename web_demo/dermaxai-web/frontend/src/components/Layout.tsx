import { useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { Notification } from "../api/types";
import { DISCLAIMER, ROLE_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { Avatar, Icon, PrefToggles, type IconName } from "./ui";
import CommandPalette from "./CommandPalette";
import { t as tr } from "../lib/i18n";

type NavItem = { to: string; label: string; icon: IconName; end?: boolean };
type NavGroup = { title?: string; items: NavItem[] };

const NAV: Record<string, NavGroup[]> = {
  patient: [{ items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/patient", label: tr("Ca của tôi"), icon: "cases", end: true }, { to: "/patient/cases/new", label: tr("Gửi ca mới"), icon: "plus" }, { to: "/patient/record", label: tr("Hồ sơ của tôi"), icon: "record" }] }],
  doctor: [
    { items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/doctor", label: tr("Danh sách ca"), icon: "cases", end: true }, { to: "/records", label: tr("Hồ sơ bệnh án"), icon: "record" }, { to: "/demo-cases", label: tr("Ca mẫu Derm7pt"), icon: "samples" }] },
    { title: tr("Nghiên cứu"), items: [{ to: "/models", label: tr("So sánh mô hình"), icon: "models" }, { to: "/stats", label: tr("Thống kê"), icon: "stats" }] },
  ],
  admin: [
    { items: [{ to: "/dashboard", label: tr("Tổng quan"), icon: "home" }, { to: "/admin/users", label: tr("Người dùng"), icon: "users" }, { to: "/admin/cases", label: tr("Ca khám"), icon: "folder" }, { to: "/records", label: tr("Hồ sơ bệnh án"), icon: "record" }, { to: "/admin/audit", label: tr("Nhật ký"), icon: "audit" }] },
    { title: tr("Nghiên cứu"), items: [{ to: "/demo-cases", label: tr("Ca mẫu Derm7pt"), icon: "samples" }, { to: "/models", label: tr("So sánh mô hình"), icon: "models" }, { to: "/stats", label: tr("Thống kê"), icon: "stats" }] },
  ],
};

export function Brand({ to = "/" }: { to?: string }) {
  return (
    <Link to={to} className="brand">
      <img src={`${import.meta.env.BASE_URL}favicon.svg`} width={24} height={24} alt="" />
      <span>DermaXAI</span>
    </Link>
  );
}

export function Disclaimer() {
  return <div className="disclaimer">{tr(DISCLAIMER)}</div>;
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
                      <span>{n.title}</span>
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
            <Icon name="user" /> Hồ sơ cá nhân
          </Link>
          <Link role="menuitem" className="menu-item" to="/settings/security" onClick={close}>
            <Icon name="shield" /> Bảo mật và đăng nhập
          </Link>
          <Link role="menuitem" className="menu-item" to="/settings/notifications" onClick={close}>
            <Icon name="bell" /> Tuỳ chọn thông báo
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
            <Icon name="logout" /> Đăng xuất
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
              {group.items.map((item) => (
                <NavLink key={item.to} to={item.to} end={item.end} className="side-link">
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
          <p className="appbar-note">
            <Icon name="info" size={14} />
            <span>{tr(DISCLAIMER)}</span>
          </p>
          <div className="appbar-right">
            <PrefToggles />
            <NotificationMenu />
            <UserMenu />
          </div>
        </header>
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
