import type React from "react";
import * as L from "lucide-react";
import ThemeSwitch from "./ThemeSwitch";
// Thành phần giao diện dùng chung. Mọi trang chỉ dùng các thành phần và class CSS ở đây (styles.css).
import { useEffect, useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { useImage } from "../lib/hooks";
import { getLang, setLang } from "../lib/prefs";
import { CLASS_SHORT_VI, CLASSES, CONCEPT_ORDER, USER_STATUS_VI, caseStatus, pct } from "../i18n/vi";
import { t as tr } from "../lib/i18n";

type Variant = "primary" | "secondary" | "ghost" | "danger" | "danger-solid";

export function Button({
  variant = "secondary",
  size = "md",
  busy = false,
  className = "",
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: "sm" | "md"; busy?: boolean }) {
  return (
    <button
      className={`btn btn-${variant} btn-${size} ${busy ? "is-busy" : ""} ${className}`}
      disabled={busy || rest.disabled}
      {...rest}
    >
      {busy && <span className="spinner spinner-inline" aria-hidden />}
      {children}
    </button>
  );
}

export function Badge({ tone = "neutral", children }: { tone?: "neutral" | "info" | "ok" | "warn" | "danger" | "accent"; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

const STATUS_TONE: Record<string, "neutral" | "info" | "ok" | "warn" | "danger" | "accent"> = {
  pending: "warn",
  assigned: "info",
  analyzed: "accent",
  reviewing: "accent",
  finalized: "ok",
  cancelled: "neutral",
};

export function StatusBadge({ status, patient = false }: { status: string; patient?: boolean }) {
  return <Badge tone={STATUS_TONE[status] ?? "neutral"}>{caseStatus(status, patient)}</Badge>;
}

export function UserStatusBadge({ status }: { status: string }) {
  const tone = status === "active" ? "ok" : status === "pending" ? "warn" : status === "locked" ? "danger" : "neutral";
  return <Badge tone={tone}>{USER_STATUS_VI[status] ?? status}</Badge>;
}

export function Spinner({ label = tr("Đang tải") }: { label?: string }) {
  return (
    <div className="state state-loading" role="status">
      <span className="spinner" aria-hidden />
      <span>{label}</span>
    </div>
  );
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="state state-error" role="alert">
      <span>{message}</span>
      {onRetry && (
        <Button size="sm" onClick={onRetry}>
          {tr("Thử lại")}
        </Button>
      )}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state state-empty">
      <strong>{title}</strong>
      {children && <span>{children}</span>}
    </div>
  );
}

export function Panel({ title, actions, children, className = "", flush = false }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; flush?: boolean }) {
  return (
    <section className={`panel ${flush ? "panel-flush" : ""} ${className}`}>
      {(title || actions) && (
        <header className="panel-head">
          {title && <h2 className="panel-title">{title}</h2>}
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function PageHeader({ title, sub, actions }: { title: ReactNode; sub?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1 className="page-title">{title}</h1>
        {sub && <p className="page-sub">{sub}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  );
}

export function Field({ label, hint, error, children }: { label: string; hint?: string; error?: string | null; children: ReactNode }) {
  return (
    <label className={`field ${error ? "has-error" : ""}`}>
      <span className="field-label">{label}</span>
      {children}
      {hint && !error && <span className="field-hint">{hint}</span>}
      {error && <span className="field-error">{error}</span>}
    </label>
  );
}

/** Dấu hiệu riêng của sản phẩm: 7 ô của thang 7 điểm, ô đậm = nhóm đã xác minh. */
export function ChecklistMeter({ verified, size = "md" }: { verified: Record<string, string> | string[] | number; size?: "sm" | "md" }) {
  const set = typeof verified === "number" ? null : new Set(Array.isArray(verified) ? verified : Object.keys(verified));
  const count = typeof verified === "number" ? verified : set!.size;
  return (
    <span className={`meter meter-${size}`} title={tr("Đã xác minh {n}/7 nhóm khái niệm", { n: count })} aria-label={tr("Đã xác minh {n}/7 nhóm khái niệm", { n: count })}>
      {CONCEPT_ORDER.map((g, i) => (
        <i key={g} className={(set ? set.has(g) : i < count) ? "on" : ""} />
      ))}
      <b>{count}/7</b>
    </span>
  );
}

/** 5 thanh xác suất, lớp cao nhất in đậm (mục 8). */
export function ProbBars({ probabilities, color = "var(--ga)", compact = false, highlight }: { probabilities: Record<string, number>; color?: string; compact?: boolean; highlight?: string | null }) {
  const best = CLASSES.reduce((a, b) => (probabilities[b] > probabilities[a] ? b : a), CLASSES[0]);
  const rows = [...CLASSES].sort((a, b) => probabilities[b] - probabilities[a]);
  return (
    <div className={`probs ${compact ? "probs-compact" : ""}`}>
      {rows.map((c) => (
        <div key={c} className={`prob ${c === best ? "is-best" : ""} ${highlight === c ? "is-truth" : ""}`}>
          <span className="prob-label">
            {compact ? c : CLASS_SHORT_VI[c]}
            {!compact && <em>{c}</em>}
          </span>
          <span className="prob-track">
            <span className="prob-fill" style={{ width: `${Math.max(probabilities[c] * 100, 0.4)}%`, background: color }} />
          </span>
          <span className="prob-value">{pct(probabilities[c])}</span>
        </div>
      ))}
    </div>
  );
}

export function AuthImage({ path, alt, className = "", onClick }: { path: string | null; alt: string; className?: string; onClick?: () => void }) {
  const { src, failed } = useImage(path);
  if (failed) return <div className={`img-ph ${className}`}>{tr("Không tải được ảnh")}</div>;
  if (!src) return <div className={`img-ph is-loading ${className}`} aria-label={tr("Đang tải ảnh")} />;
  return <img src={src} alt={alt} className={className} onClick={onClick} style={onClick ? { cursor: "zoom-in" } : undefined} />;
}

export function Modal({ title, open, onClose, children, footer, wide = false }: { title: string; open: boolean; onClose: () => void; children: ReactNode; footer?: ReactNode; wide?: boolean }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className={`modal ${wide ? "modal-wide" : ""}`} role="dialog" aria-modal="true" aria-label={title} onMouseDown={(e) => e.stopPropagation()}>
        <header className="modal-head">
          <h2>{title}</h2>
          <button className="icon-btn" onClick={onClose} aria-label={tr("Đóng")}>
            <Icon name="x" />
          </button>
        </header>
        <div className="modal-body">{children}</div>
        {footer && <footer className="modal-foot">{footer}</footer>}
      </div>
    </div>
  );
}

export function Lightbox({ path, onClose }: { path: string | null; onClose: () => void }) {
  return (
    <Modal title={tr("Ảnh phóng to")} open={!!path} onClose={onClose} wide>
      {path && <AuthImage path={path} alt={tr("Ảnh phóng to")} className="lightbox-img" />}
    </Modal>
  );
}

export function Tabs<T extends string>({ value, onChange, items }: { value: T; onChange: (v: T) => void; items: { value: T; label: ReactNode }[] }) {
  return (
    <div className="tabs" role="tablist">
      {items.map((it) => (
        <button key={it.value} type="button" role="tab" aria-selected={value === it.value} className={`tab ${value === it.value ? "is-active" : ""}`} onClick={() => onChange(it.value)}>
          {it.label}
        </button>
      ))}
    </div>
  );
}

export function Pager({ page, pageSize, total, onPage }: { page: number; pageSize: number; total: number; onPage: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  if (pages <= 1) return null;
  return (
    <div className="pager">
      <Button size="sm" variant="ghost" disabled={page <= 1} onClick={() => onPage(page - 1)}>
        {tr("Trước")}
      </Button>
      <span>
        {tr("Trang {page}/{pages} · {total} dòng", { page, pages, total })}
      </span>
      <Button size="sm" variant="ghost" disabled={page >= pages} onClick={() => onPage(page + 1)}>
        {tr("Sau")}
      </Button>
    </div>
  );
}

/** Thông báo ngắn ở góc màn hình. */
export function useToast() {
  const [msg, setMsg] = useState<{ text: string; tone: "ok" | "error" } | null>(null);
  useEffect(() => {
    if (!msg) return;
    const t = setTimeout(() => setMsg(null), 3200);
    return () => clearTimeout(t);
  }, [msg]);
  const node = msg ? <div className={`toast toast-${msg.tone}`} role="status">{msg.text}</div> : null;
  return { toast: (text: string, tone: "ok" | "error" = "ok") => setMsg({ text, tone }), node };
}

const ICONS = {
  x: L.X, bell: L.Bell, check: L.Check, upload: L.Upload, arrow: L.ArrowRight, back: L.ArrowLeft,
  history: L.History, reset: L.RotateCcw, user: L.UserRound, logout: L.LogOut, flask: L.FlaskConical,
  info: L.Info, play: L.Play, shuffle: L.Shuffle, cases: L.ClipboardList, samples: L.Images, models: L.BrainCircuit,
  stats: L.ChartColumn, users: L.Users, folder: L.FolderOpen, audit: L.ScrollText, settings: L.Settings,
  chevron: L.ChevronDown, left: L.ChevronLeft, right: L.ChevronRight, menu: L.Menu, shield: L.ShieldCheck,
  key: L.KeyRound, camera: L.Camera, trash: L.Trash2, eye: L.Eye, eyeOff: L.EyeOff, search: L.Search, plus: L.Plus,
  edit: L.Pencil, lock: L.Lock, unlock: L.LockOpen, more: L.MoreHorizontal, alert: L.CircleAlert, monitor: L.Monitor,
  mail: L.Mail, file: L.FileText, sort: L.ArrowUpDown, ok: L.CircleCheck, panel: L.PanelLeft, activity: L.Activity,
  steth: L.Stethoscope, book: L.BookOpen, sun: L.Sun, moon: L.Moon, globe: L.Globe, printer: L.Printer,
  download: L.Download, sheet: L.FileSpreadsheet, doc: L.FileText, record: L.NotebookPen, keyboard: L.Keyboard, calendar: L.CalendarDays, home: L.LayoutDashboard, inbox: L.Inbox,
} satisfies Record<string, L.LucideIcon>;
export type IconName = keyof typeof ICONS;

/** Một bộ icon nét (lucide), cỡ 16, nét 1.5 cho toàn ứng dụng. */
export function Icon({ name, size = 16 }: { name: IconName | string; size?: number }) {
  const C = ICONS[name as IconName] ?? L.Info;
  return <C size={size} strokeWidth={1.5} aria-hidden className="icon" />;
}

/** Ảnh đại diện; chưa có ảnh thì hiện chữ cái đầu của họ và tên. */
export function Avatar({ user, size = 32 }: { user: { full_name: string; avatar_url?: string | null }; size?: number }) {
  const { src } = useImage(user.avatar_url ?? null);
  const words = user.full_name.replace(/\(.*?\)/g, "").replace(/^(BS|ThS|TS|PGS)\.\s*/i, "").trim().split(/\s+/).filter(Boolean);
  const initials = (words.length > 1 ? words[0][0] + words[words.length - 1][0] : words[0]?.slice(0, 2) ?? "?").toUpperCase();
  return (
    <span className="avatar" style={{ width: size, height: size, fontSize: Math.round(size * 0.38) }} aria-hidden>
      {src ? <img src={src} alt="" /> : initials}
    </span>
  );
}

/** Ô mật khẩu có nút hiện / ẩn. */
export function PasswordInput(props: React.InputHTMLAttributes<HTMLInputElement>) {
  const [show, setShow] = useState(false);
  return (
    <div className="input-wrap">
      <input {...props} className="input" type={show ? "text" : "password"} />
      <button type="button" className="input-addon" onClick={() => setShow(!show)} aria-label={show ? tr("Ẩn mật khẩu") : tr("Hiện mật khẩu")} title={show ? tr("Ẩn mật khẩu") : tr("Hiện mật khẩu")}>
        <Icon name={show ? "eyeOff" : "eye"} />
      </button>
    </div>
  );
}

/** Độ mạnh mật khẩu: 0–4, kèm điều kiện tối thiểu của máy chủ (8 ký tự, có chữ và số). */
export function passwordScore(pw: string) {
  const valid = pw.length >= 8 && /[A-Za-zÀ-ỹ]/.test(pw) && /\d/.test(pw);
  let score = 0;
  if (pw.length >= 8) score++;
  if (pw.length >= 12) score++;
  if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  return { valid, score: valid ? Math.max(score, 1) : 0 };
}

export function PasswordMeter({ value }: { value: string }) {
  if (!value) return <span className="field-hint">{tr("Ít nhất 8 ký tự, có cả chữ và số")}</span>;
  const { valid, score } = passwordScore(value);
  const label = !valid ? tr("Chưa đủ: cần 8 ký tự, có chữ và số") : ["", tr("Tạm được"), tr("Khá"), tr("Tốt"), tr("Mạnh")][score];
  return (
    <div className="pw-meter" data-score={score}>
      <div className="pw-bars">{[1, 2, 3, 4].map((i) => <i key={i} className={i <= score ? "on" : ""} />)}</div>
      <span>{label}</span>
    </div>
  );
}

/** Công tắc bật / tắt. */
export function Switch({ checked, onChange, label, hint, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string; disabled?: boolean }) {
  return (
    <label className="switch-row">
      <span>
        <span className="switch-label">{label}</span>
        {hint && <span className="field-hint">{hint}</span>}
      </span>
      <button type="button" role="switch" aria-checked={checked} disabled={disabled} className={`switch ${checked ? "is-on" : ""}`} onClick={() => onChange(!checked)}>
        <i />
      </button>
    </label>
  );
}

/** Hộp xác nhận cho thao tác cần cân nhắc. */
export function ConfirmDialog({ open, title, children, confirmLabel, tone = "primary", busy, onConfirm, onClose, disabled }: {
  open: boolean; title: string; children: ReactNode; confirmLabel: string; tone?: "primary" | "danger"; busy?: boolean; disabled?: boolean; onConfirm: () => void; onClose: () => void;
}) {
  return (
    <Modal title={title} open={open} onClose={onClose} footer={
      <>
        <Button variant="ghost" onClick={onClose}>{tr("Huỷ")}</Button>
        <Button variant={tone === "danger" ? "danger-solid" : "primary"} busy={busy} disabled={disabled} onClick={onConfirm}>{confirmLabel}</Button>
      </>
    }>
      {children}
    </Modal>
  );
}

/** Nút chuyển sáng / tối và Việt / Anh, dùng ở thanh trên và trang công khai. */
export function LangToggle() {
  const lang = getLang();
  return (
    <button className="lang-btn" title={tr("Đổi ngôn ngữ")} aria-label={tr("Đổi ngôn ngữ")} onClick={() => setLang(lang === "vi" ? "en" : "vi")}>
      <Icon name="globe" size={14} /> {lang === "vi" ? "EN" : "VI"}
    </button>
  );
}

/** Hai đường cong trắng mảnh trên dải xanh (trang giới thiệu, đăng nhập). */
export function HeroArcs() {
  return (
    <svg className="ym-hero-arcs" viewBox="0 0 600 520" aria-hidden>
      <path d="M190 20 C 60 160, 60 360, 190 500" />
      <path d="M250 60 C 150 180, 150 340, 250 460" />
    </svg>
  );
}

export function PrefToggles() {
  return (
    <div className="pref-toggles">
      <ThemeSwitch />
      <LangToggle />
    </div>
  );
}
