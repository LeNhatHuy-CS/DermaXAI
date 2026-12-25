// Cài đặt tài khoản (mọi vai trò): hồ sơ và ảnh đại diện, bảo mật, thông báo, xoá tài khoản.
import { useRef, useState, type FormEvent, type ReactNode } from "react";
import { NavLink, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { User } from "../api/types";
import { Avatar, Button, ConfirmDialog, Field, Icon, PasswordInput, PasswordMeter, Spinner, Switch, passwordScore, useToast } from "../components/ui";
import { ROLE_VI, SEX_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { getLang, setLang, useTheme, type Theme } from "../lib/prefs";
import { t as tr } from "../lib/i18n";

const SECTIONS = [
  { key: "", label: tr("Hồ sơ cá nhân"), icon: "user" },
  { key: "security", label: tr("Bảo mật và đăng nhập"), icon: "shield" },
  { key: "notifications", label: tr("Thông báo"), icon: "bell" },
  { key: "appearance", label: tr("Giao diện và ngôn ngữ"), icon: "monitor" },
  { key: "account", label: tr("Tài khoản"), icon: "settings" },
] as const;

export default function Settings() {
  const { section = "" } = useParams();
  const { user } = useAuth();
  const { toast, node } = useToast();
  if (!user) return null;
  return (
    <main className="main">
      <div className="page-head">
        <div>
          <h1 className="page-title">{tr("Cài đặt tài khoản")}</h1>
          <p className="page-sub">
            {ROLE_VI[user.role]} · {user.email}
          </p>
        </div>
      </div>
      <div className="settings">
        <nav className="settings-nav" aria-label={tr("Mục cài đặt")}>
          {SECTIONS.map((s) => (
            <NavLink key={s.key} to={s.key ? `/settings/${s.key}` : "/settings"} end className="settings-link">
              <Icon name={s.icon} />
              {s.label}
            </NavLink>
          ))}
        </nav>
        <div className="settings-body">
          {section === "" && <ProfileSection user={user} toast={toast} />}
          {section === "security" && <SecuritySection toast={toast} />}
          {section === "notifications" && <NotifySection user={user} toast={toast} />}
          {section === "appearance" && <AppearanceSection />}
          {section === "account" && <AccountSection user={user} />}
        </div>
      </div>
      {node}
    </main>
  );
}

type Toast = (text: string, tone?: "ok" | "error") => void;

function Section({ title, sub, children, footer, danger }: { title: string; sub?: string; children: ReactNode; footer?: ReactNode; danger?: boolean }) {
  return (
    <section className={`set-card ${danger ? "is-danger" : ""}`}>
      <header className="set-card-head">
        <h2>{title}</h2>
        {sub && <p>{sub}</p>}
      </header>
      <div className="set-card-body">{children}</div>
      {footer && <footer className="set-card-foot">{footer}</footer>}
    </section>
  );
}

function ProfileSection({ user, toast }: { user: User; toast: Toast }) {
  const { setUser } = useAuth();
  const p = user.patient_profile;
  const d = user.doctor_profile;
  const initial = {
    full_name: user.full_name,
    phone: p?.phone ?? "",
    date_of_birth: p?.date_of_birth ?? "",
    sex: p?.sex ?? "",
    medical_history: p?.medical_history ?? "",
    specialty: d?.specialty ?? "",
    workplace: d?.workplace ?? "",
  };
  const [form, setForm] = useState(initial);
  const [busy, setBusy] = useState<"save" | "avatar" | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const dirty = JSON.stringify(form) !== JSON.stringify(initial);
  const set = (k: keyof typeof form) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [k]: e.target.value }));

  async function save(e: FormEvent) {
    e.preventDefault();
    if (!form.full_name.trim()) return toast(tr("Họ tên không được để trống"), "error");
    setBusy("save");
    try {
      const body: Record<string, string | null> = { full_name: form.full_name.trim() };
      if (p) Object.assign(body, { phone: form.phone || null, date_of_birth: form.date_of_birth || null, sex: form.sex || null, medical_history: form.medical_history || null });
      if (d) Object.assign(body, { specialty: form.specialty, workplace: form.workplace });
      setUser(await api<User>("/auth/profile", { method: "PUT", body }));
      toast(tr("Đã lưu hồ sơ"));
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  async function upload(file: File | undefined) {
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) return toast(tr("Ảnh đại diện tối đa 2 MB"), "error");
    setBusy("avatar");
    const form = new FormData();
    form.append("file", file);
    try {
      setUser(await api<User>("/auth/avatar", { form }));
      toast(tr("Đã cập nhật ảnh đại diện"));
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setBusy(null);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function removeAvatar() {
    setBusy("avatar");
    try {
      setUser(await api<User>("/auth/avatar", { method: "DELETE" }));
    } finally {
      setBusy(null);
    }
  }

  return (
    <form className="stack" onSubmit={save}>
      <Section title={tr("Ảnh đại diện")} sub={tr("JPG, PNG hoặc WEBP, tối đa 2 MB. Ảnh được cắt vuông và xoá thông tin EXIF.")}>
        <div className="avatar-edit">
          <Avatar user={user} size={72} />
          <div className="row">
            <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(e) => upload(e.target.files?.[0])} />
            <Button type="button" busy={busy === "avatar"} onClick={() => fileRef.current?.click()}>
              <Icon name="camera" /> {user.avatar_url ? tr("Đổi ảnh") : tr("Tải ảnh lên")}
            </Button>
            {user.avatar_url && (
              <Button type="button" variant="ghost" onClick={removeAvatar}>
                {tr("Gỡ ảnh")}
              </Button>
            )}
          </div>
        </div>
      </Section>

      <Section
        title={tr("Thông tin cá nhân")}
        sub={p ? tr("Bác sĩ phụ trách ca của bạn đọc được các thông tin này. Dữ liệu demo là dữ liệu giả.") : undefined}
        footer={
          <>
            <span className="faint small">{tr("Tạo tài khoản ngày")} {dateVi(user.created_at)}</span>
            <div className="row">
              {dirty && (
                <Button type="button" variant="ghost" onClick={() => setForm(initial)}>
                  {tr("Bỏ thay đổi")}
                </Button>
              )}
              <Button variant="primary" type="submit" busy={busy === "save"} disabled={!dirty}>
                {tr("Lưu thay đổi")}
              </Button>
            </div>
          </>
        }
      >
        <div className="form-grid">
          <Field label={tr("Họ tên")}>
            <input className="input" value={form.full_name} onChange={set("full_name")} maxLength={255} required />
          </Field>
          <Field label="Email" hint={tr("Liên hệ quản trị viên để đổi email đăng nhập")}>
            <input className="input" value={user.email} disabled />
          </Field>
          {p && (
            <>
              <Field label={tr("Số điện thoại")}>
                <input className="input" type="tel" value={form.phone} onChange={set("phone")} maxLength={20} />
              </Field>
              <Field label={tr("Ngày sinh")}>
                <input className="input" type="date" value={form.date_of_birth} onChange={set("date_of_birth")} max={new Date().toISOString().slice(0, 10)} />
              </Field>
              <Field label={tr("Giới tính")}>
                <select className="select" value={form.sex} onChange={set("sex")}>
                  <option value="">{tr("Không ghi")}</option>
                  {Object.entries(SEX_VI).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </Field>
              <div className="span-2">
                <Field label={tr("Tiền sử bệnh")}>
                  <textarea className="textarea" value={form.medical_history} onChange={set("medical_history")} placeholder={tr("Dị ứng, bệnh da đã từng mắc, thuốc đang dùng")} />
                </Field>
              </div>
            </>
          )}
          {d && (
            <>
              <Field label={tr("Số chứng chỉ hành nghề")} hint={tr("Chỉ quản trị viên sửa được")}>
                <input className="input" value={d.license_no ?? ""} disabled />
              </Field>
              <Field label={tr("Chuyên khoa")}>
                <input className="input" value={form.specialty} onChange={set("specialty")} maxLength={100} />
              </Field>
              <div className="span-2">
                <Field label={tr("Nơi công tác")}>
                  <input className="input" value={form.workplace} onChange={set("workplace")} maxLength={255} />
                </Field>
              </div>
            </>
          )}
        </div>
      </Section>
    </form>
  );
}

const ACTIVITY_VI: Record<string, string> = {
  login_success: tr("Đăng nhập"),
  login_failed: tr("Đăng nhập sai mật khẩu"),
  login_locked: tr("Tạm khoá do sai nhiều lần"),
  password_change: tr("Đổi mật khẩu"),
  password_reset: tr("Đặt lại mật khẩu qua liên kết"),
  password_reset_request: tr("Yêu cầu đặt lại mật khẩu"),
  logout_all: tr("Đăng xuất mọi thiết bị"),
  profile_update: tr("Sửa hồ sơ"),
  avatar_update: tr("Đổi ảnh đại diện"),
  user_reset_password: tr("Quản trị cấp mật khẩu tạm"),
  user_lock: tr("Quản trị khoá tài khoản"),
  user_unlock: tr("Quản trị mở khoá"),
};

function SecuritySection({ toast }: { toast: Toast }) {
  const { replaceToken, refresh } = useAuth();
  const [pw, setPw] = useState({ old_password: "", new_password: "", confirm: "" });
  const [busy, setBusy] = useState<"pw" | "all" | null>(null);
  const [confirmAll, setConfirmAll] = useState(false);
  const activity = useApi<{ id: number; action: string; created_at: string; ip: string | null }[]>("/auth/activity");
  const mismatch = pw.confirm.length > 0 && pw.confirm !== pw.new_password;
  const ok = pw.old_password && passwordScore(pw.new_password).valid && pw.confirm === pw.new_password;

  async function changePassword(e: FormEvent) {
    e.preventDefault();
    if (!ok) return;
    setBusy("pw");
    try {
      const r = await api<{ access_token: string }>("/auth/password", { method: "PUT", body: { old_password: pw.old_password, new_password: pw.new_password } });
      replaceToken(r.access_token);
      await refresh();
      setPw({ old_password: "", new_password: "", confirm: "" });
      activity.reload();
      toast(tr("Đã đổi mật khẩu. Các thiết bị khác cần đăng nhập lại."));
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  async function logoutAll() {
    setBusy("all");
    try {
      const r = await api<{ access_token: string }>("/auth/logout-all", { method: "POST" });
      replaceToken(r.access_token);
      setConfirmAll(false);
      activity.reload();
      toast(tr("Đã đăng xuất khỏi mọi thiết bị khác"));
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="stack">
      <form onSubmit={changePassword}>
        <Section
          title={tr("Đổi mật khẩu")}
          sub={tr("Sau khi đổi, các thiết bị khác đang đăng nhập sẽ phải đăng nhập lại.")}
          footer={
            <>
              <span />
              <Button variant="primary" type="submit" busy={busy === "pw"} disabled={!ok}>
                {tr("Đổi mật khẩu")}
              </Button>
            </>
          }
        >
          <div className="form-col">
            <Field label={tr("Mật khẩu hiện tại")}>
              <PasswordInput autoComplete="current-password" value={pw.old_password} onChange={(e) => setPw({ ...pw, old_password: e.target.value })} />
            </Field>
            <Field label={tr("Mật khẩu mới")}>
              <PasswordInput autoComplete="new-password" value={pw.new_password} onChange={(e) => setPw({ ...pw, new_password: e.target.value })} />
            </Field>
            <PasswordMeter value={pw.new_password} />
            <Field label={tr("Nhập lại mật khẩu mới")} error={mismatch ? tr("Hai lần nhập không khớp") : null}>
              <PasswordInput autoComplete="new-password" value={pw.confirm} onChange={(e) => setPw({ ...pw, confirm: e.target.value })} />
            </Field>
          </div>
        </Section>
      </form>

      <Section
        title={tr("Phiên đăng nhập")}
        sub={tr("Dùng khi bạn quên đăng xuất trên máy khác hoặc nghi tài khoản bị lộ.")}
        footer={
          <>
            <span />
            <Button onClick={() => setConfirmAll(true)}>
              <Icon name="monitor" /> {tr("Đăng xuất mọi thiết bị khác")}
            </Button>
          </>
        }
      >
        <p className="muted">{tr("Thiết bị này vẫn giữ đăng nhập. Mọi phiên khác kết thúc ngay.")}</p>
      </Section>

      <Section title={tr("Hoạt động gần đây")} sub={tr("20 sự kiện đăng nhập và bảo mật mới nhất của tài khoản.")}>
        {activity.loading && !activity.data ? (
          <Spinner />
        ) : (
          <table className="table table-plain">
            <thead>
              <tr>
                <th>{tr("Sự kiện")}</th>
                <th>{tr("Thời gian")}</th>
                <th>{tr("Địa chỉ IP")}</th>
              </tr>
            </thead>
            <tbody>
              {(activity.data ?? []).map((a) => (
                <tr key={a.id}>
                  <td>
                    <span className={a.action.includes("failed") || a.action.includes("locked") ? "text-danger" : ""}>{ACTIVITY_VI[a.action] ?? a.action}</span>
                  </td>
                  <td className="small">{dateVi(a.created_at, true)}</td>
                  <td className="mono faint">{a.ip ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <ConfirmDialog open={confirmAll} title={tr("Đăng xuất mọi thiết bị khác")} confirmLabel={tr("Đăng xuất")} busy={busy === "all"} onConfirm={logoutAll} onClose={() => setConfirmAll(false)}>
        <p>{tr("Mọi trình duyệt và máy khác đang dùng tài khoản này sẽ phải đăng nhập lại.")}</p>
      </ConfirmDialog>
    </div>
  );
}

function NotifySection({ user, toast }: { user: User; toast: Toast }) {
  const { setUser } = useAuth();
  const s = user.settings ?? { notify_cases: true, notify_account: true, must_change_password: false };
  const [saving, setSaving] = useState<string | null>(null);

  async function change(key: "notify_cases" | "notify_account", value: boolean) {
    setSaving(key);
    try {
      setUser(await api<User>("/auth/settings", { method: "PUT", body: { [key]: value } }));
      toast(tr("Đã lưu"));
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setSaving(null);
    }
  }

  return (
    <Section title={tr("Thông báo trong hệ thống")} sub={tr("Thông báo hiện ở biểu tượng chuông. Bản demo không gửi email hay tin nhắn.")}>
      <div className="switch-list">
        <Switch
          checked={s.notify_cases}
          disabled={saving === "notify_cases"}
          onChange={(v) => change("notify_cases", v)}
          label={tr("Ca khám")}
          hint={user.role === "patient" ? tr("Bác sĩ nhận ca, có kết luận, ca bị huỷ") : tr("Ca mới được giao, bệnh nhân bổ sung ảnh")}
        />
        <Switch
          checked={s.notify_account}
          disabled={saving === "notify_account"}
          onChange={(v) => change("notify_account", v)}
          label={tr("Tài khoản")}
          hint={user.role === "admin" ? tr("Bác sĩ mới đăng ký chờ duyệt") : tr("Tài khoản được duyệt hoặc bị từ chối")}
        />
      </div>
    </Section>
  );
}

function AccountSection({ user }: { user: User }) {
  const { logout } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function remove() {
    setBusy(true);
    setError(null);
    try {
      await api("/auth/delete-account", { body: { password } });
      logout();
      navigate("/login", { replace: true, state: { deleted: true } });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <Section title={tr("Thông tin tài khoản")}>
        <dl className="kv">
          <dt>{tr("Vai trò")}</dt>
          <dd>{ROLE_VI[user.role]}</dd>
          <dt>{tr("Ngày tạo")}</dt>
          <dd>{dateVi(user.created_at)}</dd>
          <dt>{tr("Đăng nhập gần nhất")}</dt>
          <dd>{dateVi(user.last_login_at, true)}</dd>
        </dl>
      </Section>
      <Section
        danger
        title={tr("Xoá tài khoản")}
        sub={tr("Thông tin cá nhân bị xoá và không khôi phục được. Ca khám đã có kết luận được giữ lại ở dạng ẩn danh để bảo toàn hồ sơ y khoa.")}
        footer={
          <>
            <span />
            <Button variant="danger" onClick={() => setOpen(true)}>
              <Icon name="trash" /> {tr("Xoá tài khoản")}
            </Button>
          </>
        }
      >
        <ul className="plain-list muted">
          {user.role === "patient" && <li>{tr("Ca đang chờ bác sĩ nhận sẽ bị huỷ. Không xoá được khi còn ca đang được khám.")}</li>}
          {user.role === "doctor" && <li>{tr("Không xoá được khi còn ca đang khám. Nhờ quản trị viên chuyển ca trước.")}</li>}
          {user.role === "admin" && <li>{tr("Không xoá được nếu đây là quản trị viên cuối cùng.")}</li>}
          <li>{tr("Email đăng nhập được giải phóng để đăng ký lại sau này.")}</li>
        </ul>
      </Section>
      <ConfirmDialog
        open={open}
        title={tr("Xoá tài khoản vĩnh viễn")}
        tone="danger"
        confirmLabel={tr("Xoá tài khoản")}
        busy={busy}
        disabled={!password || typed !== "XOA"}
        onConfirm={remove}
        onClose={() => setOpen(false)}
      >
        <div className="stack">
          <p>{tr("Thao tác này không hoàn tác được. Nhập mật khẩu và gõ XOA để xác nhận.")}</p>
          <Field label={tr("Mật khẩu")}>
            <PasswordInput autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
          </Field>
          <Field label={tr("Gõ XOA")}>
            <input className="input" value={typed} onChange={(e) => setTyped(e.target.value.toUpperCase())} />
          </Field>
          {error && <div className="notice notice-danger">{error}</div>}
        </div>
      </ConfirmDialog>
    </div>
  );
}

function AppearanceSection() {
  const [theme, setTheme] = useTheme();
  const lang = getLang();
  const themes: { v: Theme; label: string; hint: string }[] = [
    { v: "light", label: tr("Sáng"), hint: tr("Nền trắng, hợp phòng sáng") },
    { v: "dark", label: tr("Tối"), hint: tr("Giảm chói khi đọc ảnh lâu") },
    { v: "system", label: tr("Theo hệ thống"), hint: tr("Đổi theo cài đặt của máy") },
  ];
  return (
    <div className="stack">
      <Section title={tr("Giao diện")} sub={tr("Lưu trên trình duyệt này.")}>
        <div className="choice-grid" role="radiogroup" aria-label={tr("Giao diện")}>
          {themes.map((o) => (
            <button key={o.v} role="radio" aria-checked={theme === o.v} className={`choice ${theme === o.v ? "is-on" : ""}`} onClick={() => setTheme(o.v)}>
              <span className={`choice-swatch swatch-${o.v}`} aria-hidden />
              <strong>{o.label}</strong>
              <span className="faint small">{o.hint}</span>
            </button>
          ))}
        </div>
      </Section>
      <Section title={tr("Ngôn ngữ")} sub={tr("Trang sẽ tải lại để đổi ngôn ngữ. Ở bản tiếng Việt, tiêu chí của thang 7 điểm luôn ghi kèm tên gốc tiếng Anh.")}>
        <div className="seg-group" role="radiogroup" aria-label={tr("Ngôn ngữ")}>
          <button role="radio" aria-checked={lang === "vi"} className={lang === "vi" ? "is-on" : ""} onClick={() => setLang("vi")}>Tiếng Việt</button>
          <button role="radio" aria-checked={lang === "en"} className={lang === "en" ? "is-on" : ""} onClick={() => setLang("en")}>English</button>
        </div>
      </Section>
    </div>
  );
}
