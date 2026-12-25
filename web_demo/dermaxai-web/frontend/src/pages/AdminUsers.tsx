// S-12 Quản lý người dùng: tạo / sửa / khoá / xoá mọi vai trò, duyệt bác sĩ, cấp mật khẩu tạm, lọc và sắp xếp.
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api/client";
import { crumpleToTrash } from "../lib/crumple";
import type { User } from "../api/types";
import {
  Avatar, Button, ConfirmDialog, Empty, ErrorBox, Field, Icon, Modal, PageHeader, Pager, PasswordInput, PasswordMeter, Spinner,
  UserStatusBadge, passwordScore, useToast,
} from "../components/ui";
import { ROLE_VI, SEX_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { t as tr, tServer } from "../lib/i18n";

interface UserPage {
  items: User[];
  total: number;
  page: number;
  page_size: number;
  counts: { status: Record<string, number>; role: Record<string, number> };
}
interface UserDetail extends User {
  cases_as_patient: number;
  cases_as_doctor: number;
  delete_blocker: string | null;
}

const STATUS_TABS = [
  { value: "", label: tr("Tất cả") },
  { value: "pending", label: tr("Chờ duyệt") },
  { value: "active", label: tr("Hoạt động") },
  { value: "locked", label: tr("Đã khoá") },
  { value: "deleted", label: tr("Đã xoá") },
];
const SORTS = { newest: tr("Mới tạo trước"), oldest: tr("Cũ trước"), name: tr("Tên A–Z"), last_login: tr("Đăng nhập gần đây") };

function genPassword() {
  const chars = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  const a = new Uint32Array(12);
  crypto.getRandomValues(a);
  const s = Array.from(a, (n) => chars[n % chars.length]).join("");
  return s.slice(0, 10) + String(10 + (a[0] % 90));
}

export default function AdminUsers() {
  const { user: me } = useAuth();
  const [status, setStatus] = useState("");
  const [role, setRole] = useState("");
  const [sort, setSort] = useState<keyof typeof SORTS>("newest");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [temp, setTemp] = useState<{ name: string; password: string } | null>(null);
  const [confirm, setConfirm] = useState<{ kind: "lock" | "unlock" | "delete" | "reset" | "reject"; user: User } | null>(null);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const { toast, node } = useToast();
  const { data, error, loading, reload } = useApi<UserPage>("/admin/users", { status, role, q: query, sort, page, page_size: 20 });

  useEffect(() => {
    const t = setTimeout(() => {
      setQuery(q.trim());
      setPage(1);
    }, 300);
    return () => clearTimeout(t);
  }, [q]);

  async function run(key: string, fn: () => Promise<unknown>, done?: string) {
    setBusy(key);
    try {
      await fn();
      if (done) toast(done);
      await reload();
      return true;
    } catch (e) {
      toast((e as Error).message, "error");
      return false;
    } finally {
      setBusy(null);
    }
  }

  async function doConfirm() {
    if (!confirm) return;
    const u = confirm.user;
    if (confirm.kind === "delete") {
      // đóng hộp xác nhận, vò hàng thành cục giấy ném vào thùng rác trong lúc gọi API xoá
      setConfirm(null);
      setEditing(null);
      const row = document.querySelector<HTMLElement>(`tr[data-uid="${u.id}"]`);
      const [anim, ok] = await Promise.all([
        crumpleToTrash(row),
        api(`/admin/users/${u.id}`, { method: "DELETE" }).then(() => true, (e: Error) => (toast(e.message, "error"), false)),
      ]);
      if (ok) {
        toast(tr("Đã xoá tài khoản"));
        await reload();
      }
      anim();
      return;
    }
    const map = {
      lock: () => api(`/admin/users/${u.id}`, { method: "PATCH", body: { status: "locked" } }),
      unlock: () => api(`/admin/users/${u.id}`, { method: "PATCH", body: { status: "active" } }),
      delete: () => api(`/admin/users/${u.id}`, { method: "DELETE" }),
      reject: () => api(`/admin/doctors/${u.id}/reject`, { body: { reason } }),
      reset: async () => {
        const out = await api<{ temporary_password: string }>(`/admin/users/${u.id}`, { method: "PATCH", body: { reset_password: true } });
        setTemp({ name: u.full_name, password: out.temporary_password });
      },
    };
    const done = { lock: tr("Đã khoá {name}", { name: u.full_name }), unlock: tr("Đã mở khoá {name}", { name: u.full_name }), delete: tr("Đã xoá tài khoản"), reject: tr("Đã từ chối đăng ký"), reset: undefined };
    if (await run("confirm", map[confirm.kind], done[confirm.kind])) {
      setConfirm(null);
      setReason("");
    }
  }

  const counts = data?.counts.status ?? {};
  const totalAll = Object.entries(counts).filter(([k]) => k !== "deleted").reduce((s, [, n]) => s + n, 0);

  return (
    <main className="main">
      <PageHeader
        title={tr("Người dùng")}
        sub={data ? tr("{a} tài khoản · {d} bác sĩ · {p} bệnh nhân · {q} quản trị", { a: totalAll, d: data.counts.role.doctor ?? 0, p: data.counts.role.patient ?? 0, q: data.counts.role.admin ?? 0 }) : undefined}
        actions={
          <Button variant="primary" onClick={() => setCreating(true)}>
            <Icon name="plus" /> {tr("Thêm người dùng")}
          </Button>
        }
      />

      <div className="seg-tabs" role="tablist">
        {STATUS_TABS.map((t) => (
          <button key={t.value} role="tab" aria-selected={status === t.value} className={status === t.value ? "is-active" : ""} onClick={() => { setStatus(t.value); setPage(1); }}>
            {t.label}
            <span className="num">{t.value ? counts[t.value] ?? 0 : totalAll}</span>
          </button>
        ))}
      </div>

      <section className="panel panel-flush">
        <div className="toolbar">
          <div className="search">
            <Icon name="search" />
            <input className="input" placeholder={tr("Tìm theo tên hoặc email")} value={q} onChange={(e) => setQ(e.target.value)} aria-label={tr("Tìm người dùng")} />
          </div>
          <select className="select select-auto" value={role} onChange={(e) => { setRole(e.target.value); setPage(1); }} aria-label={tr("Lọc vai trò")}>
            <option value="">{tr("Mọi vai trò")}</option>
            {Object.entries(ROLE_VI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <select className="select select-auto" value={sort} onChange={(e) => setSort(e.target.value as keyof typeof SORTS)} aria-label={tr("Sắp xếp")}>
            {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </div>
        {error && <ErrorBox message={error} onRetry={reload} />}
        {loading && !data ? (
          <Spinner />
        ) : !data || data.items.length === 0 ? (
          <Empty title={tr("Không có người dùng phù hợp")}>{query ? tr("Thử từ khoá khác hoặc bỏ bộ lọc.") : null}</Empty>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Người dùng")}</th>
                  <th>{tr("Vai trò")}</th>
                  <th>{tr("Trạng thái")}</th>
                  <th>{tr("Đăng nhập gần nhất")}</th>
                  <th>{tr("Ngày tạo")}</th>
                  <th aria-label={tr("Thao tác")} />
                </tr>
              </thead>
              <tbody>
                {data.items.map((u) => (
                  <tr key={u.id} data-uid={u.id} className="is-clickable" onClick={() => u.status !== "deleted" && setEditing(u.id)}>
                    <td>
                      <div className="user-cell">
                        <Avatar user={u} size={32} />
                        <div>
                          <strong>{u.full_name}{u.id === me?.id && <span className="faint"> {tr("(bạn)")}</span>}</strong>
                          <span className="faint small">{u.email}</span>
                        </div>
                      </div>
                    </td>
                    <td>
                      {ROLE_VI[u.role]}
                      {u.doctor_profile?.specialty && <div className="faint small">{u.doctor_profile.specialty}</div>}
                    </td>
                    <td><UserStatusBadge status={u.status} /></td>
                    <td className="faint small">{u.last_login_at ? <span className="mono">{dateVi(u.last_login_at, true)}</span> : tr("Chưa đăng nhập")}</td>
                    <td className="mono faint small">{dateVi(u.created_at)}</td>
                    <td className="cell-actions" onClick={(e) => e.stopPropagation()}>
                      {u.status === "pending" ? (
                        <div className="row">
                          <Button size="sm" variant="primary" busy={busy === `approve-${u.id}`} onClick={() => run(`approve-${u.id}`, () => api(`/admin/doctors/${u.id}/approve`, { method: "POST" }), tr("Đã duyệt {name}", { name: u.full_name }))}>
                            {tr("Duyệt")}
                          </Button>
                          <Button size="sm" onClick={() => setConfirm({ kind: "reject", user: u })}>{tr("Từ chối")}</Button>
                        </div>
                      ) : u.status !== "deleted" ? (
                        <RowMenu
                          items={[
                            { label: tr("Xem và sửa"), icon: "edit", onClick: () => setEditing(u.id) },
                            { label: tr("Cấp mật khẩu tạm"), icon: "key", onClick: () => setConfirm({ kind: "reset", user: u }) },
                            ...(u.id === me?.id ? [] : [
                              u.status === "locked"
                                ? { label: tr("Mở khoá"), icon: "unlock", onClick: () => setConfirm({ kind: "unlock", user: u }) }
                                : { label: tr("Khoá tài khoản"), icon: "lock", onClick: () => setConfirm({ kind: "lock", user: u }) },
                              { label: tr("Xoá tài khoản"), icon: "trash", danger: true, onClick: () => setConfirm({ kind: "delete", user: u }) },
                            ]),
                          ]}
                        />
                      ) : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pager page={data.page} pageSize={data.page_size} total={data.total} onPage={setPage} />}
      </section>

      {creating && (
        <CreateUser
          onClose={() => setCreating(false)}
          onCreated={(u, pw) => {
            setCreating(false);
            reload();
            toast(tr("Đã tạo tài khoản {name}", { name: u.full_name }));
            if (pw) setTemp({ name: u.full_name, password: pw });
          }}
        />
      )}
      {editing !== null && (
        <EditUser
          id={editing}
          isMe={editing === me?.id}
          onClose={() => setEditing(null)}
          onSaved={() => { reload(); toast(tr("Đã lưu thay đổi")); }}
          onAction={(kind, u) => setConfirm({ kind, user: u })}
        />
      )}

      <ConfirmDialog
        open={!!confirm}
        title={
          confirm?.kind === "delete" ? tr("Xoá tài khoản") : confirm?.kind === "lock" ? tr("Khoá tài khoản") : confirm?.kind === "unlock" ? tr("Mở khoá tài khoản") : confirm?.kind === "reject" ? tr("Từ chối đăng ký bác sĩ") : tr("Cấp mật khẩu tạm")
        }
        tone={confirm?.kind === "delete" || confirm?.kind === "lock" || confirm?.kind === "reject" ? "danger" : "primary"}
        confirmLabel={confirm?.kind === "delete" ? tr("Xoá") : confirm?.kind === "lock" ? tr("Khoá") : confirm?.kind === "unlock" ? tr("Mở khoá") : confirm?.kind === "reject" ? tr("Từ chối") : tr("Cấp mật khẩu")}
        busy={busy === "confirm"}
        disabled={confirm?.kind === "reject" && !reason.trim()}
        onConfirm={doConfirm}
        onClose={() => { setConfirm(null); setReason(""); }}
      >
        {confirm?.kind === "delete" && <p>{tr("Thông tin cá nhân của")} <strong>{confirm.user.full_name}</strong> {tr("bị xoá vĩnh viễn. Ca đã có kết luận được giữ ở dạng ẩn danh. Không hoàn tác được.")}</p>}
        {confirm?.kind === "lock" && <p><strong>{confirm.user.full_name}</strong> {tr("bị đăng xuất ngay và không đăng nhập được cho tới khi mở khoá.")}</p>}
        {confirm?.kind === "unlock" && <p><strong>{confirm.user.full_name}</strong> {tr("đăng nhập lại được.")}</p>}
        {confirm?.kind === "reset" && <p>{tr("Mật khẩu cũ của")} <strong>{confirm.user.full_name}</strong> {tr("hết hiệu lực. Mật khẩu tạm chỉ hiện một lần; người dùng được nhắc đổi ở lần đăng nhập sau.")}</p>}
        {confirm?.kind === "reject" && (
          <Field label={tr("Lý do (gửi cho người đăng ký)")}>
            <textarea className="textarea" value={reason} onChange={(e) => setReason(e.target.value)} placeholder={tr("Ví dụ: số chứng chỉ hành nghề không khớp")} autoFocus />
          </Field>
        )}
      </ConfirmDialog>

      <Modal title={tr("Mật khẩu tạm")} open={!!temp} onClose={() => setTemp(null)} footer={<Button variant="primary" onClick={() => setTemp(null)}>{tr("Đã ghi lại")}</Button>}>
        {temp && (
          <div className="stack">
            <p>{tr("Gửi mật khẩu này cho")} {temp.name} {tr("qua kênh an toàn. Mật khẩu chỉ hiện một lần.")}</p>
            <div className="copy-box">
              <code className="mono">{temp.password}</code>
              <Button size="sm" onClick={() => navigator.clipboard.writeText(temp.password).then(() => toast(tr("Đã sao chép")))}>{tr("Sao chép")}</Button>
            </div>
          </div>
        )}
      </Modal>
      {node}
    </main>
  );
}

function RowMenu({ items }: { items: { label: string; icon: string; danger?: boolean; onClick: () => void }[] }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), []);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && close();
    const k = (e: KeyboardEvent) => e.key === "Escape" && close();
    document.addEventListener("mousedown", h);
    document.addEventListener("keydown", k);
    return () => { document.removeEventListener("mousedown", h); document.removeEventListener("keydown", k); };
  }, [open, close]);
  return (
    <div className="pop-anchor" ref={ref}>
      <button className="icon-btn" aria-label={tr("Thao tác")} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="more" />
      </button>
      {open && (
        <div className="popover popover-menu popover-right" role="menu">
          {items.map((it) => (
            <button key={it.label} role="menuitem" className={`menu-item ${it.danger ? "is-danger" : ""}`} onClick={() => { setOpen(false); it.onClick(); }}>
              <Icon name={it.icon} /> {it.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

const EMPTY = { role: "doctor", full_name: "", email: "", password: "", license_no: "", specialty: "", workplace: "", date_of_birth: "", sex: "", phone: "", must_change_password: true };

function CreateUser({ onClose, onCreated }: { onClose: () => void; onCreated: (u: User, shownPassword: string | null) => void }) {
  const [f, setF] = useState(EMPTY);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = (k: keyof typeof EMPTY) => (e: { target: { value: string } }) => setF((x) => ({ ...x, [k]: e.target.value }));
  const ok = f.full_name.trim() && f.email.trim() && passwordScore(f.password).valid;

  async function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!ok) return;
    setBusy(true);
    setError(null);
    try {
      const body: Record<string, unknown> = { role: f.role, full_name: f.full_name.trim(), email: f.email.trim(), password: f.password, must_change_password: f.must_change_password };
      if (f.role === "doctor") Object.assign(body, { license_no: f.license_no || null, specialty: f.specialty || null, workplace: f.workplace || null });
      if (f.role === "patient") Object.assign(body, { date_of_birth: f.date_of_birth || null, sex: f.sex || null, phone: f.phone || null });
      const u = await api<User>("/admin/users", { body });
      onCreated(u, f.must_change_password ? f.password : null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal title={tr("Thêm người dùng")} open onClose={onClose} wide footer={<><Button variant="ghost" onClick={onClose}>{tr("Huỷ")}</Button><Button variant="primary" busy={busy} disabled={!ok} onClick={() => submit()}>{tr("Tạo tài khoản")}</Button></>}>
      <form className="stack" onSubmit={submit}>
        <div className="seg-group" role="radiogroup" aria-label={tr("Vai trò")}>
          {(["doctor", "patient", "admin"] as const).map((r) => (
            <button type="button" key={r} role="radio" aria-checked={f.role === r} className={f.role === r ? "is-on" : ""} onClick={() => setF({ ...f, role: r })}>
              {ROLE_VI[r]}
            </button>
          ))}
        </div>
        <div className="form-grid">
          <Field label={tr("Họ tên")}><input className="input" value={f.full_name} onChange={set("full_name")} autoFocus /></Field>
          <Field label="Email"><input className="input" type="email" value={f.email} onChange={set("email")} /></Field>
          {f.role === "doctor" && (
            <>
              <Field label={tr("Số chứng chỉ hành nghề")}><input className="input" value={f.license_no} onChange={set("license_no")} /></Field>
              <Field label={tr("Chuyên khoa")}><input className="input" value={f.specialty} onChange={set("specialty")} placeholder={tr("Da liễu")} /></Field>
              <div className="span-2"><Field label={tr("Nơi công tác")}><input className="input" value={f.workplace} onChange={set("workplace")} /></Field></div>
            </>
          )}
          {f.role === "patient" && (
            <>
              <Field label={tr("Ngày sinh")}><input className="input" type="date" value={f.date_of_birth} onChange={set("date_of_birth")} /></Field>
              <Field label={tr("Giới tính")}>
                <select className="select" value={f.sex} onChange={set("sex")}>
                  <option value="">{tr("Không ghi")}</option>
                  {Object.entries(SEX_VI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select>
              </Field>
              <Field label={tr("Số điện thoại")}><input className="input" value={f.phone} onChange={set("phone")} /></Field>
            </>
          )}
        </div>
        <div className="field">
          <div className="spread">
            <span className="field-label">{tr("Mật khẩu ban đầu")}</span>
            <button type="button" className="link-btn" onClick={() => setF({ ...f, password: genPassword() })}>{tr("Tạo ngẫu nhiên")}</button>
          </div>
          <PasswordInput autoComplete="new-password" value={f.password} onChange={set("password")} />
          <PasswordMeter value={f.password} />
        </div>
        <label className="check">
          <input type="checkbox" checked={f.must_change_password} onChange={(e) => setF({ ...f, must_change_password: e.target.checked })} />
          <span>{tr("Yêu cầu đổi mật khẩu ở lần đăng nhập đầu")}</span>
        </label>
        {f.role === "patient" && <p className="faint small">{tr("Bệnh nhân trong hệ thống demo là người giả.")}</p>}
        {error && <div className="notice notice-danger">{error}</div>}
        <button type="submit" hidden />
      </form>
    </Modal>
  );
}

function EditUser({ id, isMe, onClose, onSaved, onAction }: { id: number; isMe: boolean; onClose: () => void; onSaved: () => void; onAction: (k: "lock" | "unlock" | "delete" | "reset", u: User) => void }) {
  const { data: u, error, reload } = useApi<UserDetail>(`/admin/users/${id}`);
  const [f, setF] = useState<Record<string, string> | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!u) return;
    setF({
      full_name: u.full_name, email: u.email,
      license_no: u.doctor_profile?.license_no ?? "", specialty: u.doctor_profile?.specialty ?? "", workplace: u.doctor_profile?.workplace ?? "",
      date_of_birth: u.patient_profile?.date_of_birth ?? "", sex: u.patient_profile?.sex ?? "", phone: u.patient_profile?.phone ?? "",
    });
  }, [u]);
  const set = (k: string) => (e: { target: { value: string } }) => setF((x) => x && { ...x, [k]: e.target.value });

  async function save() {
    if (!u || !f) return;
    setBusy(true);
    setErr(null);
    try {
      const body: Record<string, unknown> = { full_name: f.full_name, email: f.email };
      if (u.doctor_profile) Object.assign(body, { license_no: f.license_no, specialty: f.specialty, workplace: f.workplace });
      if (u.patient_profile) Object.assign(body, { date_of_birth: f.date_of_birth || null, sex: f.sex || null, phone: f.phone || null });
      await api(`/admin/users/${u.id}`, { method: "PATCH", body });
      await reload();
      onSaved();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal title={tr("Thông tin người dùng")} open onClose={onClose} wide footer={<><Button variant="ghost" onClick={onClose}>{tr("Đóng")}</Button><Button variant="primary" busy={busy} onClick={save} disabled={!f}>{tr("Lưu thay đổi")}</Button></>}>
      {error ? (
        <ErrorBox message={error} />
      ) : !u || !f ? (
        <Spinner />
      ) : (
        <div className="stack">
          <div className="user-head">
            <Avatar user={u} size={48} />
            <div>
              <strong>{u.full_name}</strong>
              <div className="row small muted">
                {ROLE_VI[u.role]} <UserStatusBadge status={u.status} />
              </div>
            </div>
            <dl className="kv kv-inline">
              <dt>{tr("Ngày tạo")}</dt><dd>{dateVi(u.created_at)}</dd>
              <dt>{tr("Đăng nhập")}</dt><dd>{dateVi(u.last_login_at, true)}</dd>
              <dt>{tr("Số ca")}</dt><dd className="num">{u.role === "doctor" ? u.cases_as_doctor : u.cases_as_patient}</dd>
            </dl>
          </div>
          <div className="form-grid">
            <Field label={tr("Họ tên")}><input className="input" value={f.full_name} onChange={set("full_name")} /></Field>
            <Field label={tr("Email đăng nhập")}><input className="input" type="email" value={f.email} onChange={set("email")} /></Field>
            {u.doctor_profile && (
              <>
                <Field label={tr("Số chứng chỉ hành nghề")}><input className="input" value={f.license_no} onChange={set("license_no")} /></Field>
                <Field label={tr("Chuyên khoa")}><input className="input" value={f.specialty} onChange={set("specialty")} /></Field>
                <div className="span-2"><Field label={tr("Nơi công tác")}><input className="input" value={f.workplace} onChange={set("workplace")} /></Field></div>
                {u.doctor_profile.reject_reason && <div className="span-2 notice notice-danger">{tr("Lý do từ chối:")} {u.doctor_profile.reject_reason}</div>}
              </>
            )}
            {u.patient_profile && (
              <>
                <Field label={tr("Ngày sinh")}><input className="input" type="date" value={f.date_of_birth} onChange={set("date_of_birth")} /></Field>
                <Field label={tr("Giới tính")}>
                  <select className="select" value={f.sex} onChange={set("sex")}>
                    <option value="">{tr("Không ghi")}</option>
                    {Object.entries(SEX_VI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                  </select>
                </Field>
                <Field label={tr("Số điện thoại")}><input className="input" value={f.phone} onChange={set("phone")} /></Field>
              </>
            )}
          </div>
          {err && <div className="notice notice-danger">{err}</div>}
          <div className="danger-zone">
            <div>
              <strong>{tr("Quyền truy cập")}</strong>
              <p className="muted small">{u.delete_blocker ? tr("Chưa xoá được: {reason}", { reason: tServer(u.delete_blocker) }) : tr("Khoá để chặn đăng nhập tạm thời, xoá để ẩn danh hoá vĩnh viễn.")}</p>
            </div>
            <div className="row">
              <Button size="sm" onClick={() => onAction("reset", u)}><Icon name="key" /> {tr("Mật khẩu tạm")}</Button>
              {!isMe && u.status !== "pending" && u.status !== "rejected" && (
                <Button size="sm" onClick={() => onAction(u.status === "locked" ? "unlock" : "lock", u)}>
                  <Icon name={u.status === "locked" ? "unlock" : "lock"} /> {u.status === "locked" ? tr("Mở khoá") : tr("Khoá")}
                </Button>
              )}
              {!isMe && (
                <Button size="sm" variant="danger" disabled={!!u.delete_blocker} onClick={() => onAction("delete", u)}>
                  <Icon name="trash" /> {tr("Xoá")}
                </Button>
              )}
            </div>
          </div>
        </div>
      )}
    </Modal>
  );
}
