import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { Button, Field, PasswordInput, PasswordMeter, Tabs, passwordScore } from "../components/ui";
import { AuthShell } from "./Login";
import { t as tr } from "../lib/i18n";

type Kind = "patient" | "doctor";

export default function Register() {
  const navigate = useNavigate();
  const [kind, setKind] = useState<Kind>("patient");
  const [form, setForm] = useState<Record<string, string>>({ sex: "" });
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: string) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [k]: e.target.value }));

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!passwordScore(form.password ?? "").valid) return setError(tr("Mật khẩu cần ít nhất 8 ký tự, có cả chữ và số"));
    if (form.password !== form.password2) return setError(tr("Hai lần nhập mật khẩu không khớp"));
    setBusy(true);
    try {
      if (kind === "patient") {
        await api("/auth/register", {
          body: {
            email: form.email,
            password: form.password,
            full_name: form.full_name,
            date_of_birth: form.date_of_birth || null,
            sex: form.sex || null,
            phone: form.phone || null,
          },
        });
        navigate("/login", { replace: true });
      } else {
        await api("/auth/register-doctor", {
          body: {
            email: form.email,
            password: form.password,
            full_name: form.full_name,
            license_no: form.license_no,
            specialty: form.specialty,
            workplace: form.workplace,
          },
        });
        setDone(tr("Đã gửi đăng ký. Tài khoản bác sĩ cần quản trị duyệt trước khi đăng nhập được."));
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthShell wide>
      <form className="auth-card" onSubmit={submit}>
        <div className="auth-title">
          <h1>
            {tr("Tạo")} <span className="hl">{tr("tài khoản")}</span>
          </h1>
          <p className="muted">{tr("Mọi bệnh nhân trong hệ thống demo là người giả.")}</p>
        </div>
        <Tabs<Kind>
          value={kind}
          onChange={(k) => {
            setKind(k);
            setDone(null);
          }}
          items={[
            { value: "patient", label: tr("Bệnh nhân") },
            { value: "doctor", label: tr("Bác sĩ") },
          ]}
        />
        {done ? (
          <div className="notice notice-info">{done}</div>
        ) : (
          <>
            <Field label={tr("Họ tên")}>
              <input className="input" value={form.full_name ?? ""} onChange={set("full_name")} required />
            </Field>
            <Field label="Email">
              <input className="input" type="email" value={form.email ?? ""} onChange={set("email")} required />
            </Field>
            <Field label={tr("Mật khẩu")}>
              <PasswordInput autoComplete="new-password" value={form.password ?? ""} onChange={set("password")} required />
            </Field>
            <PasswordMeter value={form.password ?? ""} />
            <Field label={tr("Nhập lại mật khẩu")} error={form.password2 && form.password2 !== form.password ? tr("Hai lần nhập không khớp") : null}>
              <PasswordInput autoComplete="new-password" value={form.password2 ?? ""} onChange={set("password2")} required />
            </Field>
            {kind === "patient" ? (
              <div className="form-grid">
                <Field label={tr("Ngày sinh")}>
                  <input className="input" type="date" value={form.date_of_birth ?? ""} onChange={set("date_of_birth")} />
                </Field>
                <Field label={tr("Giới tính")}>
                  <select className="select" value={form.sex} onChange={set("sex")}>
                    <option value="">{tr("Chọn")}</option>
                    <option value="male">{tr("Nam")}</option>
                    <option value="female">{tr("Nữ")}</option>
                    <option value="other">{tr("Khác")}</option>
                  </select>
                </Field>
                <Field label={tr("Số điện thoại (tuỳ chọn)")}>
                  <input className="input" value={form.phone ?? ""} onChange={set("phone")} />
                </Field>
              </div>
            ) : (
              <>
                <Field label={tr("Số chứng chỉ hành nghề")}>
                  <input className="input" value={form.license_no ?? ""} onChange={set("license_no")} required />
                </Field>
                <div className="form-grid">
                  <Field label={tr("Chuyên khoa")}>
                    <input className="input" value={form.specialty ?? ""} onChange={set("specialty")} required placeholder={tr("Da liễu")} />
                  </Field>
                  <Field label={tr("Nơi công tác")}>
                    <input className="input" value={form.workplace ?? ""} onChange={set("workplace")} required />
                  </Field>
                </div>
              </>
            )}
            {error && <div className="notice notice-danger">{error}</div>}
            <Button variant="primary" type="submit" busy={busy}>
              {kind === "patient" ? tr("Tạo tài khoản bệnh nhân") : tr("Gửi đăng ký bác sĩ")}
            </Button>
          </>
        )}
        <p className="auth-alt">
          {tr("Đã có tài khoản?")} <Link to="/login">{tr("Đăng nhập")}</Link>
        </p>
      </form>
    </AuthShell>
  );
}
