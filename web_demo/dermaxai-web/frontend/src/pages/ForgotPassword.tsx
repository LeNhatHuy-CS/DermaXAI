// Quên mật khẩu và đặt lại mật khẩu bằng liên kết dùng một lần (hết hạn sau 30 phút).
import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { Button, Field, PasswordInput, PasswordMeter, Spinner, passwordScore } from "../components/ui";
import { AuthShell } from "./Login";
import { t as tr, tServer } from "../lib/i18n";

export function ForgotPassword() {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState<{ message: string; demo_reset_url?: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setSent(await api("/auth/forgot-password", { body: { email: email.trim() } }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthShell>
      <form className="auth-card" onSubmit={submit}>
        <div className="auth-title">
          <h1>{tr("Quên mật khẩu")}</h1>
          <p className="muted">{tr("Nhập email đã đăng ký. Liên kết đặt lại có hiệu lực 30 phút và chỉ dùng được một lần.")}</p>
        </div>
        {sent ? (
          <>
            <div className="notice notice-ok">{tServer(sent.message)}</div>
            {sent.demo_reset_url ? (
              <div className="notice notice-info">
                {tr("Bản demo chưa nối máy chủ email nên liên kết hiện ngay tại đây:")} <Link to={sent.demo_reset_url}>{tr("Đặt lại mật khẩu")}</Link>
              </div>
            ) : (
              <p className="muted small">{tr("Bản demo chưa nối máy chủ email. Quản trị viên xem liên kết trong nhật ký máy chủ, hoặc cấp mật khẩu tạm cho bạn.")}</p>
            )}
          </>
        ) : (
          <>
            <Field label="Email">
              <input className="input" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus />
            </Field>
            {error && <div className="notice notice-danger">{error}</div>}
            <Button variant="primary" type="submit" busy={busy} disabled={!email}>
              {tr("Gửi liên kết đặt lại")}
            </Button>
          </>
        )}
        <p className="auth-alt">
          <Link to="/login">{tr("Quay lại đăng nhập")}</Link>
        </p>
      </form>
    </AuthShell>
  );
}

export function ResetPassword() {
  const [params] = useSearchParams();
  const token = params.get("token") ?? "";
  const navigate = useNavigate();
  const [check, setCheck] = useState<{ email?: string; error?: string } | null>(null);
  const [pw, setPw] = useState("");
  const [pw2, setPw2] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return setCheck({ error: tr("Thiếu mã đặt lại mật khẩu") });
    api<{ email: string }>(`/auth/reset-password/${encodeURIComponent(token)}`)
      .then((r) => setCheck({ email: r.email }))
      .catch((e) => setCheck({ error: (e as Error).message }));
  }, [token]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api("/auth/reset-password", { body: { token, new_password: pw } });
      navigate("/login", { replace: true, state: { reset: true } });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const ok = passwordScore(pw).valid && pw === pw2;
  return (
    <AuthShell>
      <form className="auth-card" onSubmit={submit}>
        <div className="auth-title">
          <h1>{tr("Đặt mật khẩu mới")}</h1>
          {check?.email && <p className="muted">{tr("Tài khoản")} {check.email}</p>}
        </div>
        {!check ? (
          <Spinner label={tr("Đang kiểm tra liên kết")} />
        ) : check.error ? (
          <>
            <div className="notice notice-danger">{check.error}</div>
            <Link to="/forgot-password" className="btn btn-primary btn-md">
              {tr("Yêu cầu liên kết mới")}
            </Link>
          </>
        ) : (
          <>
            <Field label={tr("Mật khẩu mới")}>
              <PasswordInput autoComplete="new-password" value={pw} onChange={(e) => setPw(e.target.value)} autoFocus />
            </Field>
            <PasswordMeter value={pw} />
            <Field label={tr("Nhập lại mật khẩu mới")} error={pw2 && pw2 !== pw ? tr("Hai lần nhập không khớp") : null}>
              <PasswordInput autoComplete="new-password" value={pw2} onChange={(e) => setPw2(e.target.value)} />
            </Field>
            {error && <div className="notice notice-danger">{error}</div>}
            <Button variant="primary" type="submit" busy={busy} disabled={!ok}>
              {tr("Lưu mật khẩu mới")}
            </Button>
          </>
        )}
        <p className="auth-alt">
          <Link to="/login">{tr("Quay lại đăng nhập")}</Link>
        </p>
      </form>
    </AuthShell>
  );
}
