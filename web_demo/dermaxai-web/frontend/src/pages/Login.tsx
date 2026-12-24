import { useState, type FormEvent, type ReactNode } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Button, Field, Icon, PasswordInput } from "../components/ui";
import { homeFor, useAuth } from "../lib/auth";
import { t as tr } from "../lib/i18n";

/** Khung thật nằm ở AuthLayout (route cha); giữ hàm này để các trang cũ không phải đổi. */
export function AuthShell({ children }: { children: ReactNode; wide?: boolean }) {
  return <>{children}</>;
}

export default function Login() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const state = (location.state ?? {}) as { deleted?: boolean; reset?: boolean };
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [remember, setRemember] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const user = await login(email.trim(), password, remember);
      navigate(homeFor(user.role), { replace: true });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthShell>
      <form className="auth-card" onSubmit={submit} noValidate>
        <div className="auth-title">
          <h1>
            {tr("Chào mừng")} <span className="hl">{tr("trở lại")}</span>
          </h1>
          <p className="muted">{tr("Đăng nhập bằng tài khoản bệnh nhân, bác sĩ hoặc quản trị viên")}</p>
        </div>
        {state.deleted && <div className="notice notice-info">{tr("Tài khoản đã được xoá.")}</div>}
        {state.reset && <div className="notice notice-ok">{tr("Đã đặt lại mật khẩu. Hãy đăng nhập bằng mật khẩu mới.")}</div>}
        <Field label="Email">
          <input className="input" type="email" placeholder="ten@vidu.com" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus />
        </Field>
        <div className="field">
          <div className="spread">
            <label className="field-label" htmlFor="pw">
              {tr("Mật khẩu")}
            </label>
            <Link to="/forgot-password" className="small">
              {tr("Quên mật khẩu?")}
            </Link>
          </div>
          <PasswordInput id="pw" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        </div>
        <label className="check">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          <span>{tr("Ghi nhớ đăng nhập 7 ngày")}</span>
        </label>
        {error && (
          <div className="notice notice-danger" role="alert">
            {error}
          </div>
        )}
        <Button variant="primary" type="submit" busy={busy} disabled={!email || !password}>
          {tr("Đăng nhập")} <Icon name="arrow" />
        </Button>
        <p className="auth-alt">
          {tr("Chưa có tài khoản?")} <Link to="/register">{tr("Đăng ký")}</Link>
        </p>
        <Link to="/" className="auth-back small">
          {tr("Về trang giới thiệu đề tài")}
        </Link>
      </form>
    </AuthShell>
  );
}
