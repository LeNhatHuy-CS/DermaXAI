// Trang Tổng quan theo vai trò: thẻ chào có vòng tiến độ, thẻ số liệu có biểu đồ nhỏ, lịch tái khám, ca gần đây.
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Link, useNavigate } from "react-router-dom";
import { Logo } from "../components/Layout";
import { Button, ErrorBox, Icon, Spinner, StatusBadge, type IconName } from "../components/ui";
import { ROLE_VI, caseStatus, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { locale, t as tr } from "../lib/i18n";

interface Dash {
  role: "patient" | "doctor" | "admin";
  today: string;
  days: number;
  counts: Record<string, number>;
  total: number;
  active: number;
  finalized: number;
  progress: number;
  series: { created: number[]; signed: number[] };
  agenda: { date: string; kind: "case" | "record"; title: string; sub: string; to: string }[];
  recent: { id: number; code: string; status: string; patient_name: string; created_at: string; to: string }[];
  records?: number;
  pool?: number;
  pool_series?: number[];
  users?: Record<string, number>;
  pending_doctors?: number;
  user_series?: number[];
}

const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Số hiện kiểu "xáo chữ số": mỗi chữ số quay ngẫu nhiên rồi dừng lần lượt từ trái sang phải. */
function useScramble(text: string, delay = 0) {
  const [out, setOut] = useState(() => text.replace(/\d/g, "0"));
  useEffect(() => {
    if (reduceMotion()) return setOut(text);
    let raf = 0;
    let last = 0;
    const t0 = performance.now() + delay;
    const digits = [...text].map((ch, i) => ({ ch, i })).filter((d) => /\d/.test(d.ch));
    const settle = new Map(digits.map((d, k) => [d.i, 380 + k * 110]));
    const end = 380 + digits.length * 110;
    const step = (now: number) => {
      const t = now - t0;
      if (t >= 0 && now - last > 42) {
        last = now;
        setOut([...text].map((ch, i) => (settle.has(i) && t < settle.get(i)! ? String(Math.floor(Math.random() * 10)) : ch)).join(""));
      }
      if (t < end) raf = requestAnimationFrame(step);
      else setOut(text);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [text, delay]);
  return out;
}

function CountUp({ value, delay = 0, pad = 1 }: { value: number; delay?: number; pad?: number }) {
  const text = value.toLocaleString(locale()).padStart(pad, "0");
  return <span className="scramble">{useScramble(text, delay)}</span>;
}

/** Màn mở đầu: nền xanh nối tiếp trang đăng nhập, logo hiện ra, rồi một vòng sáng mở rộng từ giữa để lộ trang (chỉ chạy lần đầu vào trang). */
let introPlayed = false;
const initials = (names: string[]) =>
  [...new Set(names)].map((n) => n.replace(/\(.*?\)/g, "").trim().split(/\s+/).filter(Boolean)).map((w) => ((w.at(-2)?.[0] ?? "") + (w.at(-1)?.[0] ?? "")).toUpperCase());
function DashIntro() {
  const [on, setOn] = useState(() => !introPlayed && !reduceMotion());
  useEffect(() => {
    if (!on) return;
    introPlayed = true;
    const app = document.querySelector(".app");
    app?.classList.add("intro-rail");
    const t1 = window.setTimeout(() => app?.classList.remove("intro-rail"), 1500);
    const t2 = window.setTimeout(() => setOn(false), 1900);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      app?.classList.remove("intro-rail");
    };
  }, [on]);
  if (!on) return null;
  return createPortal(
    <div className="dash-intro" aria-hidden>
      <div className="dash-intro-logo">
        <Logo size={64} />
        <b>DermaXAI</b>
      </div>
    </div>,
    document.body,
  );
}

function Ring({ value, label, people = [] }: { value: number; label: string; people?: string[] }) {
  const r = 62;
  const c = 2 * Math.PI * r;
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const id = window.setTimeout(() => setShown(value), introPlayed ? 120 : 900);
    return () => clearTimeout(id);
  }, [value]);
  return (
    <div className="ring" role="img" aria-label={`${label}: ${value}%`}>
      <svg width="148" height="148" viewBox="0 0 148 148">
        <circle className="ring-track" cx="74" cy="74" r={r} fill="none" strokeWidth="10" />
        <circle className="ring-bar" cx="74" cy="74" r={r} fill="none" strokeWidth="10" strokeDasharray={c} strokeDashoffset={c * (1 - shown / 100)} />
      </svg>
      {people.length > 0 && (
        <div className="ring-orbit" aria-hidden>
          {people.slice(0, 4).map((p, i) => (
            <span key={i} className="ring-face" style={{ ["--a" as string]: `${-120 + i * 62}deg`, ["--i" as string]: i }}>
              <i>{p}</i>
            </span>
          ))}
        </div>
      )}
      <div className="ring-label">
        <b>
          <CountUp value={value} delay={introPlayed ? 0 : 800} />%
        </b>
        <span>{label}</span>
      </div>
    </div>
  );
}

function Spark({ data }: { data: number[] }) {
  const w = 200;
  const h = 40;
  const max = Math.max(1, ...data);
  const pts = data.map((v, i) => [(i / Math.max(1, data.length - 1)) * w, h - 4 - (v / max) * (h - 8)]);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  return (
    <svg className="spark" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden>
      <defs>
        <linearGradient id="spark-fill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor="var(--accent)" stopOpacity="0.25" />
          <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path className="area" d={`${line} L${w} ${h} L0 ${h} Z`} />
      <path className="line" d={line} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Kpi({ icon, tone, value, label, series, hint }: { icon: IconName; tone?: string; value: number; label: string; series?: number[]; hint?: string }) {
  const sum = series?.reduce((a, b) => a + b, 0) ?? 0;
  return (
    <div className="g-card kpi span-3">
      <div className="kpi-head">
        <span className={`kpi-ico ${tone ?? ""}`}>
          <Icon name={icon} />
        </span>
        {series && <span className={`kpi-delta ${sum > 0 ? "up" : ""}`}>{tr("+{n} / 14 ngày", { n: sum })}</span>}
      </div>
      <div>
        <div className="kpi-value">
          <CountUp value={value} />
        </div>
        <div className="kpi-label">{label}</div>
      </div>
      {series ? <Spark data={series} /> : hint ? <p className="faint small">{hint}</p> : null}
    </div>
  );
}

/** Ngày theo giờ máy dạng YYYY-MM-DD (toISOString đổi sang UTC nên lùi mất một ngày ở Việt Nam). */
const localIso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

function Week({ today, agenda }: { today: string; agenda: Dash["agenda"] }) {
  const t = new Date(today + "T00:00:00");
  const monday = new Date(t);
  monday.setDate(t.getDate() - ((t.getDay() + 6) % 7));
  const fmt = new Intl.DateTimeFormat(locale(), { weekday: "short" });
  const days = Array.from({ length: 7 }, (_, i) => {
    const d = new Date(monday);
    d.setDate(monday.getDate() + i);
    const iso = localIso(d);
    return { iso, day: d.getDate(), wd: fmt.format(d), event: agenda.some((a) => a.date === iso) };
  });
  return (
    <div className="cal-week">
      {days.map((d) => (
        <div key={d.iso} className={`${d.iso === today ? "is-today" : ""} ${d.event ? "has-event" : ""}`}>
          {d.wd}
          <b>{d.day}</b>
        </div>
      ))}
    </div>
  );
}

const STATUS_COLOR: Record<string, string> = {
  pending: "var(--n300)",
  assigned: "var(--info)",
  analyzed: "var(--accent)",
  reviewing: "var(--warn)",
  finalized: "var(--ok)",
  cancelled: "var(--danger)",
};

export default function Dashboard() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const { data, error, loading, reload } = useApi<Dash>("/dashboard");
  const [firstVisit] = useState(() => !introPlayed && !reduceMotion());
  if (error) return <main className="main"><ErrorBox message={error} onRetry={reload} /></main>;
  if (loading || !data || !user) return <main className="main"><Spinner /></main>;

  const hour = new Date().getHours();
  const greet = hour < 11 ? tr("Chào buổi sáng") : hour < 14 ? tr("Chào buổi trưa") : hour < 18 ? tr("Chào buổi chiều") : tr("Chào buổi tối");
  const first = user.full_name.replace(/\s*\(.*\)\s*$/, "");
  const role = data.role;
  const todayLabel = new Intl.DateTimeFormat(locale(), { weekday: "long", day: "numeric", month: "long" }).format(new Date(data.today + "T00:00:00"));
  const dayNum = new Date(data.today + "T00:00:00").getDate();
  const last14 = data.series.created.reduce((a, b) => a + b, 0);

  const heroTitle =
    role === "doctor"
      ? data.active > 0
        ? tr("Bạn có {n} ca đang khám", { n: data.active })
        : tr("Không còn ca nào đang dở")
      : role === "admin"
        ? tr("Hệ thống đang có {n} ca", { n: data.total })
        : data.active + (data.counts.pending ?? 0) > 0
          ? tr("Yêu cầu của bạn đang được xử lý")
          : tr("Bạn chưa có yêu cầu đang chờ");
  const heroSub =
    role === "doctor"
      ? tr("{pool} ca đang chờ nhận trong hàng đợi. Xác minh khái niệm rồi ký kết luận để hoàn tất ca.", { pool: data.pool ?? 0 })
      : role === "admin"
        ? tr("{n} bác sĩ chờ duyệt tài khoản, {pool} ca chưa có bác sĩ nhận.", { n: data.pending_doctors ?? 0, pool: data.pool ?? 0 })
        : tr("Bác sĩ xem ảnh và gửi kết luận cho bạn. Kết quả hiện trong mục Ca của tôi.");

  const primary =
    role === "doctor"
      ? { to: "/doctor", label: tr("Mở danh sách ca") }
      : role === "admin"
        ? { to: "/admin/cases", label: tr("Quản lý ca") }
        : { to: "/patient/cases/new", label: tr("Gửi yêu cầu khám mới") };
  const secondary =
    role === "patient" ? { to: "/patient/record", label: tr("Hồ sơ của tôi") } : { to: "/records", label: tr("Hồ sơ bệnh án") };

  const patient = role === "patient";
  // Với bệnh nhân, "AI đã phân tích" và "Đang đánh giá" cùng là "Đang khám" nên cộng chung một phần.
  const statusParts = (patient ? ["pending", "assigned", "reviewing", "finalized", "cancelled"] : ["pending", "assigned", "analyzed", "reviewing", "finalized", "cancelled"])
    .map((s) => ({ s, n: (data.counts[s] ?? 0) + (patient && s === "reviewing" ? data.counts.analyzed ?? 0 : 0) }))
    .filter((part) => part.n > 0);
  const total = Math.max(1, data.total);
  const maxBar = Math.max(1, ...data.series.created);
  const wd = new Intl.DateTimeFormat(locale(), { day: "numeric" });

  return (
    <main className={`main dash ${firstVisit ? "dash-first" : ""}`}>
      <div className="dash-grid">
        <section className="g-card hero-card span-8">
          <div style={{ position: "relative", zIndex: 1 }}>
            <span className="hero-chip">
              <Icon name="calendar" size={14} /> {todayLabel}
            </span>
            <h1 className="hero-title">
              {greet}, <em>{first}</em>
              <br />
              {heroTitle}
            </h1>
            <p className="hero-sub">{heroSub}</p>
            <div className="hero-kpis">
              <div>
                <b>
                  <CountUp value={data.total} />
                </b>
                <span>{role === "patient" ? tr("Yêu cầu đã gửi") : role === "admin" ? tr("Tổng số ca") : tr("Ca đã nhận")}</span>
              </div>
              <div>
                <b>
                  <CountUp value={data.finalized} />
                </b>
                <span>{tr("Đã kết luận")}</span>
              </div>
              <div>
                <b>
                  <CountUp value={last14} />
                </b>
                <span>{tr("Ca mới trong 14 ngày")}</span>
              </div>
            </div>
            <div className="hero-actions">
              <Button className="btn-white" onClick={() => navigate(primary.to)}>
                {primary.label} <Icon name="arrow" />
              </Button>
              <Button className="btn-ghost-white" onClick={() => navigate(secondary.to)}>
                {secondary.label}
              </Button>
            </div>
          </div>
          <Ring value={data.progress} label={tr("đã kết luận")} people={data.role === "patient" ? [] : initials(data.recent.map((x) => x.patient_name))} />
        </section>

        <section className="g-card span-4">
          <div className="cal-head">
            <span className="cal-day">{String(dayNum).padStart(2, "0")}</span>
            <div>
              <h3>{tr("Lịch tái khám")}</h3>
              <span className="faint small">{tr("14 ngày tới")}</span>
            </div>
          </div>
          <Week today={data.today} agenda={data.agenda} />
          {data.agenda.length === 0 ? (
            <p className="faint small">{tr("Chưa có lịch hẹn tái khám.")}</p>
          ) : (
            <ul className="agenda">
              {data.agenda.slice(0, 4).map((a, i) => (
                <li key={i} className={`t-${a.kind}`}>
                  <Link to={a.to}>
                    <span>
                      <strong className="fw-500">{a.title}</strong>
                      <div className="faint small mono">{a.sub}</div>
                    </span>
                    <span className="small muted">{dateVi(a.date)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>

        {role === "doctor" && (
          <>
            <Kpi icon="inbox" value={data.pool ?? 0} label={tr("Ca chờ nhận")} series={data.pool_series} />
            <Kpi icon="cases" tone="t-warn" value={data.active} label={tr("Ca đang khám")} hint={tr("Đã nhận, chưa ký kết luận")} />
            <Kpi icon="check" tone="t-ok" value={data.finalized} label={tr("Ca đã ký")} series={data.series.signed} />
            <Kpi icon="record" value={data.records ?? 0} label={tr("Hồ sơ bệnh án")} hint={tr("Hồ sơ của bệnh nhân bạn khám")} />
          </>
        )}
        {role === "admin" && (
          <>
            <Kpi icon="users" value={Object.values(data.users ?? {}).reduce((a, b) => a + b, 0)} label={tr("Người dùng đang hoạt động")} series={data.user_series} />
            <Kpi icon="user" tone="t-warn" value={data.pending_doctors ?? 0} label={tr("Bác sĩ chờ duyệt")} hint={`${ROLE_VI.doctor}: ${data.users?.doctor ?? 0} · ${ROLE_VI.patient}: ${data.users?.patient ?? 0}`} />
            <Kpi icon="inbox" value={data.pool ?? 0} label={tr("Ca chưa có bác sĩ")} series={data.pool_series} />
            <Kpi icon="record" tone="t-ok" value={data.records ?? 0} label={tr("Hồ sơ bệnh án")} series={data.series.signed} />
          </>
        )}
        {role === "patient" && (
          <>
            <Kpi icon="inbox" value={data.counts.pending ?? 0} label={tr("Chờ bác sĩ nhận")} />
            <Kpi icon="cases" tone="t-warn" value={data.active} label={tr("Đang được khám")} />
            <Kpi icon="check" tone="t-ok" value={data.finalized} label={tr("Đã có kết luận")} />
            <Kpi icon="calendar" value={data.agenda.length} label={tr("Lịch hẹn sắp tới")} />
          </>
        )}

        <section className="g-card span-7">
          <div className="spread">
            <h3>{tr("Ca mới theo ngày")}</h3>
            <span className="faint small">{tr("14 ngày gần nhất")}</span>
          </div>
          <div className="bars">
            {data.series.created.map((v, i) => {
              const d = new Date(data.today + "T00:00:00");
              d.setDate(d.getDate() - (data.days - 1 - i));
              return (
                <div key={i} title={`${dateVi(localIso(d))}: ${v}`}>
                  <i className={v === 0 ? "is-zero" : ""} style={{ height: `${Math.max(4, (v / maxBar) * 100)}%`, animationDelay: `${0.3 + i * 0.04}s` }} />
                  <span>{wd.format(d)}</span>
                </div>
              );
            })}
          </div>
          <div className="status-split" aria-hidden>
            {statusParts.map(({ s, n }, i) => (
              <i key={s} style={{ width: `${(100 * n) / total}%`, background: STATUS_COLOR[s], animationDelay: `${0.4 + i * 0.08}s` }} />
            ))}
          </div>
          <div className="legend">
            {statusParts.map(({ s, n }) => (
              <span key={s}>
                <i style={{ background: STATUS_COLOR[s] }} />
                {caseStatus(s, patient)} · {n}
              </span>
            ))}
          </div>
        </section>

        <section className="g-card span-5">
          <div className="spread">
            <h3>{tr("Ca gần đây")}</h3>
            <Link className="small" to={role === "patient" ? "/patient" : role === "admin" ? "/admin/cases" : "/doctor"}>
              {tr("Xem tất cả")}
            </Link>
          </div>
          {data.recent.length === 0 ? (
            <p className="faint small" style={{ marginTop: 12 }}>
              {tr("Chưa có ca nào.")}
            </p>
          ) : (
            <ul className="mini-list" style={{ marginTop: 6 }}>
              {data.recent.map((c) => (
                <li key={c.id}>
                  <Link to={c.to}>
                    <span className="mono small">{c.code}</span>
                    <span style={{ flex: 1, minWidth: 0 }} className="small muted">
                      {role === "patient" ? dateVi(c.created_at) : c.patient_name}
                    </span>
                    <StatusBadge status={c.status} patient={patient} />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
      <DashIntro />
    </main>
  );
}
