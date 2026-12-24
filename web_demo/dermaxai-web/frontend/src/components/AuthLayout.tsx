// Khung chung của đăng nhập / đăng ký / quên mật khẩu. Giữ nguyên thẻ kính giữa các trang để chạy hiệu ứng chuyển:
// nội dung mờ đi → hai mảnh kính ở góc phát sáng, bay vào giữa ghép thành ô vuông → sóng tròn lan ra → mảnh về góc, nội dung mới hiện.
import { Suspense, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useLocation, useOutlet } from "react-router-dom";
import { DISCLAIMER } from "../i18n/vi";
import { t as tr } from "../lib/i18n";
import { Brand } from "./Layout";
import { LangToggle, Spinner } from "./ui";

type Phase = "enter" | "idle" | "out" | "merge" | "pulse" | "in";

function SilkBackdrop() {
  const ribbons = [
    { d: "M-200 640 C 200 380, 560 780, 920 520 S 1500 280, 1900 500", w: 160, o: 0.65, c: "url(#silk-a)", cls: "r1", blur: true },
    { d: "M-200 720 C 260 520, 640 880, 1000 620 S 1560 420, 1900 660", w: 90, o: 0.6, c: "url(#silk-b)", cls: "r2", blur: true },
    { d: "M-200 250 C 260 110, 660 430, 1020 240 S 1600 40, 1900 210", w: 120, o: 0.45, c: "url(#silk-a)", cls: "r3", blur: true },
    { d: "M-200 600 C 220 360, 560 760, 920 500 S 1500 260, 1900 480", w: 6, o: 0.9, c: "url(#silk-c)", cls: "r4", blur: false },
    { d: "M-200 300 C 300 170, 660 470, 1020 290 S 1600 90, 1900 260", w: 4, o: 0.8, c: "url(#silk-c)", cls: "r5", blur: false },
    { d: "M-200 820 C 300 700, 720 980, 1100 760 S 1600 640, 1900 820", w: 50, o: 0.55, c: "url(#silk-b)", cls: "r6", blur: true },
  ];
  return (
    <div className="ag-backdrop" aria-hidden>
      <svg viewBox="0 0 1700 1000" preserveAspectRatio="xMidYMid slice">
        <defs>
          <linearGradient id="silk-a" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0" stopColor="#03070d" />
            <stop offset="0.42" stopColor="#0f3d78" />
            <stop offset="0.55" stopColor="#58b6ff" />
            <stop offset="0.62" stopColor="#0f3d78" />
            <stop offset="1" stopColor="#03070d" />
          </linearGradient>
          <linearGradient id="silk-b" x1="0" x2="1">
            <stop offset="0" stopColor="#020509" />
            <stop offset="0.5" stopColor="#1f5fa8" />
            <stop offset="1" stopColor="#020509" />
          </linearGradient>
          <linearGradient id="silk-c" x1="0" x2="1">
            <stop offset="0" stopColor="#fff" stopOpacity="0" />
            <stop offset="0.5" stopColor="#d4efff" />
            <stop offset="1" stopColor="#fff" stopOpacity="0" />
          </linearGradient>
          <filter id="silk-blur" x="-20%" y="-50%" width="140%" height="200%">
            <feGaussianBlur stdDeviation="14" />
          </filter>
        </defs>
        {ribbons.map((r) => (
          <path key={r.cls} className={`ag-ribbon ${r.cls}`} d={r.d} stroke={r.c} strokeWidth={r.w} strokeOpacity={r.o} fill="none" strokeLinecap="round" filter={r.blur ? "url(#silk-blur)" : undefined} />
        ))}
      </svg>
      <div className="ag-glow g1" />
      <div className="ag-glow g2" />
      <div className="ag-vignette" />
    </div>
  );
}

const TIMING = { out: 260, merge: 620, pulse: 520, in: 700 };

export default function AuthLayout() {
  const location = useLocation();
  const outlet = useOutlet();
  const [shown, setShown] = useState<{ key: string; el: ReactNode }>({ key: location.pathname, el: outlet });
  const [phase, setPhase] = useState<Phase>("enter");
  const timers = useRef<number[]>([]);
  const contentRef = useRef<HTMLDivElement>(null);
  const [height, setHeight] = useState<number | undefined>(undefined);
  const reduce = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  useEffect(() => {
    timers.current.push(window.setTimeout(() => setPhase("idle"), 900));
    // tải trước các trang để lúc chuyển không phải chờ
    void import("../pages/Login");
    void import("../pages/Register");
    void import("../pages/ForgotPassword");
    return () => timers.current.forEach(clearTimeout);
  }, []);

  useEffect(() => {
    if (location.pathname === shown.key) return;
    timers.current.forEach(clearTimeout);
    timers.current = [];
    if (reduce) {
      setShown({ key: location.pathname, el: outlet });
      return;
    }
    const at = (ms: number, fn: () => void) => timers.current.push(window.setTimeout(fn, ms));
    setPhase("out");
    at(TIMING.out, () => setPhase("merge"));
    at(TIMING.out + TIMING.merge, () => {
      setShown({ key: location.pathname, el: outlet });
      setPhase("pulse");
    });
    at(TIMING.out + TIMING.merge + TIMING.pulse, () => setPhase("in"));
    at(TIMING.out + TIMING.merge + TIMING.pulse + TIMING.in, () => setPhase("idle"));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.pathname]);

  // chiều cao thẻ đổi mượt theo nội dung
  useLayoutEffect(() => {
    const el = contentRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setHeight(el.offsetHeight));
    ro.observe(el);
    setHeight(el.offsetHeight);
    return () => ro.disconnect();
  }, [shown.key]);

  const wide = shown.key.startsWith("/register");
  return (
    <div className="auth-glass">
      <SilkBackdrop />
      <header className="ag-top">
        <Brand />
        <LangToggle />
      </header>
      <main className="ag-center">
        <div className={`ag-stage ph-${phase} ${wide ? "is-wide" : ""}`}>
          <div className="ag-shadow" aria-hidden />
          <div className="ag-card">
            <div className="ag-card-body" style={{ height }}>
              <div ref={contentRef} className="ag-content" key={shown.key}>
                <Suspense fallback={<Spinner />}>{shown.el}</Suspense>
              </div>
            </div>
          </div>
          <i className="ag-shard tl" aria-hidden />
          <i className="ag-shard br" aria-hidden />
          <i className="ag-ring r1" aria-hidden />
          <i className="ag-ring r2" aria-hidden />
        </div>
      </main>
      <p className="ag-legal">{tr(DISCLAIMER)}</p>
    </div>
  );
}
