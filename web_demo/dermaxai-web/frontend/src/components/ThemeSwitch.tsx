// Nút sáng / tối: núm kính trượt trong rãnh; icon mặt trăng / mặt trời vẽ bằng điểm ảnh,
// khi bấm các điểm ảnh vỡ tung rồi bay về ghép thành icon mới; nền trang đổi màu mờ dần.
import { useMemo, useRef, useState, type CSSProperties } from "react";
import { t as tr } from "../lib/i18n";
import { isDark, setTheme, useTheme } from "../lib/prefs";

const MOON = [
  "....XXX....",
  "..XXX....X.",
  ".XXX....XXX",
  ".XX......X.",
  "XXX........",
  "XXX........",
  "XXX.......X",
  ".XXX....XX.",
  ".XXXXXXXXX.",
  "..XXXXXXX..",
  "....XXX....",
];
const SUN = [
  ".....X.....",
  ".X...X...X.",
  "..X.....X..",
  "....XXX....",
  "...XXXXX...",
  "XX.XXXXX.XX",
  "...XXXXX...",
  "....XXX....",
  "..X.....X..",
  ".X...X...X.",
  ".....X.....",
];
const cells = (rows: string[]) => rows.flatMap((r, y) => [...r].map((c, x) => (c === "X" ? [x, y] : null)).filter(Boolean) as number[][]);
const MOON_CELLS = cells(MOON);
const SUN_CELLS = cells(SUN);
const COUNT = Math.max(MOON_CELLS.length, SUN_CELLS.length);
const rand = (n: number) => (Math.random() * 2 - 1) * n;

type Phase = "idle" | "burst" | "gather";

export default function ThemeSwitch() {
  const [theme] = useTheme();
  const dark = theme === "dark" || (theme === "system" && isDark());
  const [icon, setIcon] = useState<"moon" | "sun">(dark ? "moon" : "sun");
  const [phase, setPhase] = useState<Phase>("idle");
  const [seed, setSeed] = useState(0);
  const busy = useRef(false);
  const scatter = useMemo(() => Array.from({ length: COUNT }, () => [rand(16), rand(14), Math.random()]), [seed]);

  function toggle() {
    if (busy.current) return;
    busy.current = true;
    const next = dark ? "light" : "dark";
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      setTheme(next);
      setIcon(next === "dark" ? "moon" : "sun");
      busy.current = false;
      return;
    }
    setSeed((s) => s + 1);
    setPhase("burst");
    window.setTimeout(() => {
      setTheme(next);
      setIcon(next === "dark" ? "moon" : "sun");
      setPhase("gather");
    }, 260);
    window.setTimeout(() => {
      setPhase("idle");
      busy.current = false;
    }, 760);
  }

  const target = icon === "moon" ? MOON_CELLS : SUN_CELLS;
  const label = dark ? tr("Chuyển sang giao diện sáng") : tr("Chuyển sang giao diện tối");
  return (
    <button type="button" className={`tswitch ${dark ? "is-dark" : "is-light"} ph-${phase}`} onClick={toggle} title={label} aria-label={label} role="switch" aria-checked={dark}>
      <span className="tswitch-knob">
        <span className="pix" aria-hidden>
          {Array.from({ length: COUNT }, (_, i) => {
            const c = target[i];
            const [dx, dy, d] = scatter[i];
            const style = {
              "--x": `${(c ? c[0] : 5) * 2}px`,
              "--y": `${(c ? c[1] : 5) * 2}px`,
              "--dx": `${dx}px`,
              "--dy": `${dy}px`,
              "--d": `${Math.round(d * 120)}ms`,
              opacity: c ? undefined : 0,
            } as CSSProperties;
            return <i key={i} style={style} />;
          })}
        </span>
      </span>
    </button>
  );
}
