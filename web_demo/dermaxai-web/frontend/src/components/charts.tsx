// Biểu đồ SVG tự vẽ (không thư viện, chạy được khi không có mạng).
import { useEffect, useRef, useState } from "react";
import type { ConceptResult, ExplainTerm, Explanation } from "../api/types";
import { groupName, stateName } from "../i18n/concepts";
import { MODEL_COLOR, MODEL_DASH, MODEL_NAME, signed } from "../i18n/vi";
import { t as tr } from "../lib/i18n";
import { gateAt, logRatio, withMath } from "./math";

/** Biểu đồ "Vì sao": mỗi yếu tố một thanh, lệch về lớp mà nó ủng hộ; các phần cộng lại đúng bằng ln(p_target / p_rival). */
export function ExplainChart({ ex, k, concepts }: { ex: Explanation; k: number; concepts: Record<string, ConceptResult> | null }) {
  const max = Math.max(0.5, ...ex.terms.map((t) => Math.abs(t.value)));
  const label = (t: ExplainTerm) => (t.name === "image" ? tr("Đặc điểm trong ảnh") : t.name === "label_bias" ? tr("Điểm khởi đầu") : groupName(t.name));
  const note = (t: ExplainTerm) => {
    if (t.name === "image") return withMath(tr("đã nhân {w}"), { w: gateAt(k, ex.image_weight_w_k) });
    if (t.name === "label_bias") return tr("cố định cho mỗi lớp");
    return t.verified ? tr("đã xác minh: {s}", { s: stateName(t.name, t.state) }) : tr("AI đoán: {s}", { s: stateName(t.name, concepts?.[t.name]?.prediction) });
  };
  const ratio = Math.exp(Math.abs(ex.log_odds));
  const [more, less] = ex.log_odds >= 0 ? [ex.target, ex.rival] : [ex.rival, ex.target];
  return (
    <div className="xp">
      <div className="xp-axis">
        <span>← {tr("nghiêng về {c}", { c: ex.rival })}</span>
        <span>{tr("nghiêng về {c}", { c: ex.target })} →</span>
      </div>
      {ex.terms.map((t) => {
        const w = (Math.abs(t.value) / max) * 50;
        const side = t.value >= 0 ? "pos" : "neg";
        return (
          <div key={t.name} className="xp-row">
            <span className="xp-label">
              {label(t)} <small>{note(t)}</small>
            </span>
            <span className={`xp-value mono ${side}`}>{signed(t.value)}</span>
            <span className="xp-track">
              <span className="xp-zero" />
              <span className={`xp-bar ${side} ${t.verified ? "is-verified" : ""} ${t.name === "image" ? "is-image" : ""}`} style={{ left: `${side === "pos" ? 50 : 50 - w}%`, width: `${w}%` }} />
            </span>
          </div>
        );
      })}
      <div className="xp-row xp-total">
        <span className="xp-label">{withMath(tr("Tổng = {ln}"), { ln: logRatio(ex.target, ex.rival) })}</span>
        <span className="xp-value mono">{signed(ex.log_odds)}</span>
        <span className="muted small">{tr("Xác suất {a} gấp {n} lần {b}.", { a: more, n: ratio >= 1000 ? tr("hơn 1000") : ratio.toFixed(ratio < 10 ? 1 : 0), b: less })}</span>
      </div>
    </div>
  );
}

export interface Series {
  key: string;
  name: string;
  color: string;
  values: (number | null)[];
  dash?: string;
}

/** Chuỗi số của một mô hình: màu và kiểu nét giống nhau ở mọi biểu đồ. */
export const modelSeries = (key: string, values: (number | null)[]): Series => ({ key, name: MODEL_NAME[key], color: MODEL_COLOR[key], dash: MODEL_DASH[key], values });

/** Mốc trục tròn số (bước 1, 2 hoặc 5 nhân luỹ thừa 10), nhiều nhất 6 mốc. */
function niceTicks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 5;
  const unit = 10 ** Math.floor(Math.log10(raw));
  const step = unit * ([1, 2, 5].find((m) => m * unit >= raw * (1 - 1e-9)) ?? 10);
  const first = Math.ceil(lo / step - 1e-9);
  return Array.from({ length: Math.floor(hi / step + 1e-9) - first + 1 }, (_, i) => (first + i) * step);
}

/** Bề rộng thật của khung chứa: vẽ đúng cỡ đó thì chữ trong biểu đồ không bị thu nhỏ trên điện thoại. */
function useWidth(initial: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    if (!ref.current) return;
    const watch = new ResizeObserver(([box]) => setWidth(Math.max(240, Math.round(box.contentRect.width))));
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, []);
  return { ref, width };
}

/** Biểu đồ đường nhiều chuỗi. x: nhãn trục ngang; yFormat: định dạng nhãn trục dọc. */
export function LineChart({
  x,
  series,
  yMin,
  yMax,
  yFormat = (v) => v.toFixed(2),
  xTitle,
  yTitle,
  height = 260,
}: {
  x: (string | number)[];
  series: Series[];
  yMin?: number;
  yMax?: number;
  yFormat?: (v: number) => string;
  xTitle?: string;
  yTitle: string;
  height?: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const { ref, width: W } = useWidth(640);
  const H = height;
  const pad = { l: 44, r: 12, t: 10, b: xTitle ? 44 : 28 };
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null));
  let lo = yMin ?? Math.min(...all);
  let hi = yMax ?? Math.max(...all);
  if (hi - lo < 1e-9) {
    lo -= 0.5;
    hi += 0.5;
  }
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const px = (i: number) => pad.l + (x.length === 1 ? iw / 2 : (i / (x.length - 1)) * iw);
  const py = (v: number) => pad.t + ih - ((v - lo) / (hi - lo)) * ih;

  return (
    <div className="chart" ref={ref}>
      <div className="chart-y">{yTitle}</div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={yTitle} onMouseLeave={() => setHover(null)}>
        {niceTicks(lo, hi).map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={py(t)} y2={py(t)} className="grid" />
            <text x={pad.l - 8} y={py(t) + 4} textAnchor="end" className="tick">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {x.map((label, i) => (
          <text key={i} x={px(i)} y={H - pad.b + 18} textAnchor="middle" className="tick">
            {label}
          </text>
        ))}
        {xTitle && (
          <text x={pad.l + iw / 2} y={H - 6} textAnchor="middle" className="axis-title">
            {xTitle}
          </text>
        )}
        {hover !== null && <line x1={px(hover)} x2={px(hover)} y1={pad.t} y2={pad.t + ih} className="hover-line" />}
        {series.map((s) => {
          let d = "";
          let pen = false;
          s.values.forEach((v, i) => {
            if (v === null) {
              pen = false;
              return;
            }
            d += `${pen ? "L" : "M"}${px(i).toFixed(1)},${py(v).toFixed(1)}`;
            pen = true;
          });
          return (
            <g key={s.key}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} strokeLinejoin="round" />
              {s.values.map((v, i) => v !== null && <circle key={i} cx={px(i)} cy={py(v)} r={hover === i ? 5 : 4} fill={s.color} className="dot" />)}
            </g>
          );
        })}
        {x.map((_, i) => (
          <rect key={i} x={px(i) - iw / Math.max(x.length - 1, 1) / 2} y={pad.t} width={iw / Math.max(x.length - 1, 1)} height={ih} fill="transparent" onMouseEnter={() => setHover(i)} />
        ))}
      </svg>
      <div className="legend">
        {series.map((s) => (
          <span key={s.key}>
            <svg width={22} height={8} aria-hidden>
              <line x1={0} y1={4} x2={22} y2={4} stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} />
              <circle cx={11} cy={4} r={3} fill={s.color} />
            </svg>
            {s.name}
            {hover !== null && s.values[hover] !== null && <b className="mono">{yFormat(s.values[hover] as number)}</b>}
          </span>
        ))}
        {hover !== null && <span className="faint">{tr("tại")} {x[hover]}</span>}
      </div>
    </div>
  );
}

/** Cột đơn giản (ví dụ tỉ lệ xác nhận theo nhóm khái niệm). */
export function BarList({ rows, format = (v) => `${(v * 100).toFixed(0)}%`, color = "var(--ga)" }: { rows: { label: string; value: number | null; note?: string }[]; format?: (v: number) => string; color?: string }) {
  return (
    <div className="probs">
      {rows.map((r) => (
        <div key={r.label} className="prob is-best">
          <span className="prob-label" style={{ fontWeight: 400, whiteSpace: "normal" }}>{r.label}</span>
          <span className="prob-track">
            <span className="prob-fill" style={{ width: `${(r.value ?? 0) * 100}%`, background: color }} />
          </span>
          <span className="prob-value" style={{ fontWeight: 400 }} title={r.note}>
            {r.value === null ? "—" : format(r.value)}
          </span>
        </div>
      ))}
    </div>
  );
}
