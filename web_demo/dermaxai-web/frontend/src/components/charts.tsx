// Biểu đồ SVG tự vẽ (không thư viện, chạy được khi không có mạng).
import { useState } from "react";
import type { ExplainTerm } from "../api/types";
import { CONCEPT_EN, signed } from "../i18n/vi";
import { t as tr } from "../lib/i18n";

/** Phân rã log-odds của GA-ECBM: cột lệch hai phía quanh 0; dương đẩy về target, âm kéo về rival. */
export function ExplainChart({ terms, target, rival, changed }: { terms: ExplainTerm[]; target: string; rival: string; changed?: Set<string> }) {
  const max = Math.max(0.5, ...terms.map((t) => Math.abs(t.value)));
  return (
    <div className="xp">
      <div className="xp-axis">
        <span>{tr("← kéo về")} {rival}</span>
        <span>{tr("đẩy về")} {target} →</span>
      </div>
      {terms.map((t) => {
        const w = (Math.abs(t.value) / max) * 50;
        const pos = t.value >= 0;
        const label = CONCEPT_EN[t.name] ?? t.name;
        return (
          <div key={t.name} className={`xp-row ${changed?.has(t.name) ? "is-flash" : ""}`}>
            <span className="xp-label" title={label}>
              {label}
              {t.verified && <em className="xp-state">= {t.state}</em>}
              {t.name === "image" && <em className="xp-state faint">{tr("ảnh")}</em>}
            </span>
            <span className="xp-track">
              <span className="xp-zero" />
              <span
                className={`xp-bar ${pos ? "pos" : "neg"} ${t.verified ? "is-verified" : ""} ${t.name === "image" ? "is-image" : ""}`}
                style={pos ? { left: "50%", width: `${w}%` } : { left: `${50 - w}%`, width: `${w}%` }}
              />
            </span>
            <span className={`xp-value mono ${pos ? "pos" : "neg"}`}>{signed(t.value)}</span>
          </div>
        );
      })}
    </div>
  );
}

export interface Series {
  key: string;
  name: string;
  color: string;
  values: (number | null)[];
  dashed?: boolean;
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
  yTitle?: string;
  height?: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640;
  const H = height;
  const pad = { l: 52, r: 16, t: 12, b: xTitle ? 44 : 28 };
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
  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4);

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={yTitle ?? tr("Biểu đồ")} onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => (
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
              <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "5 4" : undefined} strokeLinejoin="round" />
              {s.values.map((v, i) => v !== null && <circle key={i} cx={px(i)} cy={py(v)} r={hover === i ? 4.5 : 3} fill={s.color} />)}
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
            <i style={{ background: s.color }} />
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
          <span className="prob-label" style={{ fontWeight: 400 }}>{r.label}</span>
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
