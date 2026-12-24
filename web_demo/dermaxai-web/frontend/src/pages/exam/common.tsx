// Phần dùng chung của màn hình khám (S-07/S-08/S-09).
import type { ConceptResult, Explanation } from "../../api/types";
import { CLASS_VI, CONCEPT_EN, CONCEPT_ORDER, CONCEPT_STATES, signed } from "../../i18n/vi";
import { t as tr } from "../../lib/i18n";

export type Verified = Record<string, string>;

/** Câu tóm tắt phân rã theo mẫu B.3 (sinh theo mẫu, không dùng mô hình ngôn ngữ). */
export function explainSentence(ex: Explanation, probs: Record<string, number>, k: number): string {
  const name = (t: { name: string; verified?: boolean; state?: string | null }) =>
    t.name === "image" ? tr("đặc điểm trong ảnh") : t.name === "label_bias" ? tr("độ lệch nhãn") : `${CONCEPT_EN[t.name] ?? t.name}${t.verified ? ` = ${t.state}, ${tr("đã xác minh")}` : ""}`;
  const pos = ex.terms.filter((t) => t.value > 0).sort((a, b) => b.value - a.value).slice(0, 2);
  const neg = ex.terms.filter((t) => t.value < 0).sort((a, b) => a.value - b.value).slice(0, 2);
  const pt = ((probs[ex.target] ?? 0) * 100).toFixed(1);
  const pr = ((probs[ex.rival] ?? 0) * 100).toFixed(1);
  let s = tr("GA-ECBM nghiêng về {a} hơn {b} ({pa}% so với {pb}%).", { a: CLASS_VI[ex.target], b: CLASS_VI[ex.rival], pa: pt, pb: pr });
  if (pos.length) s += " " + tr("Đẩy về {c} mạnh nhất: {list}.", { c: ex.target, list: pos.map((t) => `${name(t)} (${signed(t.value)})`).join(", ") });
  if (neg.length) s += " " + tr("Kéo về {c}: {list}.", { c: ex.rival, list: neg.map((t) => `${name(t)} (${signed(t.value)})`).join(", ") });
  s += " " + tr("Đã xác minh {k}/7 nhóm, trọng số ảnh hiện là {w}.", { k, w: ex.image_weight_w_k.toFixed(3) });
  return s;
}

export function topState(c: ConceptResult): [string, number] {
  const entries = Object.entries(c.scores);
  return entries.reduce((a, b) => (b[1] > a[1] ? b : a), entries[0]);
}

/** Một dòng khái niệm: tên, AI đoán ban đầu, trạng thái hiện tại, 3 nút Đúng / Sửa / Chưa xem. */
export function ConceptRow({
  group,
  initial,
  current,
  verifiedState,
  disabled,
  flash,
  onChange,
  truth,
  isScore = false,
}: {
  group: string;
  initial: ConceptResult | undefined;
  current: ConceptResult | undefined;
  verifiedState: string | undefined;
  disabled: boolean;
  flash?: boolean;
  onChange: (state: string | null) => void;
  truth?: string;
  isScore?: boolean;
}) {
  const aiState = initial?.prediction;
  const aiScore = initial?.scores[aiState ?? ""];
  const status = verifiedState === undefined ? "auto" : verifiedState === aiState ? "confirm" : "correct";
  const now = current?.prediction;
  const nowScore = current && now ? current.scores[now] : undefined;
  const fmt = (v: number | undefined) => (v === undefined ? "" : isScore ? v.toFixed(2) : `${(v * 100).toFixed(0)}%`);
  return (
    <div className={`concept ${flash ? "is-flash" : ""} concept-${status}`}>
      <div className="concept-name">
        <strong>{CONCEPT_EN[group]}</strong>
        <span className="faint small">{conceptVi(group)}</span>
      </div>
      <div className="concept-ai small">
        <span className="faint">{tr("AI ban đầu")}</span> <span className="mono">{aiState}</span> <span className="faint mono">{fmt(aiScore)}</span>
        {truth && (
          <span className={`truth ${truth === (verifiedState ?? now) ? "ok" : "bad"}`} title={tr("Đáp án của ca mẫu")}>
            {tr("đáp án: {truth}", { truth })}
          </span>
        )}
      </div>
      <div className="concept-now">
        <span className="mono">{verifiedState ?? now}</span>
        {status === "auto" ? (
          <span className="faint small"> {tr("AI tự suy")} {fmt(nowScore)}</span>
        ) : (
          <span className={`mark mark-${status}`}>{status === "confirm" ? tr("đã xác nhận") : tr("đã sửa")}</span>
        )}
      </div>
      <div className="concept-actions">
        <button className={`seg ${status === "confirm" ? "on" : ""}`} disabled={disabled || !aiState} onClick={() => onChange(status === "confirm" ? null : aiState!)} title={tr("Giữ đúng trạng thái AI đoán ban đầu")}>
          {tr("Đúng")}
        </button>
        <select
          className={`seg seg-select ${status === "correct" ? "on" : ""}`}
          disabled={disabled}
          value={status === "correct" ? verifiedState : ""}
          onChange={(e) => onChange(e.target.value || null)}
          aria-label={tr("Sửa {name}", { name: CONCEPT_EN[group] })}
        >
          <option value="">{tr("Sửa…")}</option>
          {CONCEPT_STATES[group].filter((s) => s !== aiState).map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <button className={`seg ${status === "auto" ? "on" : ""}`} disabled={disabled || status === "auto"} onClick={() => onChange(null)} title={tr("Bỏ xác minh nhóm này")}>
          {tr("Chưa xem")}
        </button>
      </div>
    </div>
  );
}

const VI: Record<string, string> = {
  pigment_network: tr("mạng sắc tố"),
  streaks: tr("vệt"),
  pigmentation: tr("sắc tố"),
  regression_structures: tr("cấu trúc thoái triển"),
  dots_and_globules: tr("chấm và cầu"),
  blue_whitish_veil: tr("màng trắng xanh"),
  vascular_structures: tr("cấu trúc mạch máu"),
};
export const conceptVi = (g: string) => VI[g] ?? "";

export function orderedVerified(v: Verified): Verified {
  const out: Verified = {};
  for (const g of CONCEPT_ORDER) if (v[g] !== undefined) out[g] = v[g];
  return out;
}
