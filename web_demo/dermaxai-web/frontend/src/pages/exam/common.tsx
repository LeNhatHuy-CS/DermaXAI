// Phần dùng chung của màn hình khám (S-07/S-08/S-09).
import type { ConceptResult, Explanation } from "../../api/types";
import { StateName } from "../../components/ConceptGuide";
import { groupName, groupOriginal, stateLabel, stateName } from "../../i18n/concepts";
import { CLASS_VI, CONCEPT_ORDER, CONCEPT_STATES, signed } from "../../i18n/vi";
import { t as tr } from "../../lib/i18n";

export type Verified = Record<string, string>;

/** Câu tóm tắt phân rã theo mẫu B.3 (sinh theo mẫu, không dùng mô hình ngôn ngữ). */
export function explainSentence(ex: Explanation, probs: Record<string, number>, k: number): string {
  const name = (t: { name: string; verified?: boolean; state?: string | null }) =>
    t.name === "image" ? tr("đặc điểm trong ảnh") : t.name === "label_bias" ? tr("điểm khởi đầu") : `${groupName(t.name).toLowerCase()}${t.verified ? ` = ${stateName(t.name, t.state).toLowerCase()}, ${tr("đã xác minh")}` : ""}`;
  const list = (terms: Explanation["terms"]) => terms.map((t) => `${name(t)} (${signed(t.value)})`).join(", ");
  const towardTarget = ex.terms.filter((t) => t.value > 0).sort((a, b) => b.value - a.value).slice(0, 2);
  const towardRival = ex.terms.filter((t) => t.value < 0).sort((a, b) => a.value - b.value).slice(0, 2);
  // Bác sĩ có thể chọn cặp lớp mà lớp thứ hai mới là lớp mạnh hơn: câu luôn bắt đầu bằng lớp có xác suất cao hơn.
  const sides = [{ c: ex.target, terms: towardTarget }, { c: ex.rival, terms: towardRival }];
  const [win, lose] = ex.log_odds >= 0 ? sides : [sides[1], sides[0]];
  const p = (c: string) => ((probs[c] ?? 0) * 100).toFixed(1);
  let s = tr("GA-ECBM nghiêng về {a} hơn {b} ({pa}% so với {pb}%).", { a: CLASS_VI[win.c], b: CLASS_VI[lose.c], pa: p(win.c), pb: p(lose.c) });
  if (win.terms.length) s += " " + tr("Đẩy về {c} mạnh nhất: {list}.", { c: win.c, list: list(win.terms) });
  if (lose.terms.length) s += " " + tr("Kéo về {c}: {list}.", { c: lose.c, list: list(lose.terms) });
  s += " " + tr("Đã xác minh {k}/7 nhóm, trọng số ảnh hiện là {w}.", { k, w: ex.image_weight_w_k.toFixed(3) });
  return s;
}

/** Một nhóm khái niệm: tên, 3 nút Đúng / Sửa / Chưa xem, trạng thái AI đoán ban đầu và trạng thái hiện tại. */
export function ConceptRow({
  group,
  initial,
  current,
  verifiedState,
  disabled,
  flash,
  onChange,
}: {
  group: string;
  initial: ConceptResult | undefined;
  current: ConceptResult | undefined;
  verifiedState: string | undefined;
  disabled: boolean;
  flash?: boolean;
  onChange: (state: string | null) => void;
}) {
  const aiState = initial?.prediction;
  const status = verifiedState === undefined ? "auto" : verifiedState === aiState ? "confirm" : "correct";
  const score = (c: ConceptResult | undefined) => (c ? `${((c.scores[c.prediction] ?? 0) * 100).toFixed(0)}%` : "");
  return (
    <div className={`concept ${flash ? "is-flash" : ""} concept-${status}`}>
      <div className="concept-name">
        <strong>{groupName(group)}</strong>
        {groupOriginal(group) && <span className="faint small">{groupOriginal(group)}</span>}
      </div>
      <div className="concept-actions">
        <button className={`seg ${status === "confirm" ? "on" : ""}`} disabled={disabled || !aiState} onClick={() => onChange(status === "confirm" ? null : aiState!)} title={tr("Giữ đúng trạng thái AI đoán ban đầu")}>
          {tr("Đúng")}
        </button>
        {/* Ô chọn luôn ghi "Sửa…" cho gọn; trạng thái đang chọn hiện ở dòng "Hiện tại" và có dấu ✓ trong danh sách. */}
        <select
          className={`seg seg-select ${status === "correct" ? "on" : ""}`}
          disabled={disabled}
          value=""
          onChange={(e) => e.target.value && onChange(e.target.value)}
          aria-label={tr("Sửa {name}", { name: groupName(group) })}
          title={tr("Chọn trạng thái đúng khi AI đoán sai")}
        >
          <option value="">{tr("Sửa…")}</option>
          {CONCEPT_STATES[group].filter((s) => s !== aiState).map((s) => (
            <option key={s} value={s}>
              {s === verifiedState ? "✓ " : ""}
              {stateLabel(group, s)}
            </option>
          ))}
        </select>
        <button className={`seg ${status === "auto" ? "on" : ""}`} disabled={disabled || status === "auto"} onClick={() => onChange(null)} title={tr("Bỏ xác minh nhóm này")}>
          {tr("Chưa xem")}
        </button>
      </div>
      <dl className="concept-states">
        <dt>{tr("AI ban đầu")}</dt>
        <dd>
          <StateName group={group} state={aiState} />
        </dd>
        <dd className="concept-note mono">{score(initial)}</dd>
        <dt>{tr("Hiện tại")}</dt>
        <dd className="concept-now">
          <StateName group={group} state={verifiedState ?? current?.prediction} />
        </dd>
        <dd className="concept-note">
          {status === "auto" ? (
            <>
              {tr("AI tự suy")} <span className="mono">{score(current)}</span>
            </>
          ) : (
            <span className={`mark mark-${status}`}>{status === "confirm" ? tr("đã xác nhận") : tr("đã sửa")}</span>
          )}
        </dd>
      </dl>
    </div>
  );
}

export function orderedVerified(v: Verified): Verified {
  const out: Verified = {};
  for (const g of CONCEPT_ORDER) if (v[g] !== undefined) out[g] = v[g];
  return out;
}
