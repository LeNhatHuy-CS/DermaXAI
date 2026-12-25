// Tên và ý nghĩa của 7 tiêu chí soi da: dùng chung cho trang giới thiệu, màn hình khám và tab so sánh.
import { useState } from "react";
import { CONCEPT_INFO, groupName, groupOriginal, stateMeaning, stateName, stateOriginal } from "../i18n/concepts";
import { CONCEPT_ORDER } from "../i18n/vi";
import { t as tr } from "../lib/i18n";
import { Modal } from "./ui";

/** Tên trạng thái kèm tên gốc tiếng Anh; rê chuột vào thì hiện ý nghĩa. */
export function StateName({ group, state }: { group: string; state: string | null | undefined }) {
  return (
    <span className="state-name" title={stateMeaning(group, state) || undefined}>
      {stateName(group, state)}
      {stateOriginal(state) && <small>{stateOriginal(state)}</small>}
    </span>
  );
}

/** Một tiêu chí: dấu hiệu trông thế nào, và ý nghĩa từng trạng thái. */
export function ConceptMeaning({ group }: { group: string }) {
  const info = CONCEPT_INFO[group];
  return (
    <div className="ym-spec-body">
      <h3>
        {groupName(group)} {groupOriginal(group) && <span className="faint">· {groupOriginal(group)}</span>}
      </h3>
      <p>{info.what}</p>
      <p className="muted">{tr("{n} trạng thái bác sĩ có thể chọn khi xác nhận nhóm này:", { n: info.states.length })}</p>
      <ul className="ym-states">
        {info.states.map((s) => (
          <li key={s.state}>
            <span className="ym-state-name">
              {s.name}
              {stateOriginal(s.state) && <code>{s.state}</code>}
            </span>
            <span className="ym-state-mean">{s.meaning}</span>
            {s.points > 0 && <span className="ym-state-point">{s.points === 2 ? tr("+2 điểm") : tr("+1 điểm")}</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Ghi chú về cột điểm, đi kèm ConceptMeaning. */
export const pointsNote = () => tr("Điểm theo thang 7 điểm gốc (Argenziano và cộng sự, 1998). GA-ECBM không cộng điểm này mà tự học trọng số cho từng trạng thái.");

/** Bảng tra ý nghĩa mở ngay trong màn hình khám. */
export default function ConceptGuide({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [group, setGroup] = useState<string>(CONCEPT_ORDER[0]);
  return (
    <Modal title={tr("Ý nghĩa 7 tiêu chí soi da")} open={open} onClose={onClose} wide>
      <div className="chips concept-guide-tabs">
        {CONCEPT_ORDER.map((g) => (
          <button key={g} type="button" className={`chip ${g === group ? "is-on" : ""}`} aria-pressed={g === group} onClick={() => setGroup(g)}>
            {groupName(g)}
          </button>
        ))}
      </div>
      <ConceptMeaning group={group} />
      <p className="ym-spec-note">{pointsNote()}</p>
    </Modal>
  );
}
