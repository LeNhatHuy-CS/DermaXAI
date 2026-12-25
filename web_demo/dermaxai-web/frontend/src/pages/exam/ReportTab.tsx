// S-09: kết luận của bác sĩ (UC-11). Bác sĩ có thể kết luận khác AI; hệ thống chỉ hỏi lại và ghi cờ.
import { useState } from "react";
import { api } from "../../api/client";
import type { AIState, CaseItem, Report } from "../../api/types";
import { StateName } from "../../components/ConceptGuide";
import { Badge, Button, Empty, Field, Modal, Panel } from "../../components/ui";
import { groupName } from "../../i18n/concepts";
import { CLASSES, CLASS_VI, dateVi } from "../../i18n/vi";
import { t as tr } from "../../lib/i18n";

export default function ReportTab({
  caseData,
  ai,
  readOnly,
  k,
  onSaved,
  toast,
}: {
  caseData: CaseItem;
  ai: AIState | null;
  readOnly: boolean;
  k: number;
  onSaved: () => Promise<void>;
  toast: (t: string, tone?: "ok" | "error") => void;
}) {
  const r = caseData.report;
  const [form, setForm] = useState({
    final_diagnosis: r?.final_diagnosis ?? "",
    other_diagnosis: r?.other_diagnosis ?? "",
    description: r?.description ?? "",
    recommendation: r?.recommendation ?? "",
    follow_up_date: r?.follow_up_date ?? "",
  });
  const [busy, setBusy] = useState<"draft" | "sign" | null>(null);
  const [confirm, setConfirm] = useState(false);
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const body = () => ({
    final_diagnosis: form.final_diagnosis || null,
    other_diagnosis: form.final_diagnosis === "OTHER" ? form.other_diagnosis : null,
    description: form.description || null,
    recommendation: form.recommendation || null,
    follow_up_date: form.follow_up_date || null,
  });

  if (!ai && caseData.status !== "finalized")
    return (
      <Panel>
        <Empty title={tr("Chưa viết được kết luận")}>{tr("Tải ảnh soi da ở tab Khám trước.")}</Empty>
      </Panel>
    );

  if (caseData.status === "finalized" && r) return <SignedReport report={r} />;

  const initial = ai?.initial_results.ga_ecbm.prediction;
  const after = ai?.results.ga_ecbm.prediction;
  const disagrees = !!form.final_diagnosis && form.final_diagnosis !== after;

  async function save() {
    setBusy("draft");
    try {
      await api<Report>(`/cases/${caseData.id}/report`, { method: "PUT", body: body() });
      toast(tr("Đã lưu nháp kết luận"));
      await onSaved();
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  async function sign() {
    setBusy("sign");
    try {
      await api<Report>(`/cases/${caseData.id}/report/sign`, { body: body() });
      setConfirm(false);
      toast(tr("Đã ký kết luận. Bệnh nhân đã được thông báo."));
      await onSaved();
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="report-grid">
      <Panel title={tr("Tóm tắt tự động")}>
        <dl className="dl">
          <dt>{tr("GA-ECBM ban đầu")}</dt>
          <dd>
            <span className="mono">{initial}</span> {initial && CLASS_VI[initial]}
          </dd>
          <dt>{tr("GA-ECBM sau khi sửa")}</dt>
          <dd>
            <span className="mono">{after}</span> {after && CLASS_VI[after]}
          </dd>
          <dt>{tr("Số nhóm đã xác minh")}</dt>
          <dd className="mono">{k}/7</dd>
          {ai && Object.keys(ai.current_verified).length > 0 && (
            <>
              <dt>{tr("Bảng khái niệm")}</dt>
              <dd>
                {Object.entries(ai.current_verified).map(([g, s]) => (
                  <div key={g} className="small">
                    {groupName(g)}: <StateName group={g} state={s} />
                  </div>
                ))}
              </dd>
            </>
          )}
        </dl>
        <p className="faint small" style={{ marginTop: 12 }}>{tr("Không sửa được. Hệ thống lưu lại trạng thái này khi ký.")}</p>
      </Panel>

      <Panel title={tr("Kết luận của bác sĩ")}>
        <div className="stack">
          <Field label={tr("Chẩn đoán cuối")}>
            <div className="chips">
              {[...CLASSES, "OTHER"].map((c) => (
                <button
                  key={c}
                  type="button"
                  disabled={readOnly}
                  className={`chip ${form.final_diagnosis === c ? "is-on" : ""}`}
                  onClick={() => setForm((f) => ({ ...f, final_diagnosis: c }))}
                >
                  {CLASS_VI[c]}
                  {c !== "OTHER" && <span className="mono faint small">{c}</span>}
                  {c === after && <span className="ai-tag" title={tr("Gợi ý hiện tại của GA-ECBM")}>{tr("AI gợi ý")}</span>}
                </button>
              ))}
            </div>
          </Field>
          {form.final_diagnosis === "OTHER" && (
            <Field label={tr("Ghi rõ chẩn đoán")}>
              <input className="input" value={form.other_diagnosis} onChange={set("other_diagnosis")} disabled={readOnly} />
            </Field>
          )}
          {disagrees && <div className="notice notice-warn">{tr("Chẩn đoán khác với gợi ý hiện tại của GA-ECBM ({dx}). Vẫn ký được; hệ thống ghi lại cả hai.", { dx: after })}</div>}
          <Field label={tr("Mô tả")}>
            <textarea className="textarea" value={form.description} onChange={set("description")} disabled={readOnly} />
          </Field>
          <Field label={tr("Lời dặn")}>
            <textarea className="textarea" value={form.recommendation} onChange={set("recommendation")} disabled={readOnly} />
          </Field>
          <Field label={tr("Ngày tái khám (tuỳ chọn)")}>
            <input className="input" type="date" value={form.follow_up_date} onChange={set("follow_up_date")} disabled={readOnly} style={{ maxWidth: 200 }} />
          </Field>
          {r?.status === "draft" && <p className="faint small">{tr("Nháp lưu lúc")} {dateVi(r.updated_at, true)}</p>}
          {!readOnly && (
            <div className="row" style={{ justifyContent: "flex-end" }}>
              <Button busy={busy === "draft"} onClick={save}>
                {tr("Lưu nháp")}
              </Button>
              <Button variant="primary" disabled={!form.final_diagnosis} onClick={() => setConfirm(true)}>
                {tr("Ký kết luận")}
              </Button>
            </div>
          )}
        </div>
      </Panel>

      <Modal
        title={tr("Ký kết luận")}
        open={confirm}
        onClose={() => setConfirm(false)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirm(false)}>
              {tr("Quay lại")}
            </Button>
            <Button variant="primary" busy={busy === "sign"} onClick={sign}>
              {tr("Ký và khoá ca")}
            </Button>
          </>
        }
      >
        <div className="stack">
          <p>
            {tr("Chẩn đoán cuối:")} <strong>{CLASS_VI[form.final_diagnosis]}</strong>
            {form.final_diagnosis === "OTHER" && form.other_diagnosis ? ` (${form.other_diagnosis})` : ""}.
          </p>
          {disagrees && <div className="notice notice-warn">{tr("Chẩn đoán khác với gợi ý của AI ({dx}). Bạn chắc chắn?", { dx: after })}</div>}
          <p className="muted">{tr("Sau khi ký, ca sẽ bị khoá: không sửa khái niệm, không tải ảnh mới. Bệnh nhân nhận thông báo và chỉ thấy kết luận của bác sĩ.")}</p>
        </div>
      </Modal>
    </div>
  );
}

function SignedReport({ report }: { report: Report }) {
  return (
    <div className="report-grid">
      <Panel title={tr("Kết luận đã ký")} actions={<Badge tone="ok">{tr("Đã ký")} {dateVi(report.signed_at, true)}</Badge>}>
        <dl className="dl">
          <dt>{tr("Chẩn đoán cuối")}</dt>
          <dd>
            <strong>{report.final_diagnosis === "OTHER" ? report.other_diagnosis : CLASS_VI[report.final_diagnosis ?? ""]}</strong>{" "}
            {report.final_diagnosis !== "OTHER" && <span className="mono faint">{report.final_diagnosis}</span>}
          </dd>
          <dt>{tr("Mô tả")}</dt>
          <dd>{report.description || "—"}</dd>
          <dt>{tr("Lời dặn")}</dt>
          <dd>{report.recommendation || "—"}</dd>
          <dt>{tr("Tái khám")}</dt>
          <dd>{dateVi(report.follow_up_date)}</dd>
          <dt>{tr("Bác sĩ")}</dt>
          <dd>{report.doctor_name}</dd>
        </dl>
      </Panel>
      <Panel title={tr("Ảnh chụp trạng thái lúc ký")}>
        <dl className="dl">
          <dt>{tr("GA-ECBM ban đầu")}</dt>
          <dd>
            <span className="mono">{report.ai_prediction_initial}</span> {CLASS_VI[report.ai_prediction_initial ?? ""]}
          </dd>
          <dt>{tr("GA-ECBM lúc ký")}</dt>
          <dd>
            <span className="mono">{report.ai_prediction_after}</span> {CLASS_VI[report.ai_prediction_after ?? ""]}
          </dd>
          <dt>{tr("Khác AI")}</dt>
          <dd>{report.disagrees_with_ai ? <Badge tone="warn">{tr("Có")}</Badge> : <Badge tone="ok">{tr("Không")}</Badge>}</dd>
          <dt>{tr("Nhóm đã xác minh")}</dt>
          <dd>
            {Object.entries(report.verified_snapshot ?? {}).length === 0
              ? tr("Không")
              : Object.entries(report.verified_snapshot ?? {}).map(([g, s]) => (
                  <div key={g} className="small">
                    {groupName(g)}: <StateName group={g} state={s} />
                  </div>
                ))}
          </dd>
        </dl>
      </Panel>
    </div>
  );
}
