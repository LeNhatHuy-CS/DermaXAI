// S-07 Màn hình khám (cùng S-08 So sánh mô hình và S-09 Kết luận dưới dạng tab).
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { AIState, CaseItem, Explanation, Results, ReviewEntry } from "../api/types";
import ConceptGuide, { StateName } from "../components/ConceptGuide";
import { ExplainChart } from "../components/charts";
import { gateAt, withMath } from "../components/math";
import { AuthImage, Badge, Button, ChecklistMeter, Empty, ErrorBox, Icon, Lightbox, Modal, Panel, ProbBars, Spinner, StatusBadge, Tabs, useToast } from "../components/ui";
import { groupName } from "../i18n/concepts";
import { CLASSES, CLASS_VI, CONCEPT_ORDER, LOCATION_VI, REVIEW_ACTION_VI, SEX_VI, SYMPTOM_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import CompareTab from "./exam/CompareTab";
import ReportTab from "./exam/ReportTab";
import { ConceptRow, explainSentence, orderedVerified, type Verified } from "./exam/common";
import { t as tr, tServer } from "../lib/i18n";

type Tab = "exam" | "compare" | "report";

export default function ExamCase() {
  const { id } = useParams();
  const caseId = Number(id);
  const { user } = useAuth();
  const [params, setParams] = useSearchParams();
  const tab = (params.get("tab") as Tab) || "exam";
  const [caseData, setCase] = useState<CaseItem | null>(null);
  const [ai, setAi] = useState<AIState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const { toast, node } = useToast();

  const load = useCallback(async () => {
    setError(null);
    try {
      const c = await api<CaseItem>(`/cases/${caseId}`);
      setCase(c);
      if (["analyzed", "reviewing", "finalized"].includes(c.status) || c.images?.some((i) => i.image_type === "dermoscopy")) {
        try {
          setAi(await api<AIState>(`/cases/${caseId}/ai`));
        } catch (e) {
          if ((e as { code?: string }).code !== "NO_AI_RESULT") throw e;
          setAi(null);
        }
      } else setAi(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [caseId]);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <main className="main"><Spinner /></main>;
  if (error || !caseData) return <main className="main"><ErrorBox message={error ?? tr("Không tải được ca")} onRetry={load} /></main>;

  const readOnly = user?.role !== "doctor" || caseData.status === "finalized" || caseData.status === "cancelled";
  const p = caseData.patient;
  const k = Object.keys(ai?.current_verified ?? {}).length;

  return (
    <main className="main exam">
      <div className="exam-head">
        <div className="exam-id">
          <Link to={user?.role === "admin" ? "/admin/cases" : "/doctor"} className="icon-btn" aria-label={tr("Quay lại danh sách")}>
            <Icon name="back" />
          </Link>
          <div>
            <h1 className="page-title">
              <span className="mono">{caseData.code}</span> · {p.full_name}
            </h1>
            <p className="muted small">
              {[p.age != null ? tr("{n} tuổi", { n: p.age }) : null, p.sex ? SEX_VI[p.sex] : null, ...(caseData.is_demo ? [] : [LOCATION_VI[caseData.lesion_location ?? ""], caseData.duration_text])].filter(Boolean).join(" · ")}
              {caseData.is_demo && <> · <span className="tag">{tr("Ca mẫu Derm7pt")}</span></>}
              {user?.role === "admin" && <> · <span className="tag">{tr("Quản trị: chỉ xem")}</span></>}
            </p>
          </div>
        </div>
        <div className="row">
          {ai && <ChecklistMeter verified={ai.current_verified} />}
          <StatusBadge status={caseData.status} />
        </div>
      </div>
      <Tabs<Tab>
        value={tab}
        onChange={(t) => setParams(t === "exam" ? {} : { tab: t }, { replace: true })}
        items={[
          { value: "exam", label: tr("Khám") },
          { value: "compare", label: tr("So sánh mô hình") },
          { value: "report", label: caseData.status === "finalized" ? tr("Kết luận đã ký") : tr("Kết luận") },
        ]}
      />
      {tab === "exam" && <ExamTab caseData={caseData} ai={ai} readOnly={readOnly} reload={load} setAi={setAi} setCase={setCase} toast={toast} />}
      {tab === "compare" && (ai ? <CompareTab caseId={caseId} ai={ai} /> : <NoAi />)}
      {tab === "report" && (
        <ReportTab caseData={caseData} ai={ai} readOnly={readOnly} k={k} onSaved={load} toast={toast} />
      )}
      {node}
    </main>
  );
}

function NoAi() {
  return (
    <Panel>
      <Empty title={tr("Ca chưa có kết quả AI")}>{tr("Tải ảnh soi da ở tab Khám để AI phân tích.")}</Empty>
    </Panel>
  );
}

// ---------------------------------------------------------------------------------------------- tab Khám
function ExamTab({
  caseData,
  ai,
  readOnly,
  reload,
  setAi,
  setCase,
  toast,
}: {
  caseData: CaseItem;
  ai: AIState | null;
  readOnly: boolean;
  reload: () => Promise<void>;
  setAi: (a: AIState) => void;
  setCase: (c: CaseItem) => void;
  toast: (t: string, tone?: "ok" | "error") => void;
}) {
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [confirmUpload, setConfirmUpload] = useState<File | null>(null);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const [flash, setFlash] = useState<Set<string>>(new Set());
  const [pair, setPair] = useState<{ target: string; rival: string } | null>(null);
  const [customEx, setCustomEx] = useState<Explanation | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const derm = [...(caseData.images ?? [])].reverse().find((i) => i.id === ai?.image_id) ?? [...(caseData.images ?? [])].reverse().find((i) => i.image_type === "dermoscopy");
  const clinical = (caseData.images ?? []).filter((i) => i.image_type === "clinical");
  const canUpload = !readOnly && ["assigned", "analyzed", "reviewing"].includes(caseData.status);

  async function upload(file: File) {
    setUploading(true);
    const form = new FormData();
    form.append("file", file);
    form.append("image_type", "dermoscopy");
    try {
      const out = await api<{ results: Results; case: CaseItem }>(`/cases/${caseData.id}/images`, { form });
      setCase(out.case);
      toast(tr("AI đã phân tích xong ({ms} ms cho GA-ECBM)", { ms: out.results.ga_ecbm.analyze_ms ?? "?" }));
      await reload();
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setUploading(false);
      setConfirmUpload(null);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  /** Mở ca đang chờ từ thông báo thì nhận ca ngay tại đây, không phải quay lại danh sách. */
  async function claim() {
    setBusy(true);
    try {
      setCase(await api<CaseItem>(`/cases/${caseData.id}/claim`, { method: "POST" }));
      toast(tr("Đã nhận ca {code}", { code: caseData.code }));
    } catch (e) {
      toast((e as Error).message, "error");
      await reload();
    } finally {
      setBusy(false);
    }
  }

  async function setVerified(next: Verified) {
    if (!ai) return;
    setBusy(true);
    const before = ai.results.ga_ecbm.concepts ?? {};
    try {
      const out = await api<{ results: Results; explanation: Explanation; current_verified: Verified; history: ReviewEntry[]; case_status: string }>(`/cases/${caseData.id}/concepts`, {
        method: "PUT",
        body: { verified: orderedVerified(next) },
      });
      // Nhóm chưa xác minh mà GA-ECBM tự đổi trạng thái: làm nổi bật 2 giây.
      const changed = new Set<string>();
      for (const g of CONCEPT_ORDER) {
        if (next[g] === undefined && before[g]?.prediction !== out.results.ga_ecbm.concepts?.[g]?.prediction) changed.add(g);
      }
      if (ai.results.ga_ecbm.prediction !== out.results.ga_ecbm.prediction) changed.add("__dx");
      setFlash(changed);
      setTimeout(() => setFlash(new Set()), 2000);
      setAi({ ...ai, results: out.results, explanation: out.explanation, current_verified: out.current_verified, history: out.history, case_status: out.case_status });
      setCustomEx(null);
      setPair(null);
      if (out.case_status !== caseData.status) setCase({ ...caseData, status: out.case_status });
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function changePair(target: string, rival: string) {
    if (!ai || target === rival) return;
    setPair({ target, rival });
    try {
      setCustomEx(await api<Explanation>(`/cases/${caseData.id}/ai/explain`, { body: { verified: ai.current_verified, target, rival } }));
    } catch (e) {
      toast((e as Error).message, "error");
    }
  }

  const uploader = (
    <input
      ref={fileRef}
      type="file"
      accept="image/jpeg,image/png"
      hidden
      onChange={(e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        if (ai) setConfirmUpload(f);
        else upload(f);
      }}
    />
  );

  const info = (
    <Panel title={tr("Thông tin bệnh nhân gửi")}>
      <dl className="dl">
        <dt>{tr("Triệu chứng")}</dt>
        <dd>{caseData.symptoms.length ? caseData.symptoms.map((s) => SYMPTOM_VI[s]).join(", ") : tr("Không ghi")}</dd>
        <dt>{tr("Mô tả")}</dt>
        <dd>{(caseData.is_demo ? tServer(caseData.patient_note ?? "") : caseData.patient_note) || "—"}</dd>
        {caseData.patient.medical_history && (
          <>
            <dt>{tr("Tiền sử")}</dt>
            <dd>{caseData.patient.medical_history}</dd>
          </>
        )}
        <dt>{tr("Ngày gửi")}</dt>
        <dd>{dateVi(caseData.created_at, true)}</dd>
      </dl>
      {clinical.length > 0 && (
        <>
          <div className="faint small" style={{ margin: "12px 0 6px" }}>{tr("Ảnh lâm sàng (chỉ tham khảo, không đưa vào AI)")}</div>
          <div className="thumbs">
            {clinical.map((im) => (
              <AuthImage key={im.id} path={`/images/${im.id}/thumbnail`} alt={tr("Ảnh lâm sàng")} className="thumb" onClick={() => setLightbox(`/images/${im.id}`)} />
            ))}
          </div>
        </>
      )}
    </Panel>
  );

  if (!ai) {
    return (
      <div className="exam-grid exam-grid-empty">
        <div className="stack">{info}</div>
        <Panel title={tr("Ảnh soi da")}>
          {uploader}
          <div className="dropzone">
            <Icon name="upload" size={28} />
            <strong>{tr("Tải ảnh soi da để AI phân tích")}</strong>
            <span className="muted small">{tr("JPG hoặc PNG, tối đa 10 MB, cạnh ngắn từ 224 px. Chỉ ảnh chụp qua máy soi da.")}</span>
            {canUpload ? (
              <Button variant="primary" busy={uploading} onClick={() => fileRef.current?.click()}>
                {uploading ? tr("AI đang phân tích") : tr("Chọn ảnh soi da")}
              </Button>
            ) : caseData.status === "pending" && !readOnly ? (
              <>
                <span className="faint small">{tr("Nhận ca trước khi tải ảnh.")}</span>
                <Button variant="primary" busy={busy} onClick={claim}>
                  {tr("Nhận ca")}
                </Button>
              </>
            ) : (
              <span className="faint small">{tr("Không thể tải ảnh cho ca này.")}</span>
            )}
          </div>
        </Panel>
        <Lightbox path={lightbox} onClose={() => setLightbox(null)} />
      </div>
    );
  }

  const ga = ai.results.ga_ecbm;
  const initial = ai.initial_results.ga_ecbm;
  const verified = ai.current_verified;
  const k = Object.keys(verified).length;
  const ex = customEx ?? ai.explanation;
  const target = pair?.target ?? ex.target;
  const rival = pair?.rival ?? ex.rival;
  const changedDx = ga.prediction !== initial.prediction;

  return (
    <>
      {uploader}
      <div className="exam-grid">
        {/* Cột 1: ảnh */}
        <div className="stack">
          <Panel
            flush
            title={tr("Ảnh soi da")}
            actions={
              canUpload && (
                <Button size="sm" variant="ghost" busy={uploading} onClick={() => fileRef.current?.click()}>
                  {tr("Tải ảnh mới")}
                </Button>
              )
            }
          >
            {derm ? (
              <AuthImage path={`/images/${derm.id}`} alt={tr("Ảnh soi da")} className="derm-img" onClick={() => setLightbox(`/images/${derm.id}`)} />
            ) : (
              <div className="img-ph">{tr("Không có ảnh")}</div>
            )}
            <div className="derm-meta faint small">
              {derm && `${derm.width} × ${derm.height} px`} {tr("· phân tích lúc")} {dateVi(ai.created_at, true)}
            </div>
          </Panel>
          {info}
        </div>

        {/* Cột 2: gợi ý GA-ECBM và 7 nhóm khái niệm */}
        <div className="stack">
          {/* Đáp án của ca mẫu không hiện ở tab này, chỉ hiện ở tab So sánh mô hình (R-6). */}
          <Panel title={tr("Gợi ý của GA-ECBM")}>
            <div className={`dx ${flash.has("__dx") ? "is-flash" : ""}`}>
              <div>
                <div className="dx-name">{CLASS_VI[ga.prediction]}</div>
                <div className="faint small mono">{ga.prediction}</div>
              </div>
              <div className="dx-p mono">{((ga.probabilities[ga.prediction] ?? 0) * 100).toFixed(1)}%</div>
            </div>
            {changedDx && (
              <div className="notice notice-info small" style={{ margin: "12px 0" }}>
                {tr("Sau khi xác minh {k} nhóm, gợi ý đổi từ {a} sang {b}.", {
                  k,
                  a: `${CLASS_VI[initial.prediction]} (${initial.prediction})`,
                  b: `${CLASS_VI[ga.prediction]} (${ga.prediction})`,
                })}
              </div>
            )}
            <div style={{ marginTop: 16 }}>
              <ProbBars probabilities={ga.probabilities} />
            </div>
            <div className="wk">
              <span>{tr("Trọng số ảnh")}</span>
              <span>{withMath("{w}", { w: gateAt(k, ga.image_weight_w_k ?? 1) })}</span>
              <p className="faint small">{tr("Xác minh càng nhiều nhóm thì phần ảnh càng nhẹ.")}</p>
            </div>
          </Panel>
          <Panel
            flush
            title={tr("7 nhóm khái niệm")}
            actions={
              <>
                {busy && <span className="spinner" aria-label={tr("Đang tính lại")} />}
                <Button size="sm" variant="ghost" onClick={() => setShowGuide(true)}>
                  <Icon name="book" size={14} /> {tr("Ý nghĩa")}
                </Button>
                {!readOnly && (
                  <Button size="sm" variant="ghost" disabled={busy || k === 0} onClick={() => setVerified({})}>
                    <Icon name="reset" size={14} /> {tr("Đặt lại")}
                  </Button>
                )}
              </>
            }
          >
            <div className="concepts">
              {CONCEPT_ORDER.map((g) => (
                <ConceptRow
                  key={g}
                  group={g}
                  initial={initial.concepts?.[g]}
                  current={ga.concepts?.[g]}
                  verifiedState={verified[g]}
                  disabled={readOnly || busy}
                  flash={flash.has(g)}
                  onChange={(state) => {
                    const next = { ...verified };
                    if (state === null) delete next[g];
                    else next[g] = state;
                    setVerified(next);
                  }}
                />
              ))}
            </div>
            <div className="concepts-foot">
              <span className="muted small">{tr("Đã xác minh")} {k}{tr("/7 nhóm. Nhóm chưa xem được GA-ECBM tự cập nhật theo các nhóm đã xác minh.")}</span>
            </div>
          </Panel>
        </div>

        {/* Cột 3: vì sao */}
        <div className="stack">
          <Panel title={tr("Vì sao GA-ECBM gợi ý như vậy")}>
            <p className="muted small">{tr("Mỗi thanh là điểm của một yếu tố khi so hai lớp. Thanh càng dài thì yếu tố đó đẩy kết quả càng mạnh.")}</p>
            <div className="row small" style={{ margin: "12px 0" }}>
              <span className="muted">{tr("So")}</span>
              <select className="select select-sm" value={target} aria-label={tr("Lớp thứ nhất")} onChange={(e) => changePair(e.target.value, e.target.value === rival ? target : rival)}>
                {CLASSES.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
              <span className="muted">{tr("với")}</span>
              <select className="select select-sm" value={rival} aria-label={tr("Lớp thứ hai")} onChange={(e) => changePair(target, e.target.value)}>
                {CLASSES.filter((c) => c !== target).map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </div>
            <ExplainChart ex={ex} k={k} concepts={ga.concepts} />
            <p className="explain-text">{explainSentence(ex, ga.probabilities, k)}</p>
            <p className="faint small" style={{ marginTop: 8 }}>
              {tr("Nhóm chưa xác minh được tính trên mọi trạng thái có thể, không chỉ trạng thái AI đoán.")}
            </p>
          </Panel>
        </div>
      </div>

      <div className="exam-foot">
        <span className="muted small">{tr("Gợi ý của AI chỉ để tham khảo. Bác sĩ chịu trách nhiệm kết luận.")}</span>
        <Button size="sm" variant="ghost" onClick={() => setShowHistory(true)}>
          <Icon name="history" size={14} /> {tr("Lịch sử sửa khái niệm ({n})", { n: ai.history.length })}
        </Button>
      </div>

      <Modal title={tr("Lịch sử sửa khái niệm")} open={showHistory} onClose={() => setShowHistory(false)} wide>
        {ai.history.length === 0 ? (
          <Empty title={tr("Chưa có lần sửa nào")} />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Thời gian")}</th>
                  <th>{tr("Nhóm")}</th>
                  <th>{tr("AI ban đầu")}</th>
                  <th>{tr("Từ → sang")}</th>
                  <th>{tr("Hành động")}</th>
                  <th>{tr("Bác sĩ")}</th>
                </tr>
              </thead>
              <tbody>
                {ai.history.map((h) => (
                  <tr key={h.id}>
                    <td className="small">{dateVi(h.created_at, true)}</td>
                    <td>{groupName(h.group)}</td>
                    <td className="small"><StateName group={h.group} state={h.ai_state} /></td>
                    <td className="small">
                      {h.from ? <StateName group={h.group} state={h.from} /> : tr("chưa xem")} → {h.to ? <StateName group={h.group} state={h.to} /> : tr("chưa xem")}
                    </td>
                    <td>
                      <Badge tone={h.action === "confirm" ? "ok" : h.action === "correct" ? "accent" : "neutral"}>{REVIEW_ACTION_VI[h.action]}</Badge>
                    </td>
                    <td className="small">{h.doctor}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Modal>
      <Modal
        title={tr("Tải ảnh soi da mới")}
        open={!!confirmUpload}
        onClose={() => setConfirmUpload(null)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmUpload(null)}>{tr("Huỷ")}</Button>
            <Button variant="primary" busy={uploading} onClick={() => confirmUpload && upload(confirmUpload)}>{tr("Tải và phân tích lại")}</Button>
          </>
        }
      >
        <p>{tr("AI sẽ chạy lại trên ảnh mới và bảng khái niệm được đặt lại. Các lần sửa cũ vẫn còn trong lịch sử.")}</p>
      </Modal>
      <Lightbox path={lightbox} onClose={() => setLightbox(null)} />
      <ConceptGuide open={showGuide} onClose={() => setShowGuide(false)} />
    </>
  );
}
