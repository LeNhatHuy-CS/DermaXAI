import { useRef, useState, type ChangeEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { CaseItem } from "../api/types";
import { AuthImage, Button, ErrorBox, Icon, Lightbox, Modal, PageHeader, Panel, Spinner, StatusBadge, useToast } from "../components/ui";
import { CLASS_VI, LOCATION_VI, SYMPTOM_VI, dateVi } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

const MAX_CLINICAL = 3;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);

const STEPS = [
  { key: "pending", label: tr("Chờ tiếp nhận") },
  { key: "assigned", label: tr("Đã tiếp nhận") },
  { key: "examining", label: tr("Đang khám") },
  { key: "finalized", label: tr("Đã kết luận") },
];

function stepIndex(status: string): number {
  if (status === "pending") return 0;
  if (status === "assigned") return 1;
  if (status === "analyzed" || status === "reviewing") return 2;
  if (status === "finalized") return 3;
  return -1;
}

export default function PatientCase() {
  const { id } = useParams();
  const validId = id && /^\d+$/.test(id) ? id : null;
  const { data, error, loading, reload } = useApi<CaseItem>(validId ? `/cases/${validId}` : null);
  const { toast, node: toastNode } = useToast();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [zoomPath, setZoomPath] = useState<string | null>(null);
  const [cancelOpen, setCancelOpen] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [uploading, setUploading] = useState(false);

  if (!validId) {
    return (
      <main className="main main-narrow">
        <ErrorBox message={tr("Mã ca khám không hợp lệ.")} />
      </main>
    );
  }

  async function onCancel() {
    if (!data) return;
    setCancelling(true);
    try {
      await api(`/cases/${data.id}/cancel`, { method: "POST" });
      setCancelOpen(false);
      toast(tr("Đã huỷ yêu cầu khám."));
      reload();
    } catch (err) {
      toast((err as Error).message, "error");
    } finally {
      setCancelling(false);
    }
  }

  async function onAddClinicalImages(e: ChangeEvent<HTMLInputElement>) {
    if (!data) return;
    const chosen = Array.from(e.target.files ?? []);
    e.target.value = "";
    if (chosen.length === 0) return;

    const clinicalCount = (data.images ?? []).filter((im) => im.image_type === "clinical").length;
    const remaining = MAX_CLINICAL - clinicalCount;
    if (remaining <= 0) {
      toast(tr("Mỗi ca tối đa 3 ảnh lâm sàng."), "error");
      return;
    }

    const toUpload = chosen.slice(0, remaining);
    for (const file of toUpload) {
      if (!ALLOWED_TYPES.has(file.type)) {
        toast(tr("Chỉ chấp nhận ảnh định dạng JPG hoặc PNG."), "error");
        return;
      }
      if (file.size > MAX_FILE_BYTES) {
        toast(tr("Ảnh \"{f}\" vượt quá 10 MB.", { f: file.name }), "error");
        return;
      }
    }

    setUploading(true);
    let uploaded = 0;
    try {
      for (const file of toUpload) {
        const form = new FormData();
        form.append("file", file);
        form.append("image_type", "clinical");
        await api(`/cases/${data.id}/images`, { method: "POST", form });
        uploaded += 1;
      }
      toast(tr("Đã thêm ảnh lâm sàng."));
      reload();
    } catch (err) {
      toast((err as Error).message, "error");
      if (uploaded > 0) reload();
    } finally {
      setUploading(false);
    }
  }

  if (loading && !data) {
    return (
      <main className="main main-narrow">
        <Spinner />
      </main>
    );
  }

  if (error || !data) {
    return (
      <main className="main main-narrow">
        <ErrorBox message={error ?? tr("Không tìm thấy ca khám.")} onRetry={reload} />
      </main>
    );
  }

  const images = data.images ?? [];
  const clinicalCount = images.filter((im) => im.image_type === "clinical").length;
  const activeStep = stepIndex(data.status);
  const report = data.report;
  const diagnosisLabel =
    report?.final_diagnosis === "OTHER"
      ? report.other_diagnosis || tr("Khác")
      : tr(report?.final_diagnosis_vi ?? "") || (report?.final_diagnosis ? CLASS_VI[report.final_diagnosis] : null) || "—";

  return (
    <main className="main main-narrow">
      <PageHeader
        title={
          <span className="row" style={{ gap: 10 }}>
            <span className="mono">{data.code}</span>
            <StatusBadge status={data.status} patient />
          </span>
        }
        sub={tr("Gửi ngày {d}", { d: dateVi(data.created_at, true) })}
        actions={
          <>
            <Link to="/patient" className="btn btn-secondary btn-sm">
              <Icon name="back" size={14} />
              {tr("Về danh sách")}
            </Link>
            {data.status === "pending" && (
              <Button variant="danger" size="sm" onClick={() => setCancelOpen(true)}>
                {tr("Huỷ yêu cầu")}
              </Button>
            )}
          </>
        }
      />

      <div className="stack">
        {/* Thanh tiến trình 4 bước */}
        <Panel title={tr("Tiến trình xử lý")}>
          {data.status === "cancelled" ? (
            <div className="notice">
              <Icon name="info" size={16} />
              <span>{tr("Yêu cầu khám này đã được huỷ.")}</span>
            </div>
          ) : (
            <div className="pt-steps" role="list" aria-label={tr("Tiến trình ca khám")}>
              {STEPS.map((st, idx) => {
                const isDone = idx < activeStep || (idx === 3 && activeStep === 3);
                const isActive = idx === activeStep && activeStep < 3;
                return (
                  <div
                    key={st.key}
                    role="listitem"
                    className={`pt-step ${isDone ? "is-done" : ""} ${isActive ? "is-active" : ""}`}
                  >
                    <span className="pt-step-dot">{isDone ? <Icon name="check" size={14} /> : idx + 1}</span>
                    <span className="pt-step-label">{st.label}</span>
                  </div>
                );
              })}
            </div>
          )}
        </Panel>

        {/* Kết luận hoặc thông báo đang chờ */}
        {data.status === "finalized" && report ? (
          <section className="pt-report-box">
            <div className="stack">
              <div className="spread" style={{ alignItems: "flex-start" }}>
                <div>
                  <div className="small muted" style={{ marginBottom: 4 }}>
                    {tr("Kết luận của bác sĩ")}
                  </div>
                  <div className="pt-report-diag">{diagnosisLabel}</div>
                </div>
                <div className="small muted" style={{ textAlign: "right" }}>
                  <div>{tr("Bác sĩ:")} {report.doctor_name ?? "—"}</div>
                  <div>{tr("Ngày ký:")} {dateVi(report.signed_at, true)}</div>
                </div>
              </div>

              <div className="divider" style={{ margin: 0 }} />

              <dl className="pt-kv">
                <dt>{tr("Mô tả")}</dt>
                <dd style={{ whiteSpace: "pre-wrap" }}>{report.description || "—"}</dd>
                <dt>{tr("Lời dặn")}</dt>
                <dd style={{ whiteSpace: "pre-wrap" }}>{report.recommendation || "—"}</dd>
                {report.follow_up_date && (
                  <>
                    <dt>{tr("Ngày tái khám")}</dt>
                    <dd>{dateVi(report.follow_up_date)}</dd>
                  </>
                )}
              </dl>

              <p className="small muted">{tr("Kết luận do bác sĩ đưa ra.")}</p>
            </div>
          </section>
        ) : (
          data.status !== "cancelled" && (
            <div className="notice notice-info">
              <Icon name="info" size={16} />
              <span>{tr("Bác sĩ đang xem xét. Bạn sẽ nhận thông báo khi có kết luận.")}</span>
            </div>
          )
        )}

        {/* Thông tin đã gửi */}
        <Panel title={tr("Thông tin đã gửi")}>
          <dl className="pt-kv">
            <dt>{tr("Vị trí tổn thương")}</dt>
            <dd>{LOCATION_VI[data.lesion_location ?? ""] ?? "—"}</dd>
            <dt>{tr("Thời gian xuất hiện")}</dt>
            <dd>{data.duration_text || "—"}</dd>
            <dt>{tr("Triệu chứng")}</dt>
            <dd>{data.symptoms.length > 0 ? data.symptoms.map((s) => SYMPTOM_VI[s] ?? s).join(", ") : tr("Không ghi nhận")}</dd>
            <dt>{tr("Mô tả thêm")}</dt>
            <dd style={{ whiteSpace: "pre-wrap" }}>{data.patient_note || "—"}</dd>
            <dt>{tr("Bác sĩ phụ trách")}</dt>
            <dd>{data.doctor ? data.doctor.full_name : tr("Chưa phân công")}</dd>
          </dl>
        </Panel>

        {/* Ảnh của ca */}
        <Panel
          title={tr("Ảnh của ca ({n})", { n: images.length })}
          actions={
            data.status === "pending" && clinicalCount < MAX_CLINICAL ? (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png"
                  multiple
                  hidden
                  onChange={onAddClinicalImages}
                />
                <Button size="sm" variant="secondary" busy={uploading} onClick={() => fileInputRef.current?.click()}>
                  <Icon name="upload" size={14} />
                  {tr("Thêm ảnh lâm sàng ({clinicalCount}/{MAX_CLINICAL})", { clinicalCount, MAX_CLINICAL })}
                </Button>
              </>
            ) : undefined
          }
        >
          {data.status === "pending" && (
            <p className="small muted" style={{ marginBottom: 12 }}>
              {tr("Ảnh chụp điện thoại chỉ để bác sĩ tham khảo, không đưa vào AI.")}
            </p>
          )}

          {images.length === 0 ? (
            <p className="muted small">{tr("Chưa có ảnh nào được tải lên cho ca này.")}</p>
          ) : (
            <div className="pt-img-grid">
              {images.map((im) => {
                const label = im.image_type === "dermoscopy" ? tr("Ảnh soi da") : tr("Ảnh lâm sàng");
                return (
                  <div key={im.id} className="pt-img-card">
                    <AuthImage
                      path={`/images/${im.id}/thumbnail`}
                      alt={im.original_name || label}
                      onClick={() => setZoomPath(`/images/${im.id}`)}
                    />
                    <div className="pt-img-meta">
                      <span>{label}</span>
                      <span className="faint">{dateVi(im.created_at)}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Panel>
      </div>

      <Lightbox path={zoomPath} onClose={() => setZoomPath(null)} />

      <Modal
        title={tr("Huỷ yêu cầu khám")}
        open={cancelOpen}
        onClose={() => !cancelling && setCancelOpen(false)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setCancelOpen(false)} disabled={cancelling}>
              {tr("Giữ lại")}
            </Button>
            <Button variant="danger" busy={cancelling} onClick={onCancel}>
              {tr("Xác nhận huỷ")}
            </Button>
          </>
        }
      >
        <p>
          {tr("Bạn có chắc muốn huỷ yêu cầu khám")} <span className="mono">{data.code}</span>? {tr("Sau khi huỷ, bác sĩ sẽ không tiếp nhận ca này nữa.")}
        </p>
      </Modal>

      {toastNode}
    </main>
  );
}
