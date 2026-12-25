import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { CaseItem } from "../api/types";
import { Button, Field, Icon, PageHeader, Panel } from "../components/ui";
import { LOCATION_VI, SYMPTOM_VI } from "../i18n/vi";
import { t as tr } from "../lib/i18n";

const MAX_FILES = 3;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);

interface SelectedFile {
  id: string;
  file: File;
  preview: string;
}

export default function PatientNewCase() {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const previewsRef = useRef<SelectedFile[]>([]);

  const [location, setLocation] = useState("");
  const [duration, setDuration] = useState("");
  const [symptoms, setSymptoms] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [files, setFiles] = useState<SelectedFile[]>([]);
  const [fileError, setFileError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [createdCaseId, setCreatedCaseId] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    previewsRef.current = files;
  }, [files]);

  useEffect(() => {
    return () => {
      previewsRef.current.forEach((f) => URL.revokeObjectURL(f.preview));
    };
  }, []);

  function toggleSymptom(code: string) {
    setSymptoms((prev) => (prev.includes(code) ? prev.filter((s) => s !== code) : [...prev, code]));
  }

  function onPickFiles(e: ChangeEvent<HTMLInputElement>) {
    const chosen = Array.from(e.target.files ?? []);
    e.target.value = "";
    if (chosen.length === 0) return;

    setFileError(null);
    const next: SelectedFile[] = [];
    const remaining = MAX_FILES - files.length;
    if (remaining <= 0) {
      setFileError(tr("Chỉ được đính kèm tối đa {n} ảnh lâm sàng.", { n: MAX_FILES }));
      return;
    }

    for (const file of chosen) {
      if (next.length >= remaining) {
        setFileError(tr("Chỉ lấy thêm {r} ảnh để không vượt quá {n} ảnh.", { r: remaining, n: MAX_FILES }));
        break;
      }
      if (!ALLOWED_TYPES.has(file.type)) {
        setFileError(tr("Chỉ chấp nhận ảnh định dạng JPG hoặc PNG."));
        continue;
      }
      if (file.size > MAX_FILE_BYTES) {
        setFileError(tr("Ảnh \"{f}\" vượt quá 10 MB.", { f: file.name }));
        continue;
      }
      next.push({
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        file,
        preview: URL.createObjectURL(file),
      });
    }

    if (next.length > 0) setFiles((prev) => [...prev, ...next]);
  }

  function removeFile(id: string) {
    setFiles((prev) => {
      const target = prev.find((f) => f.id === id);
      if (target) URL.revokeObjectURL(target.preview);
      return prev.filter((f) => f.id !== id);
    });
    setFileError(null);
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!location) {
      setSubmitError(tr("Vui lòng chọn vị trí tổn thương."));
      return;
    }

    setBusy(true);
    setSubmitError(null);
    let caseId = createdCaseId;
    try {
      if (!caseId) {
        const created = await api<CaseItem>("/cases", {
          method: "POST",
          body: {
            lesion_location: location,
            duration_text: duration.trim() || null,
            symptoms,
            patient_note: note.trim() || null,
          },
        });
        caseId = created.id;
        setCreatedCaseId(caseId);
      }

      const uploadedIds = new Set<string>();
      try {
        for (const item of files) {
          const form = new FormData();
          form.append("file", item.file);
          form.append("image_type", "clinical");
          await api(`/cases/${caseId}/images`, { method: "POST", form });
          uploadedIds.add(item.id);
        }
      } finally {
        if (uploadedIds.size > 0) {
          setFiles((prev) => {
            prev.forEach((f) => {
              if (uploadedIds.has(f.id)) URL.revokeObjectURL(f.preview);
            });
            return prev.filter((f) => !uploadedIds.has(f.id));
          });
        }
      }

      navigate(`/patient/cases/${caseId}`, { replace: true });
    } catch (err) {
      const msg = (err as Error).message;
      if (caseId) {
        setSubmitError(tr("Đã tạo yêu cầu khám nhưng chưa tải xong ảnh: {m}", { m: msg }));
      } else {
        setSubmitError(msg);
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="main main-narrow">
      <PageHeader
        title={tr("Gửi yêu cầu khám mới")}
        sub={tr("Điền thông tin tổn thương da để bác sĩ tiếp nhận và xem xét.")}
        actions={
          <Link to="/patient" className="btn btn-secondary btn-sm">
            <Icon name="back" size={14} />
            {tr("Về danh sách ca")}
          </Link>
        }
      />

      <Panel>
        <form className="stack" onSubmit={onSubmit}>
          <div className="form-grid">
            <Field label={tr("Vị trí tổn thương")}>
              <select
                className="select"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                required
                disabled={busy || createdCaseId !== null}
              >
                <option value="">{tr("Chọn vị trí tổn thương")}</option>
                {Object.entries(LOCATION_VI).map(([code, label]) => (
                  <option key={code} value={code}>
                    {label}
                  </option>
                ))}
              </select>
            </Field>

            <Field label={tr("Thời gian xuất hiện")} hint={tr("Ví dụ: 2 tuần, 3 tháng, từ nhỏ")}>
              <input
                className="input"
                type="text"
                maxLength={100}
                placeholder={tr("Nhập thời gian xuất hiện")}
                value={duration}
                onChange={(e) => setDuration(e.target.value)}
                disabled={busy || createdCaseId !== null}
              />
            </Field>

            <div className="span-2">
              <div className="field">
                <span className="field-label">{tr("Triệu chứng")}</span>
                <div className="chips">
                  {Object.entries(SYMPTOM_VI).map(([code, label]) => {
                    const active = symptoms.includes(code);
                    return (
                      <button
                        key={code}
                        type="button"
                        aria-pressed={active}
                        className={`chip ${active ? "is-on" : ""}`}
                        onClick={() => toggleSymptom(code)}
                        disabled={busy || createdCaseId !== null}
                      >
                        {active && <Icon name="check" size={14} />}
                        {label}
                      </button>
                    );
                  })}
                </div>
                <span className="field-hint">{tr("Có thể chọn nhiều mục.")}</span>
              </div>
            </div>

            <div className="span-2">
              <Field label={tr("Mô tả thêm")}>
                <textarea
                  className="textarea"
                  maxLength={4000}
                  placeholder={tr("Mô tả thay đổi gần đây hoặc thông tin bạn muốn bác sĩ lưu ý.")}
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  disabled={busy || createdCaseId !== null}
                />
              </Field>
            </div>

            <div className="span-2">
              <div className={`field ${fileError ? "has-error" : ""}`}>
                <span className="field-label">{tr("Ảnh lâm sàng (tuỳ chọn, tối đa 3 ảnh JPG/PNG, mỗi ảnh ≤ 10 MB)")}</span>
                <div className="stack-sm">
                  <div className="notice notice-info">
                    <Icon name="info" size={16} />
                    <span>{tr("Ảnh chụp điện thoại chỉ để bác sĩ tham khảo, không đưa vào AI.")}</span>
                  </div>

                  {files.length < MAX_FILES && (
                    <div>
                      <input
                        ref={inputRef}
                        type="file"
                        accept="image/jpeg,image/png"
                        multiple
                        hidden
                        onChange={onPickFiles}
                      />
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        disabled={busy}
                        onClick={() => inputRef.current?.click()}
                      >
                        <Icon name="upload" size={14} />
                        {tr("Chọn ảnh ({files_length}/{MAX_FILES})", { files_length: files.length, MAX_FILES })}
                      </Button>
                    </div>
                  )}

                  {files.length > 0 && (
                    <div className="pt-img-grid">
                      {files.map((item) => (
                        <div key={item.id} className="pt-img-card">
                          <img src={item.preview} alt={item.file.name} />
                          <div className="pt-img-meta">
                            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                              {item.file.name}
                            </span>
                            <button
                              type="button"
                              className="icon-btn"
                              style={{ width: 24, height: 24 }}
                              aria-label={tr("Bỏ ảnh {f}", { f: item.file.name })}
                              disabled={busy}
                              onClick={() => removeFile(item.id)}
                            >
                              <Icon name="x" size={14} />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                {fileError && <span className="field-error">{fileError}</span>}
              </div>
            </div>
          </div>

          {submitError && (
            <div className="notice notice-danger">
              <div className="stack-sm">
                <span>{submitError}</span>
                {createdCaseId !== null && (
                  <Link to={`/patient/cases/${createdCaseId}`} style={{ fontWeight: 500 }}>
                    {tr("Mở trang ca vừa tạo để kiểm tra hoặc tải lại ảnh")}
                  </Link>
                )}
              </div>
            </div>
          )}

          <div className="row" style={{ justifyContent: "flex-end", paddingTop: 4 }}>
            <Link to="/patient" className="btn btn-ghost btn-md">
              {tr("Huỷ bỏ")}
            </Link>
            <Button type="submit" variant="primary" busy={busy}>
              {tr("Gửi yêu cầu khám")}
            </Button>
          </div>
        </form>
      </Panel>
    </main>
  );
}
