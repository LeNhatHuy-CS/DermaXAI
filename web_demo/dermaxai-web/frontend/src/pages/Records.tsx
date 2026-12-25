// Hồ sơ bệnh án ngoại trú da liễu: danh sách, tạo mới, xem / sửa, xuất Word và Excel, in.
// Biểu mẫu dựng từ /records/schema để nhãn trên web và trong tệp xuất luôn khớp nhau.
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, download } from "../api/client";
import type { Page } from "../api/types";
import { crumpleToTrash } from "../lib/crumple";
import { Button, ConfirmDialog, Empty, ErrorBox, Field, Icon, PageHeader, Pager, Spinner, StatusBadge, useToast } from "../components/ui";
import { CLASS_VI, SEX_VI, dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { getLang, t as tr } from "../lib/i18n";

interface SchemaField {
  key: string;
  label_vi: string;
  label_en: string;
  kind: string;
}
interface Schema {
  sections: { key: string; label_vi: string; label_en: string; fields: SchemaField[] }[];
  icd10: { code: string; vi: string; en: string }[];
}
interface PatientInfo {
  id: number;
  full_name: string;
  email: string | null;
  date_of_birth: string | null;
  age: number | null;
  sex: string | null;
  phone: string | null;
  medical_history?: string | null;
}
interface RecordCase {
  id: number;
  code: string;
  status: string;
  created_at: string;
  doctor_name: string | null;
  final_diagnosis: string | null;
  other_diagnosis: string | null;
  signed_at: string | null;
  recommendation: string | null;
  can_open: boolean;
}
export interface RecordItem {
  id: number;
  record_no: string;
  patient: PatientInfo;
  created_at: string;
  updated_at: string;
  created_by_name: string | null;
  updated_by_name: string | null;
  dx_final: string | null;
  icd10: string | null;
  case_count: number;
  can_edit: boolean;
  data?: Record<string, string | number | boolean>;
  cases?: RecordCase[];
}

const label = (o: { label_vi: string; label_en: string }) => (getLang() === "en" ? o.label_en : o.label_vi);

// ---------------------------------------------------------------- danh sách
export function RecordsList() {
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [busy, setBusy] = useState(false);
  const { toast, node } = useToast();
  const { data, error, loading, reload } = useApi<Page<RecordItem>>("/records", { q: query, page, page_size: 20 });
  const navigate = useNavigate();
  useEffect(() => {
    const id = setTimeout(() => {
      setQuery(q.trim());
      setPage(1);
    }, 300);
    return () => clearTimeout(id);
  }, [q]);

  async function exportAll() {
    setBusy(true);
    try {
      await download("/records/export", { lang: getLang() });
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="main">
      <PageHeader
        title={tr("Hồ sơ bệnh án")}
        sub={tr("Bệnh án ngoại trú da liễu của bệnh nhân. Hồ sơ chỉ chứa nội dung bác sĩ ghi, không chứa số liệu AI.")}
        actions={
          <>
            <Button busy={busy} onClick={exportAll}>
              <Icon name="sheet" /> {tr("Xuất Excel")}
            </Button>
            <Button variant="primary" onClick={() => navigate("/records/new")}>
              <Icon name="plus" /> {tr("Tạo hồ sơ")}
            </Button>
          </>
        }
      />
      <section className="panel panel-flush">
        <div className="toolbar">
          <div className="search">
            <Icon name="search" />
            <input className="input" placeholder={tr("Tìm theo tên bệnh nhân hoặc số hồ sơ")} value={q} onChange={(e) => setQ(e.target.value)} aria-label={tr("Tìm hồ sơ")} />
          </div>
        </div>
        {error && <ErrorBox message={error} onRetry={reload} />}
        {loading && !data ? (
          <Spinner />
        ) : !data || data.items.length === 0 ? (
          <Empty title={query ? tr("Không có hồ sơ phù hợp") : tr("Chưa có hồ sơ nào")}>
            {!query && tr("Bấm Tạo hồ sơ để lập bệnh án cho bệnh nhân có ca do bạn khám, hoặc bệnh nhân khám trực tiếp.")}
          </Empty>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Số hồ sơ")}</th>
                  <th>{tr("Bệnh nhân")}</th>
                  <th>{tr("Chẩn đoán xác định")}</th>
                  <th className="num">{tr("Số ca")}</th>
                  <th>{tr("Cập nhật")}</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((r) => (
                  <tr key={r.id} className="is-clickable" onClick={() => navigate(`/records/${r.id}`)}>
                    <td className="mono">{r.record_no}</td>
                    <td>
                      <strong className="fw-500">{r.patient.full_name}</strong>
                      <div className="faint small">
                        {[r.patient.age != null ? tr("{n} tuổi", { n: r.patient.age }) : null, r.patient.sex ? SEX_VI[r.patient.sex] : null, r.patient.phone].filter(Boolean).join(" · ")}
                      </div>
                    </td>
                    <td>
                      {r.dx_final ?? <span className="faint">{tr("Chưa ghi")}</span>}
                      {r.icd10 && <span className="tag icd">{r.icd10}</span>}
                    </td>
                    <td className="num">{r.case_count}</td>
                    <td>
                      <span className="mono small">{dateVi(r.updated_at, true)}</span>
                      {r.updated_by_name && <div className="faint small">{r.updated_by_name}</div>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pager page={data.page} pageSize={data.page_size} total={data.total} onPage={setPage} />}
      </section>
      {node}
    </main>
  );
}

// ---------------------------------------------------------------- tạo mới
export function RecordNew() {
  const navigate = useNavigate();
  const { user } = useAuth();
  const [mode, setMode] = useState<"existing" | "new">("existing");
  const [q, setQ] = useState("");
  const [picked, setPicked] = useState<PatientInfo | null>(null);
  const [np, setNp] = useState({ full_name: "", date_of_birth: "", sex: "", phone: "", email: "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const cands = useApi<PatientInfo[]>("/records/candidates", { q });

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body =
        mode === "existing"
          ? { patient_id: picked?.id, data: {} }
          : { new_patient: { full_name: np.full_name.trim(), date_of_birth: np.date_of_birth || null, sex: np.sex || null, phone: np.phone || null, email: np.email || null }, data: {} };
      const r = await api<RecordItem>("/records", { body });
      navigate(`/records/${r.id}?edit=1`, { replace: true });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const ok = mode === "existing" ? !!picked : np.full_name.trim().length > 0;
  return (
    <main className="main main-narrow">
      <Link to="/records" className="back-link">
        <Icon name="back" /> {tr("Hồ sơ bệnh án")}
      </Link>
      <PageHeader title={tr("Tạo hồ sơ bệnh án")} sub={tr("Bước 1: chọn bệnh nhân. Bước 2: điền bệnh án.")} />
      <form className="set-card" onSubmit={submit}>
        <div className="set-card-body stack">
          <div className="seg-group" role="radiogroup" aria-label={tr("Bệnh nhân")}>
            <button type="button" role="radio" aria-checked={mode === "existing"} className={mode === "existing" ? "is-on" : ""} onClick={() => setMode("existing")}>
              {tr("Bệnh nhân đã có trong hệ thống")}
            </button>
            <button type="button" role="radio" aria-checked={mode === "new"} className={mode === "new" ? "is-on" : ""} onClick={() => setMode("new")}>
              {tr("Bệnh nhân khám trực tiếp")}
            </button>
          </div>
          {mode === "existing" ? (
            <>
              <div className="search">
                <Icon name="search" />
                <input className="input" placeholder={tr("Tìm bệnh nhân")} value={q} onChange={(e) => setQ(e.target.value)} />
              </div>
              <p className="faint small">
                {user?.role === "doctor" ? tr("Chỉ hiện bệnh nhân có ca do bạn khám và chưa có hồ sơ.") : tr("Chỉ hiện bệnh nhân chưa có hồ sơ.")}
              </p>
              {cands.loading && !cands.data ? (
                <Spinner />
              ) : !cands.data || cands.data.length === 0 ? (
                <Empty title={tr("Không có bệnh nhân phù hợp")} />
              ) : (
                <ul className="pick-list" role="listbox">
                  {cands.data.map((p) => (
                    <li key={p.id}>
                      <button type="button" role="option" aria-selected={picked?.id === p.id} className={picked?.id === p.id ? "is-on" : ""} onClick={() => setPicked(p)}>
                        <strong>{p.full_name}</strong>
                        <span className="faint small">
                          {[p.age != null ? tr("{n} tuổi", { n: p.age }) : null, p.sex ? SEX_VI[p.sex] : null, p.email].filter(Boolean).join(" · ")}
                        </span>
                        {picked?.id === p.id && <Icon name="check" />}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <div className="form-grid">
              <div className="span-2">
                <Field label={tr("Họ tên")}>
                  <input className="input" value={np.full_name} onChange={(e) => setNp({ ...np, full_name: e.target.value })} autoFocus />
                </Field>
              </div>
              <Field label={tr("Ngày sinh")}>
                <input className="input" type="date" value={np.date_of_birth} onChange={(e) => setNp({ ...np, date_of_birth: e.target.value })} />
              </Field>
              <Field label={tr("Giới tính")}>
                <select className="select" value={np.sex} onChange={(e) => setNp({ ...np, sex: e.target.value })}>
                  <option value="">{tr("Không ghi")}</option>
                  {Object.entries(SEX_VI).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label={tr("Số điện thoại")}>
                <input className="input" value={np.phone} onChange={(e) => setNp({ ...np, phone: e.target.value })} />
              </Field>
              <Field label={tr("Email (tuỳ chọn)")} hint={tr("Để trống nếu bệnh nhân chưa cần tài khoản đăng nhập")}>
                <input className="input" type="email" value={np.email} onChange={(e) => setNp({ ...np, email: e.target.value })} />
              </Field>
              <p className="span-2 faint small">{tr("Bệnh nhân trong hệ thống demo là người giả.")}</p>
            </div>
          )}
          {error && <div className="notice notice-danger">{error}</div>}
        </div>
        <footer className="set-card-foot">
          <span />
          <Button variant="primary" type="submit" busy={busy} disabled={!ok}>
            {tr("Tạo hồ sơ và điền bệnh án")}
          </Button>
        </footer>
      </form>
    </main>
  );
}

// ---------------------------------------------------------------- xem / sửa
export function RecordDetail({ mine = false }: { mine?: boolean }) {
  const { id } = useParams();
  const navigate = useNavigate();
  const schema = useApi<Schema>("/records/schema");
  const rec = useApi<RecordItem | null>(mine ? "/records/mine" : `/records/${id}`);
  const [data, setData] = useState<Record<string, string | number | boolean>>({});
  const [patient, setPatient] = useState({ full_name: "", date_of_birth: "", sex: "", phone: "" });
  const [editing, setEditing] = useState(() => new URLSearchParams(location.search).has("edit"));
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const { toast, node } = useToast();
  const r = rec.data;

  useEffect(() => {
    if (!r) return;
    setData(r.data ?? {});
    setPatient({ full_name: r.patient.full_name, date_of_birth: r.patient.date_of_birth ?? "", sex: r.patient.sex ?? "", phone: r.patient.phone ?? "" });
  }, [r]);

  const dirty = useMemo(() => !!r && JSON.stringify(data) !== JSON.stringify(r.data ?? {}), [data, r]);
  const patientDirty = !!r && (patient.full_name !== r.patient.full_name || patient.date_of_birth !== (r.patient.date_of_birth ?? "") || patient.sex !== (r.patient.sex ?? "") || patient.phone !== (r.patient.phone ?? ""));

  useEffect(() => {
    if (!dirty && !patientDirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty, patientDirty]);

  if (rec.error) return <main className="main"><ErrorBox message={rec.error} onRetry={rec.reload} /></main>;
  if (rec.loading || schema.loading || !schema.data) return <main className="main"><Spinner /></main>;
  if (!r)
    return (
      <main className="main main-narrow">
        <PageHeader title={tr("Hồ sơ của tôi")} />
        <div className="set-card">
          <Empty title={tr("Bạn chưa có hồ sơ bệnh án")}>{tr("Bác sĩ sẽ lập hồ sơ khi khám cho bạn.")}</Empty>
        </div>
      </main>
    );

  async function save() {
    if (!r) return;
    setBusy("save");
    try {
      const body: Record<string, unknown> = { data };
      if (patientDirty) body.patient = { full_name: patient.full_name, date_of_birth: patient.date_of_birth || null, sex: patient.sex || null, phone: patient.phone || null };
      const out = await api<RecordItem>(`/records/${r.id}`, { method: "PUT", body });
      rec.setData(out);
      toast(tr("Đã lưu hồ sơ"));
      setEditing(false);
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  async function exp(format: "docx" | "xlsx") {
    if (!r) return;
    setBusy(format);
    try {
      await download(`/records/${r.id}/export`, { format, lang: getLang() });
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    if (!r) return;
    setBusy("delete");
    try {
      await api(`/records/${r.id}`, { method: "DELETE" });
      setConfirmDelete(false);
      await crumpleToTrash(document.querySelector<HTMLElement>(".record-layout"));
      toast(tr("Đã xoá hồ sơ {no}", { no: r.record_no }));
      navigate("/records", { replace: true });
    } catch (e) {
      toast((e as Error).message, "error");
      setBusy(null);
    }
  }

  const set = (key: string, value: string | boolean) =>
    setData((d) => {
      const next = { ...d };
      if (value === "" || value === false) delete next[key];
      else next[key] = value;
      return next;
    });
  const sections = schema.data.sections;
  const p = r.patient;

  return (
    <main className="main record-page">
      {!mine && (
        <Link to="/records" className="back-link no-print">
          <Icon name="back" /> {tr("Hồ sơ bệnh án")}
        </Link>
      )}
      <div className="page-head">
        <div>
          <h1 className="page-title">
            {p.full_name} <span className="mono faint record-no">{r.record_no}</span>
          </h1>
          <p className="page-sub">
            {[p.age != null ? tr("{n} tuổi", { n: p.age }) : null, p.sex ? SEX_VI[p.sex] : null, p.phone, p.email].filter(Boolean).join(" · ")}
          </p>
        </div>
        <div className="page-actions no-print">
          {r.can_edit && !editing && (
            <Button variant="primary" onClick={() => setEditing(true)}>
              <Icon name="edit" /> {tr("Sửa bệnh án")}
            </Button>
          )}
          <Button busy={busy === "docx"} onClick={() => exp("docx")}>
            <Icon name="doc" /> Word
          </Button>
          <Button busy={busy === "xlsx"} onClick={() => exp("xlsx")}>
            <Icon name="sheet" /> Excel
          </Button>
          <Button variant="ghost" onClick={() => window.print()} title={tr("In hồ sơ")}>
            <Icon name="printer" /> {tr("In")}
          </Button>
          {r.can_edit && !mine && (
            <Button variant="ghost" onClick={() => setConfirmDelete(true)} aria-label={tr("Xoá hồ sơ")} title={tr("Xoá hồ sơ")}>
              <Icon name="trash" />
            </Button>
          )}
        </div>
      </div>
      <p className="print-only print-title">{tr("BỆNH ÁN NGOẠI TRÚ DA LIỄU")} · {r.record_no}</p>

      <div className="record-layout">
        <nav className="record-toc no-print" aria-label={tr("Mục của hồ sơ")}>
          {sections.map((s) => (
            <a key={s.key} href={`#sec-${s.key}`}>
              {label(s)}
            </a>
          ))}
          <a href="#sec-cases">{tr("VIII. Các lần khám")}</a>
          <div className="record-meta faint small">
            <div>{tr("Lập bởi {name}", { name: r.created_by_name ?? "—" })}</div>
            <div>{tr("Cập nhật {d}", { d: dateVi(r.updated_at, true) })}</div>
          </div>
        </nav>

        <div className="record-body">
          {sections.map((s, si) => (
            <section key={s.key} id={`sec-${s.key}`} className="set-card record-sec">
              <header className="set-card-head">
                <h2>{label(s)}</h2>
              </header>
              <div className="set-card-body">
                {si === 0 && (
                  <div className="form-grid record-grid">
                    <Field label={tr("Họ tên")}>
                      {editing ? <input className="input" value={patient.full_name} onChange={(e) => setPatient({ ...patient, full_name: e.target.value })} /> : <span className="ro">{p.full_name}</span>}
                    </Field>
                    <Field label={tr("Ngày sinh")}>
                      {editing ? <input className="input" type="date" value={patient.date_of_birth} onChange={(e) => setPatient({ ...patient, date_of_birth: e.target.value })} /> : <span className="ro">{dateVi(p.date_of_birth)}</span>}
                    </Field>
                    <Field label={tr("Giới tính")}>
                      {editing ? (
                        <select className="select" value={patient.sex} onChange={(e) => setPatient({ ...patient, sex: e.target.value })}>
                          <option value="">{tr("Không ghi")}</option>
                          {Object.entries(SEX_VI).map(([k, v]) => (
                            <option key={k} value={k}>
                              {v}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <span className="ro">{p.sex ? SEX_VI[p.sex] : "—"}</span>
                      )}
                    </Field>
                    <Field label={tr("Số điện thoại")}>
                      {editing ? <input className="input" value={patient.phone} onChange={(e) => setPatient({ ...patient, phone: e.target.value })} /> : <span className="ro">{p.phone || "—"}</span>}
                    </Field>
                  </div>
                )}
                <div className={`form-grid record-grid ${si === 0 ? "mt-16" : ""}`}>
                  {s.fields.map((f) => (
                    <RecordField key={f.key} f={f} value={data[f.key]} editing={editing} onChange={(v) => set(f.key, v)} icd={schema.data!.icd10} />
                  ))}
                </div>
              </div>
            </section>
          ))}

          <section id="sec-cases" className="set-card record-sec">
            <header className="set-card-head">
              <h2>{tr("VIII. Các lần khám trên hệ thống")}</h2>
              <p>{tr("Ca khám của bệnh nhân này. Chỉ hiện kết luận đã ký.")}</p>
            </header>
            <div className="set-card-body">
              {!r.cases || r.cases.length === 0 ? (
                <p className="faint">{tr("Chưa có ca khám.")}</p>
              ) : (
                <table className="table table-plain">
                  <thead>
                    <tr>
                      <th>{tr("Mã ca")}</th>
                      <th>{tr("Ngày gửi")}</th>
                      <th>{tr("Trạng thái")}</th>
                      <th>{tr("Bác sĩ")}</th>
                      <th>{tr("Kết luận")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.cases.map((c) => (
                      <tr key={c.id}>
                        <td className="mono">
                          {c.can_open ? <Link to={`/doctor/cases/${c.id}`}>{c.code}</Link> : mine ? <Link to={`/patient/cases/${c.id}`}>{c.code}</Link> : c.code}
                        </td>
                        <td className="mono small">{dateVi(c.created_at)}</td>
                        <td>
                          <StatusBadge status={c.status} patient={mine} />
                        </td>
                        <td>{c.doctor_name ?? "—"}</td>
                        <td>
                          {c.final_diagnosis ? (
                            <>
                              {c.final_diagnosis === "OTHER" ? c.other_diagnosis : `${CLASS_VI[c.final_diagnosis]} (${c.final_diagnosis})`}
                              <div className="faint small">{tr("Ký ngày {d}", { d: dateVi(c.signed_at) })}</div>
                            </>
                          ) : (
                            <span className="faint">—</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </section>
          <p className="faint small print-note">{tr("Dữ liệu demo phục vụ khoá luận, bệnh nhân là người giả. Không dùng cho chẩn đoán thật.")}</p>
        </div>
      </div>

      {editing && (
        <div className="save-bar no-print" role="region" aria-label={tr("Lưu hồ sơ")}>
          <span className="muted">{dirty || patientDirty ? tr("Có thay đổi chưa lưu") : tr("Chưa có thay đổi")}</span>
          <div className="row">
            <Button
              variant="ghost"
              onClick={() => {
                setData(r.data ?? {});
                setPatient({ full_name: p.full_name, date_of_birth: p.date_of_birth ?? "", sex: p.sex ?? "", phone: p.phone ?? "" });
                setEditing(false);
              }}
            >
              {tr("Huỷ")}
            </Button>
            <Button variant="primary" busy={busy === "save"} disabled={!dirty && !patientDirty} onClick={save}>
              {tr("Lưu hồ sơ")}
            </Button>
          </div>
        </div>
      )}
      <ConfirmDialog open={confirmDelete} title={tr("Xoá hồ sơ")} tone="danger" confirmLabel={tr("Xoá")} busy={busy === "delete"} onConfirm={remove} onClose={() => setConfirmDelete(false)}>
        <p>{tr("Hồ sơ {no} bị xoá. Tài khoản và các ca khám của bệnh nhân vẫn giữ nguyên.", { no: r.record_no })}</p>
      </ConfirmDialog>
      {node}
    </main>
  );
}

function RecordField({ f, value, editing, onChange, icd }: { f: SchemaField; value: string | number | boolean | undefined; editing: boolean; onChange: (v: string | boolean) => void; icd: Schema["icd10"] }) {
  const text = value === undefined || value === null ? "" : String(value);
  const wide = f.kind === "area";
  if (f.kind === "check") {
    return editing ? (
      <label className="check abcde">
        <input type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} />
        <span>{label(f)}</span>
      </label>
    ) : (
      <div className={`abcde-ro ${value ? "is-on" : ""}`}>
        <Icon name={value ? "ok" : "x"} size={14} />
        <span>{label(f)}</span>
      </div>
    );
  }
  let control;
  if (!editing) {
    const shown = f.kind === "date" ? (text ? dateVi(text) : "") : text;
    control = <span className={`ro ${wide ? "ro-area" : ""}`}>{shown || "—"}</span>;
  } else if (f.kind === "area") {
    control = <textarea className="textarea" value={text} onChange={(e) => onChange(e.target.value)} rows={3} />;
  } else if (f.kind.startsWith("select:")) {
    control = (
      <select className="select" value={text} onChange={(e) => onChange(e.target.value)}>
        <option value="">{tr("Chưa chọn")}</option>
        {f.kind.slice(7).split("|").map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    );
  } else if (f.key === "icd10") {
    control = (
      <>
        <input className="input" list="icd10-list" value={text} onChange={(e) => onChange(e.target.value.toUpperCase())} placeholder="C43, D22, L82…" />
        <datalist id="icd10-list">
          {icd.map((c) => (
            <option key={c.code} value={c.code}>
              {getLang() === "en" ? c.en : c.vi}
            </option>
          ))}
        </datalist>
      </>
    );
  } else {
    control = <input className="input" type={f.kind === "num" ? "number" : f.kind === "date" ? "date" : "text"} step="any" value={text} onChange={(e) => onChange(e.target.value)} />;
  }
  return (
    <div className={wide ? "span-2" : ""}>
      <Field label={label(f)}>{control}</Field>
    </div>
  );
}
