// S-14 Ca mẫu: tạo ca từ tập validation Derm7pt cho bệnh nhân giả (UC-18). Chỉ có khi DEMO_MODE bật.
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { CaseItem } from "../api/types";
import { StateName } from "../components/ConceptGuide";
import { AuthImage, Badge, Button, Empty, ErrorBox, Field, Modal, PageHeader, Panel, Spinner, useToast } from "../components/ui";
import { groupName } from "../i18n/concepts";
import { CLASSES, CLASS_VI, CONCEPT_ORDER } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

interface DemoItem {
  source_index: number;
  label: string;
  diagnosis: string;
  concepts: Record<string, string>;
  non_absent: number;
  suggested: boolean;
  existing_case: string | null;
}

export default function DemoCases() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [label, setLabel] = useState("");
  const [pick, setPick] = useState<DemoItem | null>(null);
  const [patientId, setPatientId] = useState("");
  const [doctorId, setDoctorId] = useState("");
  const [busy, setBusy] = useState(false);
  const { toast, node } = useToast();
  const list = useApi<{ items: DemoItem[]; total: number }>("/demo/cases");
  const patients = useApi<{ id: number; full_name: string }[]>("/demo/patients");
  const doctors = useApi<{ id: number; full_name: string }[]>(user?.role === "admin" ? "/admin/doctors" : null);

  const items = useMemo(() => {
    const all = list.data?.items ?? [];
    const rows = label ? all.filter((i) => i.label === label) : all;
    return [...rows].sort((a, b) => Number(b.suggested) - Number(a.suggested));
  }, [list.data, label]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const i of list.data?.items ?? []) c[i.label] = (c[i.label] ?? 0) + 1;
    return c;
  }, [list.data]);

  async function create() {
    if (!pick) return;
    setBusy(true);
    try {
      const c = await api<CaseItem>(`/demo/cases/${pick.source_index}`, {
        body: { patient_id: Number(patientId), doctor_id: doctorId ? Number(doctorId) : undefined },
      });
      toast(tr("Đã tạo ca {code}", { code: c.code }));
      navigate(`/doctor/cases/${c.id}`);
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  }

  if (list.error) return <main className="main"><ErrorBox message={list.error} onRetry={list.reload} /></main>;

  return (
    <main className="main">
      <PageHeader
        title={tr("Ca mẫu Derm7pt")}
        sub={tr("Ảnh soi da trong tập validation (không phải tập test), có sẵn đáp án chẩn đoán và 7 nhóm khái niệm. Ca tạo ra gắn với bệnh nhân giả.")}
      />
      <div className="notice notice-warn" style={{ marginBottom: 16 }}>
        {tr("Ảnh Derm7pt chỉ dùng trên máy chạy demo. Không đưa ảnh lên mạng công khai. Tắt chức năng này bằng DEMO_MODE=false.")}
      </div>
      <Panel flush>
        <div className="toolbar">
          <div className="chips">
            <button className={`chip ${label === "" ? "is-on" : ""}`} onClick={() => setLabel("")}>
              {tr("Tất cả")} <span className="mono faint small">{list.data?.total ?? ""}</span>
            </button>
            {CLASSES.map((c) => (
              <button key={c} className={`chip ${label === c ? "is-on" : ""}`} onClick={() => setLabel(c)}>
                {CLASS_VI[c]} <span className="mono faint small">{counts[c] ?? 0}</span>
              </button>
            ))}
          </div>
        </div>
        {list.loading && !list.data ? (
          <Spinner />
        ) : items.length === 0 ? (
          <Empty title={tr("Không có ca nào")} />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Ảnh")}</th>
                  <th>{tr("Mã nguồn")}</th>
                  <th>{tr("Đáp án")}</th>
                  <th>{tr("Dấu hiệu có trên ảnh")}</th>
                  <th>{tr("Đã có ca")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {items.slice(0, 120).map((i) => (
                  <tr key={i.source_index} className={i.suggested ? "row-main" : ""}>
                    <td>
                      <AuthImage path={`/demo/cases/${i.source_index}/thumbnail`} alt={tr("Ca mẫu {n}", { n: i.source_index })} className="thumb" />
                    </td>
                    <td>
                      <span className="mono">#{i.source_index}</span>
                      {i.suggested && <div><Badge tone="accent">{tr("Ca minh hoạ")}</Badge></div>}
                    </td>
                    <td>
                      <span className="mono">{i.label}</span> {CLASS_VI[i.label]}
                      <div className="faint small">{i.diagnosis}</div>
                    </td>
                    <td className="small">
                      {CONCEPT_ORDER.filter((g) => i.concepts[g] !== "absent").map((g) => (
                        <div key={g}>{groupName(g)}: <StateName group={g} state={i.concepts[g]} /></div>
                      ))}
                      {i.non_absent === 0 && <span className="faint">{tr("Không có dấu hiệu nào trong 7 nhóm")}</span>}
                    </td>
                    <td className="mono small">{i.existing_case ?? "—"}</td>
                    <td className="cell-end">
                      <Button size="sm" onClick={() => { setPick(i); setPatientId(String(patients.data?.[0]?.id ?? "")); }}>
                        {tr("Tạo ca")}
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {items.length > 120 && <p className="faint small" style={{ padding: 12 }}>{tr("Hiện 120/")}{items.length} {tr("ca. Lọc theo lớp để xem thêm.")}</p>}
          </div>
        )}
      </Panel>
      <Modal
        title={tr("Tạo ca từ mẫu #{n}", { n: pick?.source_index ?? "" })}
        open={!!pick}
        onClose={() => setPick(null)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setPick(null)}>{tr("Huỷ")}</Button>
            <Button variant="primary" busy={busy} disabled={!patientId || (user?.role === "admin" && !doctorId)} onClick={create}>
              {tr("Tạo và chạy AI")}
            </Button>
          </>
        }
      >
        <div className="stack">
          {pick?.existing_case && <div className="notice notice-info small">{tr("Ảnh này đã có ca")} {pick.existing_case}{tr(". Vẫn tạo được ca mới.")}</div>}
          <Field label={tr("Bệnh nhân giả")}>
            {patients.data && patients.data.length === 0 ? (
              <p className="muted small">{tr("Chưa có bệnh nhân giả. Chạy scripts/seed_demo.py.")}</p>
            ) : (
              <select className="select" value={patientId} onChange={(e) => setPatientId(e.target.value)}>
                {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.full_name}</option>)}
              </select>
            )}
          </Field>
          {user?.role === "admin" && (
            <Field label={tr("Bác sĩ phụ trách")}>
              <select className="select" value={doctorId} onChange={(e) => setDoctorId(e.target.value)}>
                <option value="">{tr("Chọn bác sĩ")}</option>
                {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.full_name}</option>)}
              </select>
            </Field>
          )}
          <p className="muted small">{tr("Ca được giao ngay cho")} {user?.role === "doctor" ? tr("bạn") : tr("bác sĩ đã chọn")}{tr(", AI chạy trên ảnh soi da gốc. Đáp án chỉ hiện cho bác sĩ.")}</p>
        </div>
      </Modal>
      {node}
      <p className="faint small" style={{ marginTop: 12 }}>
        {tr("Xem các ca đã tạo ở")} <Link to={user?.role === "admin" ? "/admin/cases" : "/doctor"}>{tr("danh sách ca")}</Link>.
      </p>
    </main>
  );
}
