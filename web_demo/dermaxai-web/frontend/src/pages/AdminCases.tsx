// S-13 Quản lý ca (UC-16): xem mọi ca, giao / chuyển ca cho bác sĩ, mở ca ở chế độ chỉ xem.
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { CaseItem, Page } from "../api/types";
import { Button, ChecklistMeter, Empty, ErrorBox, Field, Modal, PageHeader, Pager, Panel, Spinner, StatusBadge, useToast } from "../components/ui";
import { CASE_STATUS_VI, dateVi } from "../i18n/vi";
import ExportCases from "../components/ExportCases";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

export default function AdminCases() {
  const [status, setStatus] = useState("");
  const [demo, setDemo] = useState("");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [assigning, setAssigning] = useState<CaseItem | null>(null);
  const [doctorId, setDoctorId] = useState("");
  const [busy, setBusy] = useState(false);
  const { toast, node } = useToast();
  const { data, error, loading, reload } = useApi<Page<CaseItem>>("/cases", { status, is_demo: demo, q: query, page, page_size: 20 });
  const doctors = useApi<{ id: number; full_name: string }[]>("/admin/doctors");

  async function assign() {
    if (!assigning) return;
    setBusy(true);
    try {
      await api(`/cases/${assigning.id}/assign`, { body: { doctor_id: Number(doctorId) } });
      toast(tr("Đã giao ca {code}", { code: assigning.code }));
      setAssigning(null);
      await reload();
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  }

  const counts = data?.counts ?? {};
  return (
    <main className="main">
      <PageHeader title={tr("Quản lý ca")} sub={tr("Mọi ca trong hệ thống. Quản trị viên chỉ xem nội dung khám, không sửa khái niệm hay ký kết luận.")} actions={<ExportCases onError={(m) => toast(m, "error")} />} />
      {error && <ErrorBox message={error} onRetry={reload} />}
      <Panel flush>
        <form className="toolbar" onSubmit={(e) => { e.preventDefault(); setQuery(q); setPage(1); }}>
          <input className="input" placeholder={tr("Mã ca hoặc tên bệnh nhân")} value={q} onChange={(e) => setQ(e.target.value)} />
          <select className="select select-auto" value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }}>
            <option value="">{tr("Mọi trạng thái")}</option>
            {Object.entries(CASE_STATUS_VI).map(([k, v]) => (
              <option key={k} value={k}>{v} {counts[k] != null ? `(${counts[k]})` : ""}</option>
            ))}
          </select>
          <select className="select select-auto" value={demo} onChange={(e) => { setDemo(e.target.value); setPage(1); }}>
            <option value="">{tr("Ca thật và ca mẫu")}</option>
            <option value="false">{tr("Chỉ ca thật")}</option>
            <option value="true">{tr("Chỉ ca mẫu")}</option>
          </select>
          <Button type="submit">{tr("Tìm")}</Button>
        </form>
        {loading && !data ? (
          <Spinner />
        ) : !data || data.items.length === 0 ? (
          <Empty title={tr("Không có ca phù hợp")} />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Mã ca")}</th>
                  <th>{tr("Bệnh nhân")}</th>
                  <th>{tr("Bác sĩ")}</th>
                  <th>{tr("Trạng thái")}</th>
                  <th>{tr("Gợi ý AI")}</th>
                  <th>{tr("Khái niệm")}</th>
                  <th>{tr("Ngày gửi")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((c) => (
                  <tr key={c.id}>
                    <td className="mono">
                      <Link to={`/doctor/cases/${c.id}`}>{c.code}</Link>
                      {c.is_demo && <span className="tag" style={{ marginLeft: 6 }}>{tr("mẫu")}</span>}
                    </td>
                    <td>{c.patient.full_name}</td>
                    <td>{c.doctor?.full_name ?? <span className="faint">{tr("Chưa giao")}</span>}</td>
                    <td><StatusBadge status={c.status} /></td>
                    <td className="mono small">{c.ai_suggestion ?? "—"}</td>
                    <td>{c.verified_count != null && c.ai_suggestion ? <ChecklistMeter verified={c.verified_count} size="sm" /> : <span className="faint">—</span>}</td>
                    <td className="small">{dateVi(c.created_at)}</td>
                    <td className="cell-end">
                      {["pending", "assigned", "analyzed", "reviewing"].includes(c.status) && (
                        <Button size="sm" variant="ghost" onClick={() => { setAssigning(c); setDoctorId(String(c.doctor?.id ?? "")); }}>
                          {c.doctor ? tr("Chuyển ca") : tr("Giao ca")}
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      {data && <Pager page={data.page} pageSize={data.page_size} total={data.total} onPage={setPage} />}
      <Modal
        title={tr(assigning?.doctor ? "Chuyển ca {code}" : "Giao ca {code}", { code: assigning?.code ?? "" })}
        open={!!assigning}
        onClose={() => setAssigning(null)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setAssigning(null)}>{tr("Huỷ")}</Button>
            <Button variant="primary" busy={busy} disabled={!doctorId || Number(doctorId) === assigning?.doctor?.id} onClick={assign}>{tr("Xác nhận")}</Button>
          </>
        }
      >
        <Field label={tr("Bác sĩ phụ trách")}>
          <select className="select" value={doctorId} onChange={(e) => setDoctorId(e.target.value)}>
            <option value="">{tr("Chọn bác sĩ")}</option>
            {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.full_name}</option>)}
          </select>
        </Field>
        <p className="muted small" style={{ marginTop: 12 }}>{tr("Kết quả AI và lịch sử sửa khái niệm của ca được giữ nguyên. Bác sĩ và bệnh nhân nhận thông báo.")}</p>
      </Modal>
      {node}
    </main>
  );
}
