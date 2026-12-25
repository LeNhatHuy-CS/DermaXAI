import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { CaseItem, Page } from "../api/types";
import { Badge, Button, ChecklistMeter, Empty, ErrorBox, PageHeader, Pager, Panel, Spinner, StatusBadge, Tabs, useToast } from "../components/ui";
import { CASE_STATUS_VI, CLASS_SHORT_VI, LOCATION_VI, SYMPTOM_VI, dateVi } from "../i18n/vi";
import ExportCases from "../components/ExportCases";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

type Scope = "mine" | "pool";

export default function DoctorHome() {
  const { user } = useAuth();
  const samples = user?.demo_mode !== false;
  const navigate = useNavigate();
  const [scope, setScope] = useState<Scope>("mine");
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [claiming, setClaiming] = useState<number | null>(null);
  const { toast, node } = useToast();
  const { data, error, loading, reload } = useApi<Page<CaseItem>>("/cases", { scope, status: scope === "mine" ? status : "", q: query, page, page_size: 20 });
  const counts = data?.counts ?? {};

  async function claim(c: CaseItem) {
    setClaiming(c.id);
    try {
      await api(`/cases/${c.id}/claim`, { method: "POST" });
      toast(tr("Đã nhận ca {code}", { code: c.code }));
      navigate(`/doctor/cases/${c.id}`);
    } catch (e) {
      toast((e as Error).message, "error");
      reload();
    } finally {
      setClaiming(null);
    }
  }

  const statusCards = ["assigned", "analyzed", "reviewing", "finalized"];

  return (
    <main className="main">
      <PageHeader
        title={tr("Danh sách ca")}
        sub={tr("Nhận ca đang chờ, tải ảnh soi da, xác minh khái niệm và ký kết luận.")}
        actions={
          <>
            <ExportCases onError={(m) => toast(m, "error")} />
            {samples && (
              <Link to="/demo-cases" className="btn btn-secondary btn-md">
                {tr("Tạo ca mẫu Derm7pt")}
              </Link>
            )}
          </>
        }
      />
      <div className="grid-4" style={{ marginBottom: 20 }}>
        {statusCards.map((s) => (
          <button
            key={s}
            className={`stat stat-btn ${scope === "mine" && status === s ? "is-on" : ""}`}
            onClick={() => {
              setScope("mine");
              setStatus(status === s ? "" : s);
              setPage(1);
            }}
          >
            <div className="stat-label">{CASE_STATUS_VI[s]}</div>
            <div className="stat-value">{counts[s] ?? 0}</div>
          </button>
        ))}
      </div>
      <Tabs<Scope>
        value={scope}
        onChange={(s) => {
          setScope(s);
          setPage(1);
        }}
        items={[
          { value: "mine", label: tr("Ca của tôi") },
          { value: "pool", label: <>{tr("Ca chờ")} <span className="tab-count">{counts.pool ?? 0}</span></> },
        ]}
      />
      <Panel flush>
        <form
          className="toolbar"
          onSubmit={(e) => {
            e.preventDefault();
            setQuery(q);
            setPage(1);
          }}
        >
          <input className="input" placeholder={tr("Tìm mã ca hoặc tên bệnh nhân")} value={q} onChange={(e) => setQ(e.target.value)} style={{ maxWidth: 320 }} />
          {scope === "mine" && (
            <select className="select" value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }} style={{ maxWidth: 200 }}>
              <option value="">{tr("Mọi trạng thái")}</option>
              {Object.entries(CASE_STATUS_VI).map(([k, v]) => (
                <option key={k} value={k}>{v}</option>
              ))}
            </select>
          )}
          <Button type="submit" size="md">{tr("Tìm")}</Button>
        </form>
        {loading && !data ? (
          <Spinner />
        ) : error ? (
          <div style={{ padding: 16 }}><ErrorBox message={error} onRetry={reload} /></div>
        ) : !data || data.items.length === 0 ? (
          <Empty title={scope === "pool" ? tr("Không có ca nào đang chờ") : tr("Chưa có ca nào")}>
            {scope === "pool" ? tr("Ca mới của bệnh nhân sẽ hiện ở đây.") : samples ? tr("Nhận ca ở tab Ca chờ, hoặc tạo ca mẫu từ Derm7pt.") : tr("Nhận ca ở tab Ca chờ.")}
          </Empty>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Mã ca")}</th>
                  <th>{tr("Bệnh nhân")}</th>
                  <th>{scope === "pool" ? tr("Thông tin") : tr("Ngày gửi")}</th>
                  <th>{tr("Trạng thái")}</th>
                  {scope === "mine" && <th>{tr("Gợi ý GA-ECBM")}</th>}
                  {scope === "mine" && <th>{tr("Khái niệm")}</th>}
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((c) => (
                  <tr key={c.id} className={scope === "mine" ? "is-clickable" : ""} onClick={() => scope === "mine" && navigate(`/doctor/cases/${c.id}`)}>
                    <td>
                      <span className="mono">{c.code}</span> {c.is_demo && <span className="tag" title={tr("Ca mẫu từ Derm7pt validation")}>{tr("Ca mẫu")}</span>}
                    </td>
                    <td>
                      {c.patient.full_name}
                      <div className="faint small">
                        {[c.patient.age != null ? tr("{n} tuổi", { n: c.patient.age }) : null, c.patient.sex === "male" ? tr("Nam") : c.patient.sex === "female" ? tr("Nữ") : null].filter(Boolean).join(" · ")}
                      </div>
                    </td>
                    <td>
                      {scope === "pool" ? (
                        <div className="small">
                          {LOCATION_VI[c.lesion_location ?? ""] ?? "—"} · {c.duration_text || "—"}
                          <div className="faint">{c.symptoms.map((s) => SYMPTOM_VI[s]).join(", ") || tr("Không ghi triệu chứng")}</div>
                        </div>
                      ) : (
                        dateVi(c.created_at)
                      )}
                    </td>
                    <td><StatusBadge status={c.status} /></td>
                    {scope === "mine" && (
                      <td>{c.ai_suggestion ? <span><span className="mono">{c.ai_suggestion}</span> <span className="faint small">{CLASS_SHORT_VI[c.ai_suggestion]}</span></span> : <span className="faint">—</span>}</td>
                    )}
                    {scope === "mine" && <td>{c.ai_suggestion ? <ChecklistMeter verified={c.verified_count ?? 0} size="sm" /> : <span className="faint">—</span>}</td>}
                    <td className="cell-end">
                      {scope === "pool" ? (
                        <Button size="sm" variant="primary" busy={claiming === c.id} onClick={(e) => { e.stopPropagation(); claim(c); }}>
                          {tr("Nhận ca")}
                        </Button>
                      ) : c.status === "finalized" ? (
                        <Badge tone="ok">{tr("Đã ký")}</Badge>
                      ) : (
                        <Button size="sm" variant="ghost" onClick={(e) => { e.stopPropagation(); navigate(`/doctor/cases/${c.id}`); }}>
                          {tr("Mở")}
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pager page={page} pageSize={20} total={data.total} onPage={setPage} />}
      </Panel>
      {node}
    </main>
  );
}
