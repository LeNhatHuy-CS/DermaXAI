import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { CaseItem, Page } from "../api/types";
import { Badge, Button, Empty, ErrorBox, PageHeader, Pager, Panel, Spinner, StatusBadge } from "../components/ui";
import { LOCATION_VI, dateVi } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

export default function PatientHome() {
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const { data, error, loading, reload } = useApi<Page<CaseItem>>("/cases", { page, page_size: 20 });

  return (
    <main className="main">
      <PageHeader
        title={tr("Ca khám của tôi")}
        sub={tr("Theo dõi trạng thái các yêu cầu khám và xem kết luận do bác sĩ đã ký.")}
        actions={
          <Link to="/patient/cases/new" className="btn btn-primary btn-md">
            {tr("Gửi yêu cầu khám mới")}
          </Link>
        }
      />

      <Panel flush>
        {loading && !data ? (
          <Spinner />
        ) : error ? (
          <div style={{ padding: 16 }}>
            <ErrorBox message={error} onRetry={reload} />
          </div>
        ) : !data || data.items.length === 0 ? (
          <div style={{ padding: "24px 16px" }}>
            <Empty title={tr("Bạn chưa gửi yêu cầu khám nào")}>
              <div className="stack-sm" style={{ alignItems: "center", marginTop: 6 }}>
                <span>{tr("Hãy gửi thông tin tổn thương da để bác sĩ tiếp nhận và xem xét.")}</span>
                <Link to="/patient/cases/new" className="btn btn-primary btn-sm" style={{ marginTop: 8 }}>
                  {tr("Gửi yêu cầu khám mới")}
                </Link>
              </div>
            </Empty>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Mã ca")}</th>
                  <th>{tr("Ngày gửi")}</th>
                  <th>{tr("Vị trí")}</th>
                  <th>{tr("Trạng thái")}</th>
                  <th>{tr("Bác sĩ phụ trách")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.id} className="is-clickable" onClick={() => navigate(`/patient/cases/${item.id}`)}>
                    <td className="mono">{item.code}</td>
                    <td>{dateVi(item.created_at)}</td>
                    <td>{LOCATION_VI[item.lesion_location ?? ""] ?? "—"}</td>
                    <td>
                      <div className="row" style={{ gap: 6 }}>
                        <StatusBadge status={item.status} />
                        {item.status === "finalized" && <Badge tone="ok">{tr("Đã có kết luận")}</Badge>}
                      </div>
                    </td>
                    <td>{item.doctor ? item.doctor.full_name : <span className="faint">{tr("Chưa phân công")}</span>}</td>
                    <td style={{ textAlign: "right" }}>
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={(e) => {
                          e.stopPropagation();
                          navigate(`/patient/cases/${item.id}`);
                        }}
                      >
                        Xem
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pager page={page} pageSize={20} total={data.total} onPage={setPage} />}
      </Panel>
    </main>
  );
}
