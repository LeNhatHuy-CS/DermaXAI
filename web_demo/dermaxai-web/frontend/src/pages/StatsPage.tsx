// S-11 Thống kê: số ca theo trạng thái, mức đồng ý của bác sĩ với khái niệm và gợi ý của GA-ECBM (UC-13).
import { useState } from "react";
import { BarList } from "../components/charts";
import { Empty, ErrorBox, PageHeader, Panel, Spinner } from "../components/ui";
import { groupName } from "../i18n/concepts";
import { CASE_STATUS_VI, CLASS_VI, pct } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

interface Overview {
  total: number;
  by_status: Record<string, number>;
  pool: number;
}
interface Agreement {
  finalized: number;
  concepts: { group: string; confirm: number; correct: number; rate: number | null }[];
  diagnosis_agree_initial: number | null;
  diagnosis_agree_after: number | null;
  avg_verified_groups: number | null;
  avg_minutes_to_sign: number | null;
  matrix_initial: Record<string, Record<string, number>>;
  matrix_after: Record<string, Record<string, number>>;
  labels: string[];
}

export default function StatsPage() {
  const { user } = useAuth();
  const [includeDemo, setIncludeDemo] = useState(true);
  const [doctorId, setDoctorId] = useState("");
  const [matrix, setMatrix] = useState<"after" | "initial">("after");
  const query = { include_demo: includeDemo, doctor_id: doctorId || undefined };
  const ov = useApi<Overview>("/stats/overview", query);
  const ag = useApi<Agreement>("/stats/agreement", query);
  const doctors = useApi<{ id: number; full_name: string }[]>(user?.role === "admin" ? "/admin/doctors" : null);

  const statuses = ["pending", "assigned", "analyzed", "reviewing", "finalized", "cancelled"];
  const a = ag.data;
  const m = a ? (matrix === "after" ? a.matrix_after : a.matrix_initial) : null;

  return (
    <main className="main">
      <PageHeader
        title={tr("Thống kê")}
        sub={user?.role === "doctor" ? tr("Số liệu các ca của bạn.") : tr("Số liệu toàn hệ thống.")}
        actions={
          <div className="row">
            {user?.role === "admin" && (
              <select className="select" value={doctorId} onChange={(e) => setDoctorId(e.target.value)}>
                <option value="">{tr("Mọi bác sĩ")}</option>
                {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.full_name}</option>)}
              </select>
            )}
            <label className="check">
              <input type="checkbox" checked={includeDemo} onChange={(e) => setIncludeDemo(e.target.checked)} /> {tr("Tính cả ca mẫu")}
            </label>
          </div>
        }
      />
      {(ov.error || ag.error) && <ErrorBox message={(ov.error || ag.error)!} onRetry={() => { ov.reload(); ag.reload(); }} />}
      {!ov.data || !a ? (
        <Spinner />
      ) : (
        <div className="stack">
          <div className="kpis">
            <Kpi label={tr("Tổng số ca")} value={String(ov.data.total)} />
            <Kpi label={tr("Đang chờ tiếp nhận")} value={String(ov.data.pool)} />
            <Kpi label={tr("Đã kết luận")} value={String(a.finalized)} />
            <Kpi label={tr("Số nhóm xác minh trung bình")} value={a.avg_verified_groups == null ? "—" : `${a.avg_verified_groups.toFixed(1)}/7`} />
            <Kpi label={tr("Thời gian nhận đến ký")} value={a.avg_minutes_to_sign == null ? "—" : fmtMinutes(a.avg_minutes_to_sign)} />
          </div>

          <Panel title={tr("Ca theo trạng thái")}>
            <div className="status-strip">
              {statuses.map((s) => {
                const n = ov.data!.by_status[s] ?? 0;
                return (
                  <div key={s} className="status-cell">
                    <span className="mono">{n}</span>
                    <span className="small muted">{CASE_STATUS_VI[s]}</span>
                    <div className="status-bar"><span style={{ width: ov.data!.total ? `${(n / ov.data!.total) * 100}%` : 0 }} /></div>
                  </div>
                );
              })}
            </div>
          </Panel>

          {a.finalized === 0 ? (
            <Panel><Empty title={tr("Chưa có ca đã ký")}>{tr("Thống kê mức đồng ý hiện sau khi có ca được ký kết luận.")}</Empty></Panel>
          ) : (
            <>
              <div className="grid-2">
                <Panel title={tr("Bác sĩ đồng ý với chẩn đoán của GA-ECBM")}>
                  <BarList
                    rows={[
                      { label: tr("So với gợi ý ban đầu"), value: a.diagnosis_agree_initial },
                      { label: tr("So với gợi ý sau khi sửa khái niệm"), value: a.diagnosis_agree_after },
                    ]}
                  />
                  <p className="faint small" style={{ marginTop: 12 }}>{tr("Tính trên")} {a.finalized} {tr("ca đã ký. Đây là mức trùng khớp, không phải độ chính xác.")}</p>
                </Panel>
                <Panel title={tr("Tỉ lệ xác nhận đúng trạng thái AI đoán, theo nhóm")}>
                  <BarList
                    rows={a.concepts.map((c) => ({ label: groupName(c.group), value: c.rate, note: tr("{a} xác nhận · {b} sửa", { a: c.confirm, b: c.correct }) }))}
                  />
                </Panel>
              </div>

              <Panel
                title={tr("Gợi ý của GA-ECBM so với kết luận của bác sĩ")}
                actions={
                  <select className="select select-sm" value={matrix} onChange={(e) => setMatrix(e.target.value as "after" | "initial")}>
                    <option value="after">{tr("Gợi ý lúc ký")}</option>
                    <option value="initial">{tr("Gợi ý ban đầu")}</option>
                  </select>
                }
              >
                <div className="table-wrap">
                  <table className="table matrix">
                    <thead>
                      <tr>
                        <th>{tr("GA-ECBM \\ Bác sĩ")}</th>
                        {a.labels.map((l) => <th key={l} className="num">{l === "OTHER" ? tr("Khác") : l}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {Object.keys(m!).map((row) => (
                        <tr key={row}>
                          <th title={CLASS_VI[row]}>{row}</th>
                          {a.labels.map((col) => {
                            const n = m![row][col];
                            return <td key={col} className={`num mono ${n ? (row === col ? "cell-same" : "cell-diff") : "faint"}`}>{n}</td>;
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="faint small" style={{ marginTop: 8 }}>
                  {tr("Đường chéo: bác sĩ kết luận giống gợi ý. Tỉ lệ khớp: {pct}.", { pct: pct(matrix === "after" ? a.diagnosis_agree_after : a.diagnosis_agree_initial) })}
                </p>
              </Panel>
            </>
          )}
        </div>
      )}
    </main>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="kpi">
      <div className="kpi-value mono">{value}</div>
      <div className="kpi-label">{label}</div>
    </div>
  );
}

function fmtMinutes(m: number) {
  if (m < 60) return tr("{n} phút", { n: Math.round(m) });
  if (m < 60 * 24) return tr("{n} giờ", { n: (m / 60).toFixed(1) });
  return tr("{n} ngày", { n: (m / 60 / 24).toFixed(1) });
}
