// S-10 Thông tin mô hình: số liệu khoá luận (Phụ lục A), checkpoint đang chạy, giới hạn (UC-15).
import type { ThesisSummary } from "../api/types";
import { DiagnosisTable, InterventionTable } from "../components/ResultTables";
import { LineChart, modelSeries } from "../components/charts";
import { SYM, withMath } from "../components/math";
import { Badge, ErrorBox, PageHeader, Panel, Spinner } from "../components/ui";
import { MODEL_COLOR } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

interface ModelsInfo extends ThesisSummary {
  checkpoints: { key: string; name: string; role: string; has_concepts: boolean; intervention: string; validation?: { accuracy: number; f1_macro: number; roc_auc: number } | null; selected_epoch?: number | null; sha256?: string | null }[];
  manifest_source?: string | null;
  device?: string | null;
  ai_ready: boolean;
  demo_mode: boolean;
}

/** Tên thiết bị của PyTorch viết lại cho dễ hiểu. */
const deviceName = (d: string | null | undefined) => (d?.startsWith("cuda") ? "GPU NVIDIA" : d === "mps" ? tr("GPU của máy Mac") : (d ?? "?").toUpperCase());

export default function ModelsPage() {
  const { data, error, loading, reload } = useApi<ModelsInfo>("/models");
  if (loading && !data) return <main className="main"><Spinner /></main>;
  if (error || !data) return <main className="main"><ErrorBox message={error ?? tr("Không tải được")} onRetry={reload} /></main>;
  const withConcepts = ["ga_ecbm", "cbm", "ecbm"];

  return (
    <main className="main">
      <PageHeader
        title={tr("Thông tin mô hình")}
        sub={tr(data.source)}
        actions={<Badge tone={data.ai_ready ? "ok" : "danger"}>{data.ai_ready ? tr("AI đang chạy trên {d}", { d: deviceName(data.device) }) : tr("AI chưa nạp")}</Badge>}
      />
      <div className="stack">
        <Panel title={tr("Chẩn đoán khi chưa sửa khái niệm")}>
          <DiagnosisTable data={data} />
        </Panel>

        <Panel title={tr("Khi sửa khái niệm về đúng")}>
          <InterventionTable data={data} />
        </Panel>

        <div className="grid-2">
          <Panel title={tr("Accuracy theo số nhóm được sửa")}>
            <LineChart
              x={data.by_k.k}
              series={withConcepts.map((m) => modelSeries(m, data.by_k.accuracy[m]))}
              yMin={0.4}
              yMax={0.85}
              yFormat={(v) => v.toFixed(2)}
              xTitle={tr("Số nhóm khái niệm được sửa (k)")}
              yTitle="Accuracy"
            />
          </Panel>
          <Panel title={tr("Tỉ lệ Đúng → Sai theo số nhóm được sửa")}>
            <LineChart
              x={data.by_k.k}
              series={withConcepts.map((m) => modelSeries(m, data.by_k.harm[m]))}
              yMin={0}
              yMax={40}
              yFormat={(v) => `${v.toFixed(0)}%`}
              xTitle={tr("Số nhóm khái niệm được sửa (k)")}
              yTitle={tr("% tổng số ca đổi từ đúng thành sai")}
            />
          </Panel>
        </div>

        <Panel title={tr("Đọc kết quả")}>
          <p className="reading">{tr(data.reading)}</p>
        </Panel>

        <Panel title={tr("Checkpoint đang chạy trên web")}>
          <p className="muted small" style={{ marginBottom: 12 }}>
            {tr("Ghi chú kèm bộ trọng số:")} <span lang="en">{data.manifest_source}</span>
          </p>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Mô hình")}</th>
                  <th>{tr("Vai trò")}</th>
                  <th>{tr("Sửa khái niệm")}</th>
                  <th className="num">Epoch</th>
                  <th className="num">Val. accuracy</th>
                  <th className="num">Val. Macro F1</th>
                  <th>SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {data.checkpoints.map((c) => (
                  <tr key={c.key}>
                    <td className="nowrap"><span className="model-dot" style={{ background: MODEL_COLOR[c.key] }} /> {c.name}</td>
                    <td className="small">{tr(c.role)}</td>
                    <td className="small">{tr(c.intervention)}</td>
                    <td className="num mono">{c.selected_epoch ?? "—"}</td>
                    <td className="num mono">{c.validation?.accuracy?.toFixed(3) ?? "—"}</td>
                    <td className="num mono">{c.validation?.f1_macro?.toFixed(3) ?? "—"}</td>
                    <td className="mono faint small" title={c.sha256 ?? ""}>{c.sha256 ? `${c.sha256.slice(0, 12)}…` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="faint small" style={{ marginTop: 8 }}>
            {tr("Số validation là của checkpoint seed 42 trên tập validation (203 ca), không phải số tập test trong bảng trên.")}
          </p>
        </Panel>

        {data.gate_w && (
          <Panel title={tr("Cổng ảnh w(k) của GA-ECBM")}>
            <div className="gate-row">
              {data.gate_w.map((w, k) => (
                <div key={k} className="gate-cell">
                  <div className="gate-bar"><span style={{ height: `${w * 100}%` }} /></div>
                  <div className="mono small">{w.toFixed(3)}</div>
                  <div className="faint small">k = {k}</div>
                </div>
              ))}
            </div>
            <p className="faint small" style={{ marginTop: 8 }}>{withMath(tr("{gate}: càng nhiều nhóm được xác minh, phần ảnh càng nhẹ."), SYM)}</p>
          </Panel>
        )}

        <Panel title={tr("Giới hạn")}>
          <ul className="bullets">
            {data.limitations.map((l) => <li key={l}>{tr(l)}</li>)}
            <li>{tr("Đây là hệ thống minh hoạ cho khoá luận, không dùng để chẩn đoán thật.")}</li>
          </ul>
        </Panel>
      </div>
    </main>
  );
}
