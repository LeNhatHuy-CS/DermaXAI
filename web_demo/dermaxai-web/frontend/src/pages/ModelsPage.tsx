// S-10 Thông tin mô hình: số liệu khoá luận (Phụ lục A), checkpoint đang chạy, giới hạn (UC-15).
import type { Pair, ThesisSummary } from "../api/types";
import { LineChart } from "../components/charts";
import { Badge, ErrorBox, PageHeader, Panel, Spinner } from "../components/ui";
import { MODEL_COLOR, MODEL_NAME } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

interface ModelsInfo extends ThesisSummary {
  checkpoints: { key: string; name: string; role: string; has_concepts: boolean; intervention: string; validation?: { accuracy: number; f1_macro: number; roc_auc: number } | null; selected_epoch?: number | null; sha256?: string | null }[];
  manifest_source?: string | null;
  device?: string | null;
  ai_ready: boolean;
  demo_mode: boolean;
}

const pm = (p: Pair | null, digits = 3) => (p ? `${p[0].toFixed(digits)} ± ${p[1].toFixed(digits)}` : "—");
const pp = (p: Pair) => `${p[0].toFixed(1)} ± ${p[1].toFixed(1)}`;

export default function ModelsPage() {
  const { data, error, loading, reload } = useApi<ModelsInfo>("/models");
  if (loading && !data) return <main className="main"><Spinner /></main>;
  if (error || !data) return <main className="main"><ErrorBox message={error ?? tr("Không tải được")} onRetry={reload} /></main>;
  const best = (key: "accuracy" | "f1_macro" | "roc_auc") => Math.max(...data.main.map((r) => r[key][0]));
  const harmKeys = ["ga_ecbm", "cbm", "ecbm"];

  return (
    <main className="main">
      <PageHeader
        title={tr("Thông tin mô hình")}
        sub={data.source}
        actions={<Badge tone={data.ai_ready ? "ok" : "danger"}>{data.ai_ready ? tr("AI đang chạy trên {d}", { d: data.device }) : tr("AI chưa nạp")}</Badge>}
      />
      <div className="stack">
        <Panel title={tr("Chẩn đoán khi chưa sửa khái niệm (A.1)")}>
          <div className="table-wrap">
            <table className="table num-table">
              <thead>
                <tr>
                  <th>{tr("Mô hình")}</th>
                  <th>Accuracy</th>
                  <th>Macro F1</th>
                  <th>ROC-AUC</th>
                  <th>Concept accuracy</th>
                  <th>Concept F1</th>
                </tr>
              </thead>
              <tbody>
                {data.main.map((r) => (
                  <tr key={r.model} className={r.model === "ga_ecbm" ? "row-main" : ""}>
                    <td><span className="model-dot" style={{ background: MODEL_COLOR[r.model] }} /> {MODEL_NAME[r.model]}</td>
                    <td className={r.accuracy[0] === best("accuracy") ? "best" : ""}>{pm(r.accuracy)}</td>
                    <td className={r.f1_macro[0] === best("f1_macro") ? "best" : ""}>{pm(r.f1_macro)}</td>
                    <td className={r.roc_auc[0] === best("roc_auc") ? "best" : ""}>{pm(r.roc_auc)}</td>
                    <td>{pm(r.concept_accuracy)}</td>
                    <td>{pm(r.concept_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="faint small" style={{ marginTop: 8 }}>{tr("Đậm: giá trị cao nhất mỗi cột. Black-box không có khái niệm.")}</p>
        </Panel>

        <Panel title={tr("Sửa khái niệm về đúng, trung bình k = 1–3 (A.2)")}>
          <div className="table-wrap">
            <table className="table num-table">
              <thead>
                <tr>
                  <th>{tr("Mô hình")}</th>
                  <th>Accuracy k = 1–3</th>
                  <th>Sai → Đúng (%)</th>
                  <th>Đúng → Sai (%)</th>
                  <th>Thay đổi accuracy (điểm %)</th>
                  <th>Accuracy k = 7</th>
                </tr>
              </thead>
              <tbody>
                {data.intervention.map((r) => (
                  <tr key={r.model} className={r.model === "ga_ecbm" ? "row-main" : ""}>
                    <td><span className="model-dot" style={{ background: MODEL_COLOR[r.model] }} /> {MODEL_NAME[r.model]}</td>
                    <td>{pm(r.accuracy_1_3)}</td>
                    <td>{pp(r.help)}</td>
                    <td className={r.model === "ga_ecbm" ? "best" : ""}>{pp(r.harm)}</td>
                    <td>{r.delta[0] > 0 ? "+" : ""}{pp(r.delta)}</td>
                    <td>{pm(r.accuracy_7)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <div className="grid-2">
          <Panel title={tr("Accuracy theo số nhóm được sửa")}>
            <LineChart
              x={data.by_k.k}
              series={harmKeys.map((m) => ({ key: m, name: MODEL_NAME[m], color: MODEL_COLOR[m], values: data.by_k.accuracy[m] }))}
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
              series={harmKeys.map((m) => ({ key: m, name: MODEL_NAME[m], color: MODEL_COLOR[m], values: data.by_k.harm[m] }))}
              yMin={0}
              yMax={40}
              yFormat={(v) => `${v.toFixed(0)}%`}
              xTitle={tr("Số nhóm khái niệm được sửa (k)")}
              yTitle={tr("% ca đang đúng bị đổi thành sai")}
            />
          </Panel>
        </div>

        <Panel title={tr("Đọc kết quả")}>
          <p className="reading">{data.reading}</p>
        </Panel>

        <Panel title={tr("Checkpoint đang chạy trên web")}>
          <p className="muted small" style={{ marginBottom: 12 }}>{data.manifest_source}</p>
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
                    <td><span className="model-dot" style={{ background: MODEL_COLOR[c.key] }} /> {c.name}</td>
                    <td className="small">{c.role}</td>
                    <td className="small">{c.intervention}</td>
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
            <p className="faint small" style={{ marginTop: 8 }}>w(k) = exp(−Σ softplus(aᵢ)): càng nhiều nhóm được xác minh, phần ảnh càng nhẹ.</p>
          </Panel>
        )}

        <Panel title={tr("Giới hạn")}>
          <ul className="bullets">
            {data.limitations.map((l) => <li key={l}>{l}</li>)}
            <li>{tr("Đây là hệ thống minh hoạ cho khoá luận, không dùng để chẩn đoán thật.")}</li>
          </ul>
        </Panel>
      </div>
    </main>
  );
}
