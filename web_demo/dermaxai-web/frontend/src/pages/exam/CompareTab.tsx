// S-08: so sánh 4 mô hình trên cùng ảnh và cùng bảng khái niệm thử nghiệm (không lưu vào ca); thử sửa lần lượt (UC-10).
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import type { AIState, Results, SweepResult } from "../../api/types";
import { StateName } from "../../components/ConceptGuide";
import { LineChart, modelSeries } from "../../components/charts";
import { gateAt, withMath } from "../../components/math";
import { Button, ErrorBox, Icon, Panel, ProbBars, Spinner } from "../../components/ui";
import { groupName, groupOriginal, stateLabel, stateName } from "../../i18n/concepts";
import { CLASS_VI, CONCEPT_ORDER, CONCEPT_STATES, MODEL_COLOR, MODEL_KEYS, MODEL_NAME, pct } from "../../i18n/vi";
import { orderedVerified, type Verified } from "./common";
import { t as tr } from "../../lib/i18n";

/** Ba nhóm của nút "Thử nhanh": sửa đúng ba nhóm này là đủ thấy ECBM và GA-ECBM phản ứng khác nhau (B.4). */
const QUICK_GROUPS = ["pigment_network", "streaks", "blue_whitish_veil"];

export default function CompareTab({ caseId, ai }: { caseId: number; ai: AIState }) {
  const [trial, setTrial] = useState<Verified>(ai.current_verified);
  const [results, setResults] = useState<Results>(ai.results);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const truth = ai.ground_truth;
  const seq = useRef(0);

  useEffect(() => {
    const mine = ++seq.current;
    setBusy(true);
    setError(null);
    api<{ results: Results }>(`/cases/${caseId}/ai/preview`, { body: { verified: orderedVerified(trial) } })
      .then((out) => mine === seq.current && setResults(out.results))
      .catch((e) => mine === seq.current && setError((e as Error).message))
      .finally(() => mine === seq.current && setBusy(false));
  }, [caseId, trial]);

  const k = Object.keys(trial).length;
  const initial = ai.initial_results;

  return (
    <div className="stack">
      <div className="notice notice-info">
        <Icon name="flask" />
        <span>{tr("Chế độ nghiên cứu: so sánh 4 mô hình trên cùng ảnh và cùng bảng khái niệm. Thử ở đây không lưu vào ca.")}</span>
      </div>

      <Panel
        title={tr("Bảng khái niệm thử nghiệm · {k}/7 nhóm", { k })}
        actions={
          <>
            {busy && <span className="spinner" aria-label={tr("Đang tính")} />}
            {truth && (
              <Button size="sm" onClick={() => setTrial({ ...truth.concepts })} title={tr("Xác minh cả 7 nhóm theo đáp án của ca mẫu")}>
                {tr("Dùng đáp án")}
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={() => setTrial(ai.current_verified)}>
              {tr("Về bảng của ca")}
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setTrial({})}>
              {tr("Bỏ hết")}
            </Button>
          </>
        }
      >
        <div className="trial-grid">
          {CONCEPT_ORDER.map((g) => (
            <label key={g} className={`trial ${trial[g] !== undefined ? "is-on" : ""}`}>
              <span className="trial-name">
                {groupName(g)} {groupOriginal(g) && <em className="faint">{groupOriginal(g)}</em>}
              </span>
              <select
                className="select select-sm"
                value={trial[g] ?? ""}
                onChange={(e) => {
                  const next = { ...trial };
                  if (e.target.value) next[g] = e.target.value;
                  else delete next[g];
                  setTrial(next);
                }}
              >
                <option value="">{tr("Chưa xác minh")}</option>
                {CONCEPT_STATES[g].map((s) => (
                  <option key={s} value={s}>
                    {truth?.concepts[g] === s ? "✓ " : ""}
                    {stateLabel(g, s)}
                  </option>
                ))}
              </select>
              {truth && (
                <span className="small muted">
                  {tr("Đáp án:")} {stateName(g, truth.concepts[g])}
                </span>
              )}
            </label>
          ))}
        </div>
        {truth && (
          <div className="row small" style={{ marginTop: 12 }}>
            <span className="muted">{tr("Thử nhanh:")}</span>
            <Button size="sm" className="btn-wrap" onClick={() => setTrial(Object.fromEntries(QUICK_GROUPS.map((g) => [g, truth.concepts[g]])))}>
              {tr("Sửa đúng 3 nhóm: {list}", { list: QUICK_GROUPS.map((g) => groupName(g).toLowerCase()).join(", ") })}
            </Button>
          </div>
        )}
      </Panel>

      {error && <ErrorBox message={error} />}

      <div className="model-cols">
        {MODEL_KEYS.map((m) => {
          const r = results[m];
          const r0 = initial[m];
          if (!r || !r0) return null;
          const changed = r.prediction !== r0.prediction;
          const right0 = truth ? r0.prediction === truth.label : null;
          const right = truth ? r.prediction === truth.label : null;
          const harm = right0 === true && right === false;
          return (
            <section key={m} className={`model-col ${changed ? "is-changed" : ""} ${harm ? "is-harm" : ""}`} style={{ ["--model" as string]: MODEL_COLOR[m] }}>
              <header>
                <span className="model-dot" />
                <strong>{MODEL_NAME[m]}</strong>
                {m === "ga_ecbm" && <span className="tag">{tr("mô hình chính")}</span>}
              </header>
              <div className="model-dx">
                <span className="mono">{r.prediction}</span>
                <span>{CLASS_VI[r.prediction]}</span>
                {right !== null && <span className={`verdict ${right ? "ok" : "bad"}`}>{right ? tr("✓ đúng") : tr("✗ sai")}</span>}
              </div>
              {changed ? (
                <div className={`change ${harm ? "bad" : ""}`}>
                  {tr("Đổi: {r0_prediction} → {r_prediction}", { r0_prediction: r0.prediction, r_prediction: r.prediction })}
                  {harm && <strong> {tr("· Đúng → Sai")}</strong>}
                  {right0 === false && right === true && <strong> {tr("· Sai → Đúng")}</strong>}
                </div>
              ) : (
                <div className="change same">{k ? tr("Không đổi so với lúc chưa sửa") : tr("Chưa sửa khái niệm")}</div>
              )}
              <ProbBars probabilities={r.probabilities} color={MODEL_COLOR[m]} compact highlight={truth?.label} />
              <div className="model-concepts">
                {r.concepts ? (
                  CONCEPT_ORDER.map((g) => {
                    const c = r.concepts![g];
                    const score = c.scores[c.prediction];
                    return (
                      <div key={g} className={`mc ${c.verified ? "is-verified" : ""}`}>
                        <span title={groupOriginal(g)}>{groupName(g)}</span>
                        <span title={c.prediction}>
                          {stateName(g, c.prediction)}
                          {!c.verified && <em className="faint mono"> {m === "cbm" ? score.toFixed(2) : pct(score, 0)}</em>}
                          {truth && <i className={truth.concepts[g] === c.prediction ? "ok" : "bad"} />}
                        </span>
                      </div>
                    );
                  })
                ) : (
                  <div className="faint small" style={{ padding: "8px 0" }}>{tr("Không có khái niệm. Sửa khái niệm không ảnh hưởng mô hình này.")}</div>
                )}
              </div>
              <footer className="faint small">
                {r0.analyze_ms != null && <div>{tr("Phân tích ảnh: {ms} ms", { ms: r0.analyze_ms })}</div>}
                <div>
                  {tr("Tính lại khi sửa: {ms} ms", { ms: r.elapsed_ms ?? "?" })}
                  {r.optimizer_steps != null && <> ({r.optimizer_steps} {tr("bước tối ưu")})</>}
                </div>
                {r.image_weight_w_k != null && <div>{withMath(tr("Trọng số ảnh: {w}"), { w: gateAt(k, r.image_weight_w_k) })}</div>}
                {m === "cbm" && <div>{tr("CBM chấm riêng từng trạng thái (0 đến 1), các điểm không cộng thành 100%.")}</div>}
              </footer>
            </section>
          );
        })}
      </div>

      <SweepBlock caseId={caseId} ai={ai} />

      <p className="faint small">
        {tr("ECBM của mã gốc tối ưu theo trung bình cả batch 64 ảnh; khi chạy một ảnh lẻ trên web, kết quả có thể hơi khác số liệu trong khoá luận.")}
        {" "}
        {tr("Khi sửa khái niệm, vòng hai của ECBM chỉ dùng năng lượng khái niệm–nhãn (bỏ ảnh). Joint CBM thay logit nhóm đã xác minh bằng phân vị 95 / 5.")}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------------- thử sửa lần lượt
function SweepBlock({ caseId, ai }: { caseId: number; ai: AIState }) {
  const truth = ai.ground_truth;
  const source: Verified = truth ? truth.concepts : ai.current_verified;
  const groups = CONCEPT_ORDER.filter((g) => source[g] !== undefined);
  const [order, setOrder] = useState<string[]>(groups);
  const [data, setData] = useState<SweepResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(o = order) {
    setBusy(true);
    setError(null);
    try {
      setData(await api<SweepResult>(`/cases/${caseId}/ai/sweep`, { body: { states: Object.fromEntries(o.map((g) => [g, source[g]])), order: o, target: truth?.label } }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const move = (i: number, d: number) => {
    const next = [...order];
    const j = i + d;
    if (j < 0 || j >= next.length) return;
    [next[i], next[j]] = [next[j], next[i]];
    setOrder(next);
  };

  const chart = useMemo(() => {
    if (!data) return null;
    return MODEL_KEYS.map((m) => modelSeries(m, data.steps.map((s) => s.models[m]?.p_target ?? null)));
  }, [data]);

  if (groups.length === 0)
    return (
      <Panel title={tr("Thử sửa lần lượt")}>
        <p className="muted">{tr("Ca thật: xác minh ít nhất một nhóm ở tab Khám để thử sửa lần lượt theo các nhóm đã chốt.")}</p>
      </Panel>
    );

  return (
    <Panel
      title={tr("Thử sửa lần lượt")}
      actions={
        <>
          <Button size="sm" variant="ghost" onClick={() => setOrder(groups)}>{tr("Thứ tự mặc định")}</Button>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              const next = [...groups].sort(() => Math.random() - 0.5);
              setOrder(next);
              run(next);
            }}
          >
            <Icon name="shuffle" size={14} /> {tr("Ngẫu nhiên")}
          </Button>
          <Button size="sm" variant="primary" busy={busy} onClick={() => run()}>
            <Icon name="play" size={12} /> {tr("Chạy")}
          </Button>
        </>
      }
    >
      <p className="muted small" style={{ marginBottom: 12 }}>
        {truth
          ? tr("Ca mẫu: xác minh lần lượt theo đáp án, theo dõi xác suất lớp đúng {c} ({name}).", { c: truth.label, name: CLASS_VI[truth.label] })
          : tr("Ca thật: xác minh lần lượt các nhóm bác sĩ đã chốt, theo dõi lớp GA-ECBM gợi ý ban đầu (hoặc lớp bác sĩ đã chọn).")}{" "}
        {tr("Dùng mũi tên để đổi thứ tự. Không lưu vào ca.")}
      </p>
      <ol className="order-list">
        {order.map((g, i) => (
          <li key={g}>
            <span className="mono faint">{i + 1}</span>
            <span>{groupName(g)}</span>
            <span className="small"><StateName group={g} state={source[g]} /></span>
            <span className="order-btns">
              <button className="icon-btn" aria-label={tr("Lên")} disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
              <button className="icon-btn" aria-label={tr("Xuống")} disabled={i === order.length - 1} onClick={() => move(i, 1)}>↓</button>
            </span>
          </li>
        ))}
      </ol>
      {error && <ErrorBox message={error} />}
      {busy && !data && <Spinner label={tr("Đang chạy")} />}
      {data && chart && (
        <>
          <LineChart
            x={data.steps.map((s) => s.k)}
            series={chart}
            yMin={0}
            yMax={1}
            yFormat={(v) => `${(v * 100).toFixed(0)}%`}
            xTitle={tr("Số nhóm đã xác minh")}
            yTitle={tr("Xác suất lớp {c}", { c: data.target })}
          />
          <p className="muted small" style={{ marginTop: 16 }}>
            {tr("Mỗi ô ghi lớp mà mô hình chọn, bên dưới là xác suất mô hình dành cho {c}.", { c: `${CLASS_VI[data.target]} (${data.target})` })}
          </p>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Số nhóm")}</th>
                  <th>{tr("Nhóm vừa thêm")}</th>
                  {MODEL_KEYS.map((m) => (
                    <th key={m}>{MODEL_NAME[m]}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.steps.map((s) => (
                  <tr key={s.k}>
                    <td className="mono">{s.k}</td>
                    <td className="small">{s.k === 0 ? tr("Chưa sửa") : groupName(data.order[s.k - 1])}</td>
                    {MODEL_KEYS.map((m) => {
                      const r = s.models[m];
                      return (
                        <td key={m} className="mono small">
                          <strong className={truth ? (r.prediction === truth.label ? "ok-text" : "bad-text") : ""}>{r.prediction}</strong>
                          <div className="faint">{data.target} {pct(r.p_target)}</div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Panel>
  );
}
