// Hai bảng kết quả của khoá luận: dùng chung cho trang giới thiệu và trang Thông tin mô hình.
import type { Pair, ThesisSummary } from "../api/types";
import { MODEL_COLOR, MODEL_NAME } from "../i18n/vi";
import { t as tr } from "../lib/i18n";

const show = (p: Pair | null, digits: number, plus = false) => (p ? `${plus && p[0] > 0 ? "+" : ""}${p[0].toFixed(digits).replace("-", "−")} ± ${p[1].toFixed(digits)}` : "—");

interface Column<Row> {
  title: string;
  value: (r: Row) => Pair | null;
  digits: number;
  plus?: boolean;
  /** cột mà số nhỏ hơn mới là tốt hơn */
  low?: boolean;
}

function Table<Row extends { model: string }>({ rows, columns }: { rows: Row[]; columns: Column<Row>[] }) {
  const best = columns.map((c) => {
    const all = rows.map((r) => c.value(r)?.[0]).filter((v): v is number => v !== undefined);
    return c.low ? Math.min(...all) : Math.max(...all);
  });
  return (
    <div className="table-wrap">
      <table className="table num-table">
        <thead>
          <tr>
            <th>{tr("Mô hình")}</th>
            {columns.map((c) => (
              <th key={c.title}>{c.title}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.model} className={r.model === "ga_ecbm" ? "row-main" : ""}>
              <td className="nowrap">
                <span className="model-dot" style={{ background: MODEL_COLOR[r.model] }} /> {MODEL_NAME[r.model] ?? r.model}
              </td>
              {columns.map((c, i) => {
                const pair = c.value(r);
                return (
                  <td key={c.title} className={pair?.[0] === best[i] ? "best" : ""}>
                    {show(pair, c.digits, c.plus)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Chẩn đoán khi chưa sửa khái niệm, kèm giải nghĩa từng chỉ số. */
export function DiagnosisTable({ data }: { data: ThesisSummary }) {
  const notes: [string, string][] = [
    ["Accuracy", tr("tỉ lệ ca chẩn đoán đúng.")],
    ["Macro F1", tr("với mỗi lớp, F1 gộp tỉ lệ báo đúng và tỉ lệ tìm được ca của lớp đó; lấy trung bình 5 lớp nên lớp ít ca cũng được tính ngang lớp nhiều ca.")],
    ["ROC-AUC", tr("khả năng xếp ca của một lớp lên trên ca của các lớp khác, tính cho từng lớp rồi lấy trung bình; 0.5 là đoán bừa, 1 là hoàn hảo.")],
    ["Concept accuracy", tr("tỉ lệ đoán đúng trạng thái, trung bình của 7 nhóm khái niệm.")],
    ["Concept F1", tr("như Macro F1 nhưng tính trên các trạng thái của từng nhóm khái niệm, rồi lấy trung bình 7 nhóm.")],
  ];
  return (
    <>
      <Table
        rows={data.main}
        columns={[
          { title: "Accuracy", value: (r) => r.accuracy, digits: 3 },
          { title: "Macro F1", value: (r) => r.f1_macro, digits: 3 },
          { title: "ROC-AUC", value: (r) => r.roc_auc, digits: 3 },
          { title: "Concept accuracy", value: (r) => r.concept_accuracy, digits: 3 },
          { title: "Concept F1", value: (r) => r.concept_f1, digits: 3 },
        ]}
      />
      <div className="table-notes">
        <p>{tr("Trung bình ± độ lệch chuẩn của 5 lần train. In đậm: giá trị tốt nhất mỗi cột. Black-box không có khái niệm.")}</p>
        <dl>
          {notes.map(([name, meaning]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{meaning}</dd>
            </div>
          ))}
        </dl>
      </div>
    </>
  );
}

/** Khi sửa khái niệm về đúng: bao nhiêu ca được cứu, bao nhiêu ca bị hỏng. */
export function InterventionTable({ data }: { data: ThesisSummary }) {
  return (
    <>
      <Table
        rows={data.intervention}
        columns={[
          { title: tr("Sai → đúng (%)"), value: (r) => r.help, digits: 1 },
          { title: tr("Đúng → sai (%)"), value: (r) => r.harm, digits: 1, low: true },
          { title: tr("Thay đổi accuracy (điểm %)"), value: (r) => r.delta, digits: 1, plus: true },
          { title: tr("Accuracy khi sửa 1–3 nhóm"), value: (r) => r.accuracy_1_3, digits: 3 },
          { title: tr("Accuracy khi sửa cả 7 nhóm"), value: (r) => r.accuracy_7, digits: 3 },
        ]}
      />
      <div className="table-notes">
        <p>{tr("Ba cột đầu là trung bình khi sửa 1, 2 và 3 nhóm, tính trên toàn bộ ca test. Đúng → sai: ca đang đoán đúng bị đổi thành sai sau khi sửa khái niệm về đúng, nên càng thấp càng tốt.")}</p>
      </div>
    </>
  );
}
