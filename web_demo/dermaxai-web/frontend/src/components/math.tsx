import { createElement, Fragment, type ReactNode } from "react";
import { t as tr } from "../lib/i18n";
// Công thức toán viết bằng MathML: trình duyệt tự vẽ nên không cần thư viện, màu theo nền sáng/tối,
// trình đọc màn hình đọc được. Ký hiệu theo bài báo GA-ECBM (năng lượng cộng, cổng w(k), hậu nghiệm).

const mi = (v: string) => `<mi>${v}</mi>`;
const mo = (v: string, attrs = "") => `<mo ${attrs}>${v}</mo>`;
const row = (...x: string[]) => `<mrow>${x.join("")}</mrow>`;
const sub = (a: string, b: string) => `<msub>${a}${b}</msub>`;
const thin = '<mspace width="0.17em"></mspace>';
const call = (f: string, ...args: string[]) => f + mo("(", 'stretchy="false"') + args.join(mo(",", 'separator="true"')) + mo(")", 'stretchy="false"');
const sum = (under: string, over = "") => (over ? `<munderover>${mo("∑")}${under}${over}</munderover>` : `<munder>${mo("∑")}${under}</munder>`) + thin;
const box = (...x: string[]) => row(mo("[", 'stretchy="false"'), row(...x), mo("]", 'stretchy="false"'));

const [b, c, j, k, p, s, w, x, y, S, E, theta] = ["b", "c", "j", "k", "p", "s", "w", "x", "y", "S", "E", "θ"].map(mi);
const tight = (v: string) => mo(v, 'lspace="0em" rspace="0em"'); // toán tử trong chỉ số: không chừa khoảng trống
const chosen = (group: string) => `<msubsup>${c}${group}${tight("*")}</msubsup>`; // trạng thái bác sĩ chọn
const minus = mo("−", 'form="infix"');
const plus = mo("+", 'form="infix"');
const nextTerm = mo("+", 'lspace="0em" rspace="0.3em"'); // dấu + mở đầu một dòng, thẳng lề với dòng trên
const equals = mo("=", 'form="infix"');
const softplus = call(mi("softplus"), sub(mi("a"), mi("i")));

export const SYM = {
  imageLabel: call(sub(E, mi("class")), x, y),
  imageConcept: call(sub(E, j), x, s),
  table: call(sub(theta, j), y, s),
  bias: sub(b, y),
  gate: call(w, k) + equals + mi("exp") + row(mo("("), mo("−", 'form="prefix"'), sum(row(mi("i"), tight("="), "<mn>1</mn>"), k), softplus, mo(")")),
  logSumExp: mi("log") + thin + sum(s) + mi("exp"),
  x,
  y,
  j,
  k,
  s,
  S,
  chosen: chosen(j),
  constant: mi("const"),
};

export const gateAt = (n: number, value: number) => `${call(w, `<mn>${n}</mn>`)}${equals}<mn>${value.toFixed(3)}</mn>`;

/** ln(p_MEL / p_NEV): tổng của các phần trong biểu đồ "Vì sao". */
export const logRatio = (a: string, b: string) => call(mi("ln"), sub(p, `<mtext>${a}</mtext>`) + mo("/", 'lspace="0.1em" rspace="0.1em"') + sub(p, `<mtext>${b}</mtext>`));

/** Một công thức. big: cỡ trình bày riêng dòng, giới hạn của ∑ nằm dưới dấu tổng. */
export function Formula({ of, big = false }: { of: string; big?: boolean }) {
  return createElement("math", { displaystyle: big ? "true" : undefined, dangerouslySetInnerHTML: { __html: of } });
}

/** Chèn ký hiệu toán vào câu chữ: "{x} là ảnh" với parts = { x: SYM.x }. Dấu câu sát ký hiệu luôn ở cùng dòng với nó. */
export function withMath(text: string, parts: Record<string, string>): ReactNode[] {
  return text.split(/(\(?\{\w+\}[.,;:)]*)/).map((piece, i) => {
    const [, open, name, close] = /^(\(?)\{(\w+)\}(.*)$/.exec(piece) ?? [];
    if (!name || !parts[name]) return piece;
    return (
      <span key={i} className="math-keep">
        {open}
        <Formula of={parts[name]} />
        {close}
      </span>
    );
  });
}

/** Hậu nghiệm của chẩn đoán khi đã xác minh k nhóm, mỗi số hạng một dòng kèm ý nghĩa. */
export function PosteriorFormula() {
  const left = mi("log") + thin + call(sub(p, k), y + mo("∣") + x, chosen(S)) + equals;
  const terms = [
    { math: mi("const") + minus + call(w, k) + thin + SYM.imageLabel + plus + SYM.bias, note: tr("phần ảnh, nhẹ dần khi {k} tăng, và độ lệch nhãn") },
    { math: nextTerm + sum(row(j, tight("∈"), S)) + box(mo("−", 'form="prefix"'), call(sub(E, j), x, chosen(j)), plus, call(sub(theta, j), y, chosen(j))), note: tr("nhóm bác sĩ đã xác minh") },
    { math: nextTerm + sum(row(j, tight("∉"), S)) + SYM.logSumExp + box(mo("−", 'form="prefix"'), SYM.imageConcept, plus, SYM.table), note: tr("nhóm chưa xác minh, cộng trên mọi trạng thái") },
  ];
  return (
    <figure className="lp-formula">
      <div className="lp-formula-left">
        <Formula of={left} big />
      </div>
      {terms.map((t) => (
        <Fragment key={t.note}>
          <Formula of={t.math} big />
          <span className="lp-formula-note">{withMath(t.note, SYM)}</span>
        </Fragment>
      ))}
      <figcaption>
        {withMath(
          tr("{x} là ảnh, {y} là lớp chẩn đoán, {S} là tập {k} nhóm đã xác minh, {chosen} là trạng thái bác sĩ chọn cho nhóm {j}, {s} là một trạng thái của nhóm, {constant} là phần giống nhau ở mọi lớp."),
          SYM,
        )}
      </figcaption>
    </figure>
  );
}
