import { useRef, useState } from "react";
import * as L from "lucide-react";
import { Link } from "react-router-dom";
import type { ThesisSummary } from "../api/types";
import { ConceptMeaning, pointsNote } from "../components/ConceptGuide";
import { Brand } from "../components/Layout";
import { DiagnosisTable, InterventionTable } from "../components/ResultTables";
import { LineChart, modelSeries } from "../components/charts";
import { PosteriorFormula, SYM, gateAt, withMath } from "../components/math";
import { ChecklistMeter, ErrorBox, HeroArcs, PrefToggles, ProbBars, Spinner } from "../components/ui";
import { CONCEPT_INFO, groupName, groupOriginal, stateName } from "../i18n/concepts";
import { CLASSES, CONCEPT_EN, CONCEPT_ORDER, CONCEPT_STATES, CONCEPT_VI, DISCLAIMER } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

const HERO_PROBS: Record<string, number> = {
  MEL: 0.869,
  NEV: 0.11,
  BCC: 0.009,
  MISC: 0.006,
  SK: 0.006,
};

const HERO_CONCEPTS: { group: string; state: string; verified: boolean }[] = [
  { group: "pigment_network", state: "atypical", verified: true },
  { group: "streaks", state: "irregular", verified: true },
  { group: "pigmentation", state: "localized irregular", verified: false },
  { group: "regression_structures", state: "absent", verified: false },
  { group: "dots_and_globules", state: "irregular", verified: false },
  { group: "blue_whitish_veil", state: "present", verified: true },
  { group: "vascular_structures", state: "absent", verified: false },
];

const INTERVENTION_STEPS = [
  {
    step: "1",
    title: tr("Tải ảnh soi da"),
    desc: tr("Bác sĩ tải ảnh chụp qua máy soi da; ảnh chụp điện thoại chỉ để tham khảo và không đưa vào mô hình."),
  },
  {
    step: "2",
    title: tr("Xem 5 lớp và 7 khái niệm"),
    desc: tr("GA-ECBM trả xác suất cho BCC, NEV, MEL, MISC, SK cùng dự đoán ban đầu của 7 tiêu chí thang 7 điểm."),
  },
  {
    step: "3",
    title: tr("Xác nhận hoặc sửa khái niệm"),
    desc: tr("Khi bác sĩ chốt một tiêu chí, chẩn đoán, trọng số ảnh w(k) và các nhóm chưa xem được cập nhật ngay."),
  },
  {
    step: "4",
    title: tr("Xem phân rã rồi tự ký kết luận"),
    desc: tr("Phân rã cho thấy đóng góp của ảnh và từng nhóm khái niệm; bác sĩ quyết định kết luận cuối cùng."),
  },
];

function GateChart({ weights }: { weights: number[] }) {
  const width = 420;
  const height = 218;
  const padL = 40;
  const padR = 16;
  const padT = 22;
  const padB = 42;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const maxVal = 1.0;
  const slotW = innerW / weights.length;
  const barW = Math.min(28, slotW * 0.62);
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <svg className="lp-chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={tr("Biểu đồ trọng số ảnh w(k) theo số nhóm đã xác minh k từ 0 đến 7")}>
      {ticks.map((t) => {
        const y = padT + innerH * (1 - t / maxVal);
        return (
          <g key={t}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="var(--line)" strokeWidth={1} />
            <text x={padL - 8} y={y + 4} textAnchor="end" fontSize={10.5} fill="var(--text-3)" fontFamily="var(--mono)">
              {t.toFixed(2)}
            </text>
          </g>
        );
      })}
      {weights.map((val, idx) => {
        const x = padL + idx * slotW + (slotW - barW) / 2;
        const barH = Math.max(2, (val / maxVal) * innerH);
        const y = padT + innerH - barH;
        return (
          <g key={idx}>
            <rect x={x} y={y} width={barW} height={barH} rx={3} fill="var(--ga)" />
            <text x={x + barW / 2} y={y - 6} textAnchor="middle" fontSize={9.5} fill="var(--text-2)" fontFamily="var(--mono)">
              {val.toFixed(3)}
            </text>
            <text x={x + barW / 2} y={height - 26} textAnchor="middle" fontSize={11} fill="var(--text-2)" fontFamily="var(--mono)">
              {idx}
            </text>
          </g>
        );
      })}
      <line x1={padL} y1={padT + innerH} x2={width - padR} y2={padT + innerH} stroke="var(--line-strong)" strokeWidth={1} />
      <text x={padL + innerW / 2} y={height - 5} textAnchor="middle" fontSize={10.5} fill="var(--text-3)">
        {tr("Số nhóm đã xác minh (k)")}
      </text>
    </svg>
  );
}

const CONCEPT_ICON: Record<string, L.LucideIcon> = {
  pigment_network: L.Grid3x3,
  streaks: L.Asterisk,
  pigmentation: L.Droplet,
  regression_structures: L.CircleDashed,
  dots_and_globules: L.CircleDot,
  blue_whitish_veil: L.Cloud,
  vascular_structures: L.Spline,
};

const ROLE_CARDS: { icon: L.LucideIcon; title: string; tag: string; desc: string; to: string; cta: string }[] = [
  { icon: L.Stethoscope, title: tr("Bác sĩ da liễu"), tag: tr("Khám ca có giải thích"), desc: tr("Nhận ca, xem xác suất 5 lớp và 7 tiêu chí, xác nhận hoặc sửa từng khái niệm rồi tự ký kết luận."), to: "/login", cta: tr("Đăng nhập") },
  { icon: L.UserRound, title: tr("Bệnh nhân"), tag: tr("Gửi ảnh, nhận kết luận"), desc: tr("Gửi ảnh và mô tả tổn thương, theo dõi trạng thái ca, đọc kết luận bác sĩ đã ký. Bệnh nhân không xem dữ liệu AI."), to: "/register", cta: tr("Tạo tài khoản") },
  { icon: L.NotebookPen, title: tr("Hồ sơ bệnh án"), tag: tr("Bệnh án điện tử"), desc: tr("Lập bệnh án 7 mục theo mẫu da liễu, tra mã ICD-10, xuất Word, Excel hoặc in trực tiếp."), to: "/login", cta: tr("Đăng nhập") },
  { icon: L.BrainCircuit, title: tr("So sánh mô hình"), tag: tr("4 mô hình, 1 ảnh"), desc: tr("Chạy GA-ECBM, ECBM, CBM và Black-box trên cùng ảnh mẫu Derm7pt để xem khác biệt khi sửa khái niệm."), to: "/login", cta: tr("Đăng nhập") },
  { icon: L.ShieldCheck, title: tr("Quản trị viên"), tag: tr("Vận hành hệ thống"), desc: tr("Duyệt tài khoản bác sĩ, quản lý người dùng và ca bệnh, xem nhật ký thao tác để kiểm chứng."), to: "/login", cta: tr("Đăng nhập") },
];

const AUTHORS = ["Dương Trần Quốc Khánh", "Lê Nhật Huy"];
const initialsOf = (n: string) => {
  const w = n.split(" ");
  return (w[w.length - 2][0] + w[w.length - 1][0]).toUpperCase();
};
const fold = (v: string) => v.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/g, "d").toLowerCase();

function Scroller({ children }: { children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const go = (dir: number) => ref.current?.scrollBy({ left: dir * ref.current.clientWidth * 0.8, behavior: "smooth" });
  return (
    <div className="ym-scroller">
      <div className="ym-track" ref={ref}>
        {children}
      </div>
      <button type="button" className="ym-arrow is-left" onClick={() => go(-1)} aria-label={tr("Trước")}>
        <L.ChevronLeft size={18} />
      </button>
      <button type="button" className="ym-arrow is-right" onClick={() => go(1)} aria-label={tr("Tiếp")}>
        <L.ChevronRight size={18} />
      </button>
    </div>
  );
}

export default function Landing() {
  const rootRef = useRef<HTMLDivElement>(null);
  const { data, error, loading, reload } = useApi<ThesisSummary>("/public/summary");
  const [q, setQ] = useState("");
  const [picked, setPicked] = useState<string>(CONCEPT_ORDER[0]);

  const totalStates = CONCEPT_ORDER.reduce((sum, g) => sum + CONCEPT_STATES[g].length, 0);
  const combos = CONCEPT_ORDER.reduce((prod, g) => prod * CONCEPT_STATES[g].length, 1);
  const gateWeights = data?.gate_w && data.gate_w.length > 0 ? data.gate_w : null;
  const names = (g: string) => [CONCEPT_EN[g], CONCEPT_VI[g], g, ...CONCEPT_STATES[g], ...CONCEPT_INFO[g].states.map((s) => s.name)];
  const hits = (norm: (v: string) => string) => CONCEPT_ORDER.filter((g) => names(g).some((v) => norm(v).includes(norm(q.trim()))));
  const exact = hits((v) => v.normalize("NFC").toLowerCase()); // gõ có dấu thì phân biệt "màng" với "mạng"
  const shown = exact.length ? exact : hits(fold);

  function search(e: React.FormEvent) {
    e.preventDefault();
    if (shown[0]) setPicked(shown[0]);
    document.getElementById("thang-7-diem")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const PickedIcon = CONCEPT_ICON[picked] ?? L.Circle;
  return (
    <div ref={rootRef} className="lp-page ym">
      <header className="ym-header">
        <div className="lp-container ym-header-inner">
          <Brand size={32} />
          <nav className="ym-nav" aria-label={tr("Điều hướng nội dung")}>
            <a href="#danh-cho-ai">{tr("Dành cho ai")}</a>
            <a href="#thang-7-diem">{tr("Thang 7 điểm")}</a>
            <a href="#phuong-phap">{tr("Phương pháp")}</a>
            <a href="#ket-qua">{tr("Kết quả")}</a>
            <a href="#nhom-tac-gia">{tr("Nhóm tác giả")}</a>
          </nav>
          <div className="ym-header-actions">
            <PrefToggles />
            <Link to="/login" className="ym-btn-outline">
              {tr("Đăng nhập")}
            </Link>
          </div>
        </div>
      </header>

      <main>
        {/* 1. Hero: dải xanh, ô tìm kiếm lớn */}
        <section className="ym-hero">
          <HeroArcs />
          <div className="lp-container ym-hero-grid">
            <div className="ym-hero-text">
              <h1>{tr("Hỗ trợ bác sĩ đọc ảnh soi da")}</h1>
              <p>{tr("GA-ECBM phân loại ảnh soi da thành 5 lớp và dự đoán 7 tiêu chí của thang 7 điểm; bác sĩ xác nhận hoặc sửa từng tiêu chí, chẩn đoán cập nhật ngay.")}</p>
              <form className="ym-search" onSubmit={search} role="search">
                <input value={q} onChange={(e) => setQ(e.target.value)} placeholder={tr("Tìm tiêu chí soi da: mạng sắc tố, vệt, chấm, mạch máu...")} aria-label={tr("Tìm tiêu chí soi da")} />
                <button type="submit" aria-label={tr("Tìm")}>
                  <L.Search size={20} />
                </button>
              </form>
            </div>
            <div className="ym-hero-art" aria-label={tr("Khung màn hình khám minh hoạ")}>
              <div className="ym-blob" />
              <div className="lp-mock ym-mock">
                <div className="lp-mock-bar">
                  <span className="lp-mock-case">
                    <span className="mono">CA-2026-0012</span>
                    <span className="badge badge-accent">{tr("Đang đánh giá")}</span>
                  </span>
                  <ChecklistMeter verified={3} size="sm" />
                </div>
                <div className="lp-mock-body">
                  <div>
                    <div className="lp-mock-block-head">
                      <span>{tr("Xác suất 5 lớp (GA-ECBM)")}</span>
                      <span>{withMath("{w}", { w: gateAt(3, 0.625) })}</span>
                    </div>
                    <ProbBars probabilities={HERO_PROBS} color="var(--ga)" />
                  </div>
                  <div className="lp-mock-concepts">
                    {HERO_CONCEPTS.slice(0, 4).map((row) => (
                      <div key={row.group} className={`lp-mock-row ${row.verified ? "is-verified" : ""}`}>
                        <span className="lp-mock-cname">{groupName(row.group)}</span>
                        <span className="lp-mock-cstate">{stateName(row.group, row.state)}</span>
                        <span className={`lp-mock-cstatus ${row.verified ? "is-on" : ""}`}>{row.verified ? tr("đã xác nhận") : tr("AI tự suy")}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* dải tab dưới hero */}
        <div className="ym-tabs">
          <div className="lp-container ym-tabs-inner">
            <a href="#danh-cho-ai" className="is-active">
              <L.Stethoscope size={18} /> {tr("Khám ca có giải thích")}
            </a>
            <a href="#thang-7-diem">
              <L.ListChecks size={18} /> {tr("Thang 7 điểm")}
            </a>
            <a href="#can-thiep">
              <L.MousePointerClick size={18} /> {tr("Sửa khái niệm")}
            </a>
            <a href="#ket-qua">
              <L.ChartColumn size={18} /> {tr("Kết quả thực nghiệm")}
            </a>
          </div>
        </div>

        {/* 2. Dành cho ai */}
        <section id="danh-cho-ai" className="ym-section">
          <div className="lp-container">
            <div className="ym-head">
              <div>
                <h2>{tr("Hệ thống dành cho ai")}</h2>
                <p>{tr("Mỗi vai trò có màn hình riêng, quyền riêng và nhật ký thao tác riêng.")}</p>
              </div>
              <Link to="/register" className="ym-pill">
                {tr("Tạo tài khoản")} <L.ChevronRight size={16} />
              </Link>
            </div>
            <Scroller>
              {ROLE_CARDS.map((c) => (
                <article key={c.title} className="ym-card ym-role">
                  <div className="ym-role-top">
                    <span className="ym-role-ico">
                      <c.icon size={30} strokeWidth={1.6} />
                    </span>
                    <h3>{c.title}</h3>
                    <span className="ym-role-tag">{c.tag}</span>
                    <p>{c.desc}</p>
                  </div>
                  <Link to={c.to} className="ym-card-foot">
                    {c.cta} <L.ChevronRight size={16} />
                  </Link>
                </article>
              ))}
            </Scroller>
          </div>
        </section>

        {/* 3. Vấn đề */}
        <section id="van-de" className="ym-section ym-section-soft">
          <div className="lp-container">
            <div className="ym-head">
              <div>
                <h2>{tr("Vì sao cần sửa khái niệm an toàn")}</h2>
                <p>{tr("Trong đọc ảnh soi da, bác sĩ cần biết mô hình dựa vào dấu hiệu nào và có thể chỉnh lại khi dấu hiệu đó chưa đúng. Các hướng tiếp cận trước đều có một giới hạn rõ ràng.")}</p>
              </div>
            </div>
            <div className="ym-grid-3">
              <article className="ym-card ym-problem">
                <div className="ym-problem-band is-gray">
                  <L.Box size={26} />
                </div>
                <div className="ym-problem-body">
                  <h3>{tr("Mô hình hộp đen")}</h3>
                  <p>{tr("Chỉ xuất ra nhãn chẩn đoán hoặc xác suất 5 lớp, không biểu diễn tiêu chí lâm sàng để bác sĩ kiểm tra hay điều chỉnh.")}</p>
                  <span className="ym-problem-stat">{tr("Không giải thích, không can thiệp")}</span>
                </div>
              </article>
              <article className="ym-card ym-problem">
                <div className="ym-problem-band is-gold">
                  <b>10.2%</b>
                </div>
                <div className="ym-problem-body">
                  <h3>Joint CBM</h3>
                  <p>{tr("Cho phép bác sĩ sửa khái niệm trung gian, nhưng khi sửa về đúng thì mô hình vẫn có thể làm hỏng nhiều dự đoán ban đầu đang đúng.")}</p>
                  <span className="ym-problem-stat">{tr("10.2% đúng → sai (sửa 1–3 nhóm)")}</span>
                </div>
              </article>
              <article className="ym-card ym-problem">
                <div className="ym-problem-band is-orange">
                  <b>34.5%</b>
                </div>
                <div className="ym-problem-body">
                  <h3>{tr("ECBM gốc")}</h3>
                  <p>{tr("Khi can thiệp khái niệm, vòng suy luận thứ hai chỉ dùng năng lượng khái niệm–nhãn và bỏ hẳn thông tin ảnh khi đa số nhóm vẫn là dự đoán.")}</p>
                  <span className="ym-problem-stat">{tr("34.5% đúng → sai (sửa 1–3 nhóm)")}</span>
                </div>
              </article>
            </div>
          </div>
        </section>

        {/* 4. Thang 7 điểm: hàng ô tròn như danh mục chuyên khoa */}
        <section id="thang-7-diem" className="ym-section">
          <div className="lp-container">
            <div className="ym-head">
              <div>
                <h2>{tr("7 tiêu chí của thang 7 điểm")}</h2>
                <p>{tr("Bảy dấu hiệu bác sĩ tìm trên ảnh soi da để phát hiện u hắc tố. Dấu hiệu bất thường được cộng 1 hoặc 2 điểm, tổng từ 3 điểm trở lên thì nghi u hắc tố. Chọn một tiêu chí để xem ý nghĩa.")}</p>
              </div>
              {q && (
                <button type="button" className="ym-pill is-ghost" onClick={() => setQ("")}>
                  {tr("Bỏ lọc “{q}”", { q })} <L.X size={14} />
                </button>
              )}
            </div>
            <div className="ym-specs">
              {CONCEPT_ORDER.map((g) => {
                const Ico = CONCEPT_ICON[g] ?? L.Circle;
                const on = shown.includes(g);
                return (
                  <button key={g} type="button" className={`ym-spec ${picked === g ? "is-active" : ""} ${on ? "" : "is-dim"}`} onClick={() => setPicked(g)}>
                    <span className="ym-spec-ico">
                      <Ico size={28} strokeWidth={1.6} />
                    </span>
                    <span className="ym-spec-name">{groupName(g)}</span>
                    {groupOriginal(g) && <span className="ym-spec-en">{groupOriginal(g)}</span>}
                  </button>
                );
              })}
            </div>
            {shown.length === 0 && <p className="ym-empty">{tr("Không có tiêu chí nào khớp “{q}”.", { q })}</p>}
            <div className="ym-card ym-spec-detail" key={picked}>
              <span className="ym-spec-ico is-big">
                <PickedIcon size={34} strokeWidth={1.6} />
              </span>
              <ConceptMeaning group={picked} />
            </div>
            <p className="ym-spec-note">{pointsNote()}</p>
          </div>
        </section>

        {/* 4. Phương pháp GA-ECBM */}
        <section id="phuong-phap" className="lp-section">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2 className="lp-section-title">{tr("Phương pháp GA-ECBM")}</h2>
              <p className="lp-section-sub">
                {tr("Giữ năng lượng ảnh của ECBM, thay phần năng lượng khái niệm–nhãn bằng bảng điểm cộng và điều tiết phần ảnh theo số nhóm khái niệm đã xác minh.")}
              </p>
            </div>
            <div className="lp-method-grid">
              <div>
                <ul className="lp-points">
                  <li>
                    <strong>{tr("Giữ hai năng lượng ảnh:")}</strong> {withMath(tr("mô hình giữ năng lượng ảnh–nhãn {imageLabel} và năng lượng ảnh–khái niệm {imageConcept} từ thiết kế của ECBM."), SYM)}
                  </li>
                  <li>
                    <strong>{tr("Bảng điểm cộng thay mạng MLP:")}</strong> {withMath(tr("năng lượng khái niệm–nhãn được thay bằng bảng điểm cộng {table} và độ lệch nhãn {bias}, giúp các nhóm khái niệm tách rời khi cố định nhãn."), SYM)}
                  </li>
                  <li>
                    <strong>{withMath(tr("Cổng trọng số ảnh giảm theo {k}:"), SYM)}</strong> {withMath(tr("cổng {gate} giảm dần theo số nhóm đã xác minh {k}, giữ thông tin ảnh khi mới sửa ít tiêu chí."), SYM)}
                  </li>
                  <li>
                    <strong>{tr("Hậu nghiệm chính xác dạng đóng:")}</strong> {withMath(tr("nhóm đã xác minh được gán đúng trạng thái bác sĩ chọn; nhóm chưa xác minh được cộng trên mọi trạng thái hợp lệ ({logSumExp}) mà không cần tối ưu lặp."), SYM)}
                  </li>
                </ul>
                <PosteriorFormula />
                <div className="lp-cost-row">
                  <div className="lp-cost-box">
                    <div className="lp-cost-val">{(totalStates * CLASSES.length).toLocaleString("en-US")}</div>
                    <div className="lp-cost-label">{tr("Số hạng khái niệm–nhãn của GA-ECBM: {n} trạng thái × {c} lớp", { n: totalStates, c: CLASSES.length })}</div>
                  </div>
                  <div className="lp-cost-box">
                    <div className="lp-cost-val">{(combos * CLASSES.length).toLocaleString("en-US")}</div>
                    <div className="lp-cost-label">{tr("Số hạng nếu liệt kê mọi tổ hợp khái niệm: {n} tổ hợp × {c} lớp", { n: combos.toLocaleString("en-US"), c: CLASSES.length })}</div>
                  </div>
                </div>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3 className="panel-title">{tr("Trọng số ảnh w(k) theo số nhóm đã xác minh")}</h3>
                </div>
                {loading && !data ? (
                  <Spinner label={tr("Đang tải trọng số cổng")} />
                ) : gateWeights ? (
                  <>
                    <GateChart weights={gateWeights} />
                    <p className="small muted" style={{ marginTop: 10 }}>
                      {withMath(tr("Từ {start} giảm dần xuống {end}. Giá trị lấy trực tiếp từ checkpoint đang chạy trên web."), {
                        start: gateAt(0, gateWeights[0]),
                        end: gateAt(gateWeights.length - 1, gateWeights[gateWeights.length - 1]),
                      })}
                    </p>
                  </>
                ) : (
                  <p className="small muted">{tr("Không có dữ liệu cổng w(k) từ API.")}</p>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* 5. Bác sĩ can thiệp thế nào */}
        <section id="can-thiep" className="lp-section lp-section-alt">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2 className="lp-section-title">{tr("Bác sĩ can thiệp thế nào")}</h2>
              <p className="lp-section-sub">
                {tr("Quy trình bốn bước ngắn trong màn hình khám, mọi lần xác nhận hoặc sửa đều được ghi nhật ký để kiểm chứng sau này.")}
              </p>
            </div>
            <div className="lp-steps">
              {INTERVENTION_STEPS.map((item) => (
                <article key={item.step} className="lp-step">
                  <span className="lp-step-num">{item.step}</span>
                  <h3 className="lp-step-title">{item.title}</h3>
                  <p className="lp-step-desc">{item.desc}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 6. Kết quả */}
        <section id="ket-qua" className="lp-section">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2 className="lp-section-title">{tr("Kết quả thực nghiệm")}</h2>
              <p className="lp-section-sub">
                {tr("Black-box đạt Macro F1 cao nhất khi chưa sửa khái niệm. Hai bảng dưới cho thấy hiệu năng ban đầu và mức thay đổi khi sửa khái niệm về đúng.")}
              </p>
            </div>

            {loading && !data ? (
              <Spinner label={tr("Đang tải số liệu thực nghiệm")} />
            ) : error ? (
              <ErrorBox message={error} onRetry={reload} />
            ) : data ? (
              <div className="stack">
                <div className="panel panel-flush">
                  <div className="panel-head">
                    <h3 className="panel-title">{tr("Chẩn đoán khi chưa sửa khái niệm")}</h3>
                  </div>
                  <DiagnosisTable data={data} />
                </div>

                <div className="panel panel-flush">
                  <div className="panel-head">
                    <h3 className="panel-title">{tr("Khi sửa khái niệm về đúng")}</h3>
                  </div>
                  <InterventionTable data={data} />
                </div>

                <div className="panel">
                  <div className="panel-head">
                    <h3 className="panel-title">{tr("Tỉ lệ Đúng → Sai theo số nhóm được sửa")}</h3>
                  </div>
                  <LineChart
                    x={data.by_k.k}
                    series={["ga_ecbm", "cbm", "ecbm"].map((m) => modelSeries(m, data.by_k.harm[m]))}
                    yMin={0}
                    yMax={40}
                    yFormat={(v) => `${v.toFixed(0)}%`}
                    xTitle={tr("Số nhóm khái niệm được sửa (k)")}
                    yTitle={tr("% tổng số ca đổi từ đúng thành sai")}
                  />
                </div>

                <div className="lp-reading">
                  <div className="lp-reading-title">{tr("Đọc kết quả")}</div>
                  <p className="lp-reading-text">{tr(data.reading)}</p>
                </div>
                <p className="lp-source">{tr("Nguồn:")} {tr(data.source)}</p>
              </div>
            ) : null}
          </div>
        </section>

        {/* 7. Giới hạn */}
        <section id="gioi-han" className="lp-section lp-section-alt">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2 className="lp-section-title">{tr("Giới hạn của mô hình")}</h2>
              <p className="lp-section-sub">{tr("Những điều cần lưu ý trước khi đọc kết quả của hệ thống demo.")}</p>
            </div>
            {data && data.limitations.length > 0 ? (
              <ul className="lp-limits">
                {data.limitations.map((item, idx) => (
                  <li key={idx}>{tr(item)}</li>
                ))}
              </ul>
            ) : loading ? (
              <Spinner label={tr("Đang tải danh sách giới hạn")} />
            ) : (
              <p className="muted">{tr("Không tải được danh sách giới hạn từ API.")}</p>
            )}
            <div className="notice notice-warn lp-limit-note">
              <strong>{tr("Không dùng để chẩn đoán thật.")}</strong> {tr("Hệ thống chỉ phục vụ nghiên cứu khoá luận và minh hoạ quy trình bác sĩ kiểm tra khái niệm.")}
            </div>
          </div>
        </section>

        {/* 8. Nhóm tác giả */}
        <section id="nhom-tac-gia" className="ym-section">
          <div className="lp-container">
            <div className="ym-head">
              <div>
                <h2>{tr("Nhóm tác giả")}</h2>
              </div>
            </div>
            <div className="ym-team">
              <div className="ym-team-list">
                {AUTHORS.map((n) => (
                  <div key={n} className="ym-member">
                    <span className="ym-member-ava">{initialsOf(n)}</span>
                    <div>
                      <b>{n}</b>
                      <span>{tr("Khoa CNTT, Đại học Tôn Đức Thắng")}</span>
                    </div>
                  </div>
                ))}
              </div>
              <div className="ym-team-quote">
                <p>{tr("Hệ thống demo minh hoạ quy trình bác sĩ kiểm tra và sửa từng tiêu chí soi da. Số liệu trên trang lấy trực tiếp từ checkpoint và kết quả thực nghiệm của khoá luận.")}</p>
                <a href="#ket-qua" className="ym-pill">
                  {tr("Xem kết quả")} <L.ChevronRight size={16} />
                </a>
              </div>
            </div>
          </div>
        </section>

        {/* 9. Dải kêu gọi dùng thử */}
        <section className="ym-cta">
          <div className="lp-container ym-cta-grid">
            <div>
              <h2>{tr("Dùng thử hệ thống demo")}</h2>
              <ul>
                <li>
                  <L.Stethoscope size={18} /> {tr("Khám ca với 5 lớp và 7 tiêu chí có giải thích")}
                </li>
                <li>
                  <L.MousePointerClick size={18} /> {tr("Sửa khái niệm, chẩn đoán cập nhật ngay")}
                </li>
                <li>
                  <L.NotebookPen size={18} /> {tr("Hồ sơ bệnh án xuất Word / Excel")}
                </li>
                <li>
                  <L.Languages size={18} /> {tr("Giao diện sáng / tối, tiếng Việt / English")}
                </li>
              </ul>
              <div className="ym-cta-actions">
                <Link to="/login" className="ym-btn-white">
                  {tr("Đăng nhập")}
                </Link>
                <Link to="/register" className="ym-btn-ghost">
                  {tr("Tạo tài khoản")}
                </Link>
              </div>
            </div>
            <div className="ym-cta-art" aria-hidden>
              <div className="ym-phone">
                <div className="ym-phone-bar" />
                <div className="ym-phone-card">
                  <b>CA-2026-0012</b>
                  <span>{tr("Đang đánh giá")}</span>
                  <i style={{ width: "86%" }} />
                  <i style={{ width: "11%" }} />
                  <i style={{ width: "4%" }} />
                </div>
                <div className="ym-phone-card is-ok">
                  <b>{tr("Kết luận đã ký")}</b>
                  <span>{tr("BS. Trần Minh An")}</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="ym-footer">
        <div className="lp-container ym-footer-grid">
          <div>
            <Brand size={32} />
            <p>
              <b>{tr("Khoá luận tốt nghiệp")}</b> · {tr("Khoa Công nghệ thông tin, Đại học Tôn Đức Thắng")}
            </p>
            <p>{tr("Mô hình GA-ECBM: sửa khái niệm an toàn cho chẩn đoán ảnh soi da.")}</p>
          </div>
          <div>
            <h4>{tr("Nội dung")}</h4>
            <a href="#thang-7-diem">{tr("Thang 7 điểm")}</a>
            <a href="#phuong-phap">{tr("Phương pháp")}</a>
            <a href="#can-thiep">{tr("Bác sĩ can thiệp")}</a>
            <a href="#ket-qua">{tr("Kết quả")}</a>
          </div>
          <div>
            <h4>{tr("Tài liệu")}</h4>
            <span>Derm7pt · Kawahara et al., IEEE JBHI 2019</span>
            <span>ECBM · Xu et al., ICLR 2024</span>
            <a href="#gioi-han">{tr("Giới hạn của mô hình")}</a>
          </div>
          <div>
            <h4>{tr("Tài khoản")}</h4>
            <Link to="/login">{tr("Đăng nhập")}</Link>
            <Link to="/register">{tr("Đăng ký")}</Link>
            <Link to="/forgot-password">{tr("Quên mật khẩu")}</Link>
          </div>
        </div>
        <div className="ym-footer-legal">
          <div className="lp-container">
            <p>{tr(DISCLAIMER)}</p>
            <p>© 2026 {tr("Nhóm tác giả GA-ECBM")}</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
