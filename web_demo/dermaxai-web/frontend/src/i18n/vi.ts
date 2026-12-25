import { locale, t } from "../lib/i18n";
import { translated } from "../lib/i18n";
// Chuỗi giao diện tiếng Việt dùng chung (NF-12). Tên trạng thái khái niệm ở đây là mã tiếng Anh của Derm7pt;
// tên hiển thị và ý nghĩa nằm trong concepts.ts.

export const DISCLAIMER =
  "Hệ thống demo phục vụ nghiên cứu khoá luận. Kết quả AI chỉ hỗ trợ bác sĩ, không thay thế chẩn đoán y khoa. Dữ liệu bệnh nhân là dữ liệu giả.";

export const CLASSES = ["BCC", "NEV", "MEL", "MISC", "SK"] as const;
export type ClassCode = (typeof CLASSES)[number];

export const CLASS_VI: Record<string, string> = translated({
  BCC: "Ung thư biểu mô tế bào đáy",
  NEV: "Nốt ruồi",
  MEL: "U hắc tố",
  MISC: "Nhóm khác",
  SK: "Dày sừng tiết bã",
  OTHER: "Khác",
});

export const CLASS_SHORT_VI: Record<string, string> = translated({
  BCC: "Ung thư BM TB đáy",
  NEV: "Nốt ruồi",
  MEL: "U hắc tố",
  MISC: "Nhóm khác",
  SK: "Dày sừng tiết bã",
  OTHER: "Khác",
});

export const CONCEPT_ORDER = [
  "pigment_network",
  "streaks",
  "pigmentation",
  "regression_structures",
  "dots_and_globules",
  "blue_whitish_veil",
  "vascular_structures",
] as const;
export type ConceptGroup = (typeof CONCEPT_ORDER)[number];

export const CONCEPT_STATES: Record<string, string[]> = {
  pigment_network: ["absent", "atypical", "typical"],
  streaks: ["absent", "irregular", "regular"],
  pigmentation: ["absent", "diffuse irregular", "diffuse regular", "localized irregular", "localized regular"],
  regression_structures: ["absent", "blue areas", "combinations", "white areas"],
  dots_and_globules: ["absent", "irregular", "regular"],
  blue_whitish_veil: ["absent", "present"],
  vascular_structures: ["absent", "arborizing", "comma", "dotted", "hairpin", "linear irregular", "within regression", "wreath"],
};

export const CONCEPT_EN: Record<string, string> = translated({
  pigment_network: "Pigment network",
  streaks: "Streaks",
  pigmentation: "Pigmentation",
  regression_structures: "Regression structures",
  dots_and_globules: "Dots and globules",
  blue_whitish_veil: "Blue-whitish veil",
  vascular_structures: "Vascular structures",
});

export const CONCEPT_VI: Record<string, string> = translated({
  pigment_network: "mạng sắc tố",
  streaks: "vệt",
  pigmentation: "sắc tố",
  regression_structures: "cấu trúc thoái triển",
  dots_and_globules: "chấm và cầu",
  blue_whitish_veil: "màng trắng xanh",
  vascular_structures: "cấu trúc mạch máu",
});

export const MODEL_KEYS = ["ga_ecbm", "ecbm", "cbm", "blackbox"] as const;
export type ModelKey = (typeof MODEL_KEYS)[number];
export const MODEL_NAME: Record<string, string> = {
  ga_ecbm: "GA-ECBM",
  ecbm: "ECBM",
  cbm: "Joint CBM",
  blackbox: "Black-box",
};
// Màu mô hình cố định ở mọi biểu đồ (mục 8 của đặc tả), giá trị nằm trong styles.css.
export const MODEL_COLOR: Record<string, string> = {
  ga_ecbm: "var(--ga)",
  ecbm: "var(--ecbm)",
  cbm: "var(--cbm)",
  blackbox: "var(--bb)",
};
// Kiểu nét của đường, để phân biệt được cả khi in đen trắng hoặc người xem mù màu.
export const MODEL_DASH: Record<string, string | undefined> = { ecbm: "6 4", cbm: "2 3", blackbox: "10 3 2 3" };

export const CASE_STATUS_VI: Record<string, string> = translated({
  pending: "Chờ tiếp nhận",
  assigned: "Đã tiếp nhận",
  analyzed: "AI đã phân tích",
  reviewing: "Đang đánh giá",
  finalized: "Đã kết luận",
  cancelled: "Đã huỷ",
});

/** Bệnh nhân không xem dữ liệu AI, nên hai bước "AI đã phân tích" và "Đang đánh giá" chỉ hiện là "Đang khám". */
export function caseStatus(status: string, patient = false): string {
  if (patient && (status === "analyzed" || status === "reviewing")) return t("Đang khám");
  if (patient && status === "finalized") return t("Đã có kết luận");
  return CASE_STATUS_VI[status] ?? status;
}

export const USER_STATUS_VI: Record<string, string> = translated({
  pending: "Chờ duyệt",
  active: "Hoạt động",
  locked: "Đã khoá",
  rejected: "Bị từ chối",
  deleted: "Đã xoá",
});

export const ROLE_VI: Record<string, string> = translated({ patient: "Bệnh nhân", doctor: "Bác sĩ", admin: "Quản trị" });

export const LOCATION_VI: Record<string, string> = translated({
  head_neck: "Đầu - cổ",
  trunk: "Thân",
  upper_limb: "Chi trên",
  lower_limb: "Chi dưới",
  palm_sole: "Lòng bàn tay / chân",
  genital: "Sinh dục",
  other: "Khác",
});

export const SYMPTOM_VI: Record<string, string> = translated({
  itching: "Ngứa",
  bleeding: "Chảy máu",
  size_change: "Thay đổi kích thước",
  color_change: "Thay đổi màu",
  pain: "Đau",
});

export const SEX_VI: Record<string, string> = translated({ male: "Nam", female: "Nữ", other: "Khác" });

export const REVIEW_ACTION_VI: Record<string, string> = translated({ confirm: "Xác nhận", correct: "Sửa", unset: "Bỏ xác minh" });

export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function num(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

export function signed(value: number, digits = 2): string {
  const s = value.toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits); // số quá nhỏ: không hiện "−0.00"
  return value > 0 ? `+${s}` : s.replace("-", "−");
}

export function dateVi(iso: string | null | undefined, withTime = false): string {
  if (!iso) return "—";
  // Backend trả thời gian UTC không kèm múi giờ.
  const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
  if (iso.length === 10) {
    const [y, m, day] = iso.split("-");
    return `${day}/${m}/${y}`;
  }
  const date = d.toLocaleDateString(locale(), { day: "2-digit", month: "2-digit", year: "numeric" });
  if (!withTime) return date;
  const time = d.toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" });
  return `${time} ${date}`;
}

/** Dải cảnh báo theo ngôn ngữ đang chọn. */
export function disclaimer(): string {
  return t(DISCLAIMER);
}
