import { getLang, t as tr } from "../lib/i18n";
import { CONCEPT_EN, CONCEPT_VI } from "./vi";
// Nghĩa của 7 tiêu chí và 28 trạng thái, viết cho người không chuyên da liễu.
// Định nghĩa đối chiếu với từ điển của dermoscopedia.org và Ayhan và cộng sự (An Bras Dermatol 2015, phần mạch máu).
// Xếp theo thứ tự dễ đọc: không có, bình thường, bất thường. Thứ tự chỉ số của mô hình nằm ở CONCEPT_STATES (vi.ts).

export interface StateInfo {
  /** tên trạng thái trong Derm7pt */
  state: string;
  name: string;
  meaning: string;
  /** điểm của thang 7 điểm gốc (Argenziano 1998); cộng lại đúng bằng cột seven_point_score của cả 1011 ca Derm7pt */
  points: 0 | 1 | 2;
}

const absent = (meaning: string): StateInfo => ({ state: "absent", name: tr("Không có"), meaning, points: 0 });

export const CONCEPT_INFO: Record<string, { what: string; states: StateInfo[] }> = {
  pigment_network: {
    what: tr("Các đường nâu đan vào nhau thành lưới, trông như tổ ong."),
    states: [
      absent(tr("Không thấy lưới sắc tố.")),
      { state: "typical", name: tr("Điển hình"), meaning: tr("Đường lưới đều về màu, độ dày và khoảng cách, mờ dần ra rìa. Hay gặp ở nốt ruồi lành."), points: 0 },
      { state: "atypical", name: tr("Không điển hình"), meaning: tr("Đường lưới chỗ dày chỗ mảnh, màu và khoảng cách không đều, phân bố lệch, thường dừng đột ngột ở rìa."), points: 2 },
    ],
  },
  streaks: {
    what: tr("Các đường nâu đen hoặc mấu tròn nhỏ chĩa ra ở rìa tổn thương."),
    states: [
      absent(tr("Không thấy vệt ở rìa.")),
      { state: "regular", name: tr("Đều"), meaning: tr("Vệt giống nhau về cỡ và màu, xếp đều quanh cả vòng rìa. Hay gặp ở nốt ruồi Reed."), points: 0 },
      { state: "irregular", name: tr("Không đều"), meaning: tr("Vệt khác nhau về cỡ, hình dạng hoặc màu, chỉ nằm ở một phần rìa."), points: 1 },
    ],
  },
  pigmentation: {
    what: tr("Đám màu nâu sẫm đến đen, đậm tới mức che mất các chi tiết bên dưới."),
    states: [
      absent(tr("Không có đám màu đậm.")),
      { state: "localized regular", name: tr("Khu trú, đều"), meaning: tr("Đám đậm nằm gọn một chỗ, màu và hình dạng đều. Nghiêng về lành tính."), points: 0 },
      { state: "diffuse regular", name: tr("Lan toả, đều"), meaning: tr("Đám đậm lan rộng trên tổn thương, màu đều. Nghiêng về lành tính."), points: 0 },
      { state: "localized irregular", name: tr("Khu trú, không đều"), meaning: tr("Đám đậm ở một chỗ nhưng lệch tâm hoặc hình dạng méo mó."), points: 1 },
      { state: "diffuse irregular", name: tr("Lan toả, không đều"), meaning: tr("Đám đậm lan rộng, chỗ đậm chỗ nhạt, phân bố lộn xộn."), points: 1 },
    ],
  },
  regression_structures: {
    what: tr("Dấu vết một phần tổn thương đã tự tiêu đi, để lại mô sẹo và hạt sắc tố."),
    states: [
      absent(tr("Không thấy dấu vết thoái triển.")),
      { state: "white areas", name: tr("Vùng trắng"), meaning: tr("Mảng trắng như sẹo, sáng hơn da xung quanh."), points: 1 },
      { state: "blue areas", name: tr("Vùng xanh"), meaning: tr("Vùng xám xanh, thường là nhiều chấm li ti như rắc hạt tiêu."), points: 1 },
      { state: "combinations", name: tr("Cả hai"), meaning: tr("Có cả vùng trắng và vùng xanh."), points: 1 },
    ],
  },
  dots_and_globules: {
    what: tr("Các đốm tròn nhỏ màu nâu, đen hoặc xám xanh. Chấm nhỏ hơn 0.1 mm, cầu lớn hơn."),
    states: [
      absent(tr("Không thấy chấm hay cầu.")),
      { state: "regular", name: tr("Đều"), meaning: tr("Cỡ, hình dạng và màu gần như nhau, phân bố đều. Hay gặp ở nốt ruồi lành."), points: 0 },
      { state: "irregular", name: tr("Không đều"), meaning: tr("Cỡ, hình dạng hoặc màu khác nhau, nằm lộn xộn, thường ở gần rìa."), points: 1 },
    ],
  },
  blue_whitish_veil: {
    what: tr("Vùng xanh không rõ cấu trúc, bên trên phủ một lớp trắng mờ như kính mờ."),
    states: [
      absent(tr("Không thấy lớp màng này.")),
      { state: "present", name: tr("Có màng"), meaning: tr("Thường chỉ phủ một phần tổn thương, ở chỗ gồ lên."), points: 2 },
    ],
  },
  vascular_structures: {
    what: tr("Hình dạng các mạch máu nhỏ nhìn thấy qua bề mặt da."),
    states: [
      absent(tr("Không thấy mạch máu.")),
      { state: "comma", name: tr("Hình dấu phẩy"), meaning: tr("Mạch ngắn, hơi cong, ít phân nhánh. Hay gặp ở nốt ruồi trong bì."), points: 0 },
      { state: "arborizing", name: tr("Phân nhánh như cây"), meaning: tr("Mạch lớn, đỏ tươi, rõ nét, chia dần thành nhánh nhỏ. Hay gặp ở ung thư biểu mô tế bào đáy."), points: 0 },
      { state: "hairpin", name: tr("Hình kẹp tóc"), meaning: tr("Mạch uốn thành vòng chữ U. Hay gặp ở dày sừng tiết bã."), points: 0 },
      // Derm7pt gọi là "wreath"; tài liệu hiện nay gọi kiểu mạch này là "crown vessels".
      { state: "wreath", name: tr("Dạng vòng hoa"), meaning: tr("Mạch nằm quanh rìa, hướng vào giữa nhưng không cắt ngang. Hay gặp ở tăng sản tuyến bã."), points: 0 },
      { state: "within regression", name: tr("Trong vùng thoái triển"), meaning: tr("Mạch nằm trong vùng thoái triển, thang điểm không tính là mạch bất thường."), points: 0 },
      { state: "dotted", name: tr("Dạng chấm"), meaning: tr("Các chấm đỏ li ti. Gặp ở u hắc tố và cả nốt ruồi Spitz."), points: 2 },
      { state: "linear irregular", name: tr("Dạng đường, không đều"), meaning: tr("Các đường mạch khác nhau về cỡ, hình dạng và hướng đi, phân bố ngẫu nhiên."), points: 2 },
    ],
  },
};

/** Bản tiếng Việt ghi kèm tên gốc của Derm7pt; bản tiếng Anh thì tên đã là tiếng Anh nên không ghi lặp. */
const withOriginal = getLang() === "vi";

/** Tên nhóm: "Mạng sắc tố", bản tiếng Anh là "Pigment network". */
export function groupName(group: string): string {
  const vi = withOriginal ? CONCEPT_VI[group] : undefined;
  return vi ? vi[0].toUpperCase() + vi.slice(1) : CONCEPT_EN[group] ?? group;
}

/** Tên gốc của nhóm để ghi kèm: "Pigment network", trống ở bản tiếng Anh. */
export const groupOriginal = (group: string): string => (withOriginal ? CONCEPT_EN[group] ?? "" : "");

const stateInfo = (group: string, state: string | null | undefined) => CONCEPT_INFO[group]?.states.find((s) => s.state === state);

/** Tên trạng thái: "Không điển hình", bản tiếng Anh là "Atypical". */
export const stateName = (group: string, state: string | null | undefined): string => stateInfo(group, state)?.name ?? state ?? "—";

/** Tên gốc của trạng thái để ghi kèm: "atypical", trống ở bản tiếng Anh. */
export const stateOriginal = (state: string | null | undefined): string => (withOriginal ? state ?? "" : "");

/** Tên đầy đủ trên một dòng: "Không điển hình (atypical)". */
export const stateLabel = (group: string, state: string): string => (withOriginal ? `${stateName(group, state)} (${state})` : stateName(group, state));

export const stateMeaning = (group: string, state: string | null | undefined): string => stateInfo(group, state)?.meaning ?? "";
