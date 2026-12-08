# Chuỗi "chạy đến khi đạt": Additive ECBM vượt ECBM về concept (Derm7pt dx5, B3-ISIC 512)

Ghi TRƯỚC khi train, 03/12/2026. User: "cứ thực hiện liên tục đến khi đạt thì thôi". Chỉ validation (203 ca), không đụng
test. Train trên Kaggle GPU (T4), không chạy trên Mac. Mỗi vòng chỉ một thay đổi. Mọi vòng dùng **cùng một bộ tiêu chí**
dưới đây, không sửa giữa chừng.

## Vì sao cần chuỗi này
Additive ECBM (w = 1) đã hơn ECBM về chẩn đoán (val, TB 3 seed: F1 0.768 vs 0.759, AUC 0.935 vs 0.911) và can thiệp. Trục
duy nhất còn thua là concept accuracy: 0.698 vs 0.709. Cổng đọc concept hậu kiểm (`PLAN_concept_gate.md`) đưa lên 0.706,
KHÔNG ĐẠT; trần trong mẫu cũng dưới ECBM. Muốn vượt thì phải đổi cách train.

## Mốc (val, đã có, không train lại)
| | seed 42 | seed 123 | seed 2026 | TB |
|---|---:|---:|---:|---:|
| ECBM concept acc | 0.6897 | 0.7185 | 0.7199 | 0.7094 |
| Additive concept acc (posterior) | 0.6904 | 0.6995 | 0.7044 | 0.6981 |

Additive w = 1, TB 3 seed (`results/val_posthoc_summary.json`, `ga_ecbm/gate_off`):
- chẩn đoán: F1 0.7682, AUC 0.9347;
- concept F1 0.4322;
- can thiệp: gây hại k1–3 1.64 %, int AUC 0.7793 (hình thang của đường accuracy theo k/7).

ECBM: F1 0.7586, AUC 0.9105, concept F1 0.4160.

## Tiêu chí chung cho mọi vòng
Concept đọc bằng posterior p(c_g | x), như mọi số Additive đã báo. Can thiệp chấm ở w = 1, quy ước Additive từ 03/12.

**Giai đoạn 1** (seed 42 / 123 / 2026, TB): ĐẠT khi đủ cả 4.
1. **Concept accuracy** ≥ 0.7094 (ECBM) **và** ≥ 0.7031 (Additive + 0.5 điểm), đồng thời tăng so với Additive ở ≥ 2/3 seed.
2. **Concept Macro F1** ≥ 0.4272 (Additive − 0.5 điểm).
3. **Chẩn đoán:**
   - Macro F1 ≥ 0.7586 (ECBM) và ≥ 0.7582 (Additive − 1 điểm);
   - AUC ≥ 0.9247 (Additive − 1 điểm, đã cao hơn ECBM 0.9105).
4. **Can thiệp (w = 1):** gây hại k1–3 ≤ 2.14 % (Additive + 0.5 điểm) và int AUC ≥ 0.7743 (Additive − 0.005).

**Giai đoạn 2** (xác nhận, chỉ khi giai đoạn 1 đạt). Lý do: chạy nhiều vòng trên cùng 203 ca làm dễ đạt nhờ may.
- Train biến thể và ECBM trên 3 seed mới (7, 99, 2027), cùng cấu hình.
- ĐẠT khi biến thể ≥ ECBM cùng seed về concept accuracy, concept F1, Macro F1 và AUC (TB 3 seed mới).
- Chỉ khi qua giai đoạn 2 mới gọi là **ĐẠT** và dừng chuỗi.

## Thứ tự các vòng (ghi trước; vòng sau chỉ chạy khi vòng trước KHÔNG ĐẠT)
1. **Cổng gradient concept** (vòng này, mô tả bên dưới).
2. **Tăng trọng số NLL concept của posterior** lên bằng L_xc: tổng theo 7 nhóm thay vì trung bình (×7). Train thẳng cách đọc
   dùng để báo cáo mạnh ngang đầu concept.
3. **L_xc trên concept sạch** thay vì concept đã xáo trộn (bỏ khoảng 4 % nhãn concept nhiễu do cy_augment áp cả vào L_xc).
4. **Ghép:** các thay đổi đã có lợi ở vòng 1–3 (concept accuracy tăng, chẩn đoán không giảm), cộng thêm cổng đọc concept hậu
   kiểm (`PLAN_concept_gate.md`, quy tắc đã ghi).

Hết 4 vòng mà vẫn không đạt thì báo user, đề xuất hướng mới, không tự mở rộng tiếp.

## Vòng 1: cổng gradient concept
**Bằng chứng (val, cộng 3 seed).** Đầu concept của Additive bị kéo sang phục vụ chẩn đoán:
- **blue_whitish_veil:** đọc trực tiếp argmin E_g chỉ nhận ra 6/138 ca "có", ECBM nhận ra 43/138.
- **pigment_network:** đọc trực tiếp 0.627, ECBM 0.658. Qua posterior còn 0.578, vì chỉ 91/252 ca "absent" được đoán đúng
  (ECBM 177).

**Nguyên nhân khả dĩ.** Trong Additive, E_concept nằm ngay trong đường chẩn đoán: log p(y|x) có Σ_g logsumexp_s(−E_g + θ_g).
Ba loss nhãn của GA (NLL nhãn, can thiệp, đơn điệu) vì vậy đẩy gradient vào E_concept. Trong ECBM, E_concept chỉ học từ L_xc.

**Thay đổi.** Ba loss nhãn dùng giá trị E_concept nhưng **không truyền gradient vào E_concept** (cũng không vào backbone qua
đường E_concept).
- θ, b_y, cổng, E_class vẫn học từ loss nhãn.
- E_concept chỉ học từ L_xc và NLL concept của posterior, như cũ.
- Giá trị forward không đổi; mọi thứ khác giữ nguyên, kể cả seed và thứ tự số ngẫu nhiên.

**Kiểm tra trong notebook.** Trước khi train: gradient của loss nhãn theo E_concept phải bằng 0, của NLL concept phải khác 0.
Không qua thì dừng.

**Chạy.**
- Kaggle T4×2, 100 epoch, chọn checkpoint theo Macro F1 val như mọi mô hình.
- Hai kernel private: tk1 chạy seed 42 + 123, tk3 chạy seed 2026 (tk3 kẹt hàng chờ thì chuyển tk2).
- Notebook gốc là `derm7pt_dx5/notebooks/derm7pt_dx5_ga_ecbm.ipynb`. Bản sửa:
  `derm7pt_dx5/notebooks/derm7pt_dx5_ga_ecbm_concept_grad_gate.ipynb`.

**Rủi ro ghi trước.** Chẩn đoán có thể giảm, vì E_concept không còn được chỉnh cho chẩn đoán. Tiêu chí 3 kiểm điều này.

## Kết quả vòng 1 (04/12/2026, ghi SAU khi chạy)
- Kernel private: `khnhdngtrnquc/dermaxai-nb-ga-cgg-512-s42-123` và `huylenhathehe/dermaxai-nb-ga-cgg-512-s2026`.
  Kiểm cổng gradient qua (tắt cổng 6.1, bật cổng 0). Không kiểm khớp checkpoint mốc, vì tk1 kẹt hàng chờ nên chuyển sang tk2.
- Chấm bằng `grade_concept_rounds.py ga_ecbm_cgg`.

| seed | F1 | AUC | concept acc (Additive) | concept F1 | gây hại k1–3 (w = 1) | int AUC |
|---|---:|---:|---|---:|---:|---:|
| 42 | 0.7457 | 0.9452 | 0.7002 (0.6904) | 0.4438 | 2.59 % | 0.7923 |
| 123 | 0.7668 | 0.9326 | 0.6911 (0.6995) | 0.4272 | 1.60 % | 0.7753 |
| 2026 | 0.7611 | 0.9271 | 0.7002 (0.7044) | 0.4384 | 2.94 % | 0.7698 |
| **TB** | **0.7579** | **0.9350** | **0.6972** | **0.4364** | **2.38 %** | **0.7791** |

Tiêu chí:
- ✗ 1. concept acc 0.6972 < 0.7094, chỉ tăng ở 1/3 seed.
- ✓ 2. concept F1.
- ✗ 3a. F1 0.7579 < 0.7586; ✓ 3b. AUC.
- ✗ 4a. gây hại 2.38 % > 2.14 %; ✓ 4b. int AUC.

⇒ **KHÔNG ĐẠT.** Chặn gradient chẩn đoán vào E_concept không làm concept tốt lên:
- đọc trực tiếp 0.6997, gần như cũ (0.6976);
- posterior 0.6972.

Giả thuyết "loss nhãn kéo lệch nhánh concept" không được ủng hộ. Chuyển sang vòng 2.

## Kết quả vòng 2: NLL concept cộng 7 nhóm (05/12/2026, ghi SAU khi chạy)
- Kernel: `ehehee/dermaxai-nb-ga-cnllsum-512-s42-123` và `huylenhathehe/dermaxai-nb-ga-cnllsum-512-s2026`.
- Kiểm khớp checkpoint mốc seed 42 qua: accuracy, concept acc, gây hại k1–3 (w = 1) và accuracy k = 7 trùng 4 chữ số.

| seed | epoch | F1 | AUC | concept acc (Additive) | concept F1 | gây hại k1–3 | int AUC |
|---|---:|---:|---:|---|---:|---:|---:|
| 42 | 50 | 0.7857 | 0.9414 | 0.7150 (0.6904) | 0.4545 | 1.54 % | 0.7947 |
| 123 | 26 | 0.7376 | 0.9084 | 0.7080 (0.6995) | 0.4321 | 2.18 % | 0.7190 |
| 2026 | 61 | 0.7619 | 0.9360 | 0.7333 (0.7044) | 0.4723 | 1.34 % | 0.7925 |
| **TB** | | **0.7617** | **0.9286** | **0.7187** | **0.4530** | **1.69 %** | **0.7688** |

Tiêu chí:
- ✓ 1. concept acc 0.7187 ≥ 0.7094, tăng 3/3 seed.
- ✓ 2. concept F1 0.4530.
- ✓ 3. F1 0.7617 và AUC 0.9286.
- ✓ 4a. gây hại 1.69 %.
- ✗ 4b. int AUC 0.7688 < 0.7743.

⇒ **KHÔNG ĐẠT** (7/8).
- Trượt do seed 123: checkpoint epoch 26 có accuracy k = 0 chỉ 0.690, nên đường can thiệp thấp.
- Hai seed còn lại có int AUC 0.79, cao hơn mốc.
- Concept tăng rõ: pigment_network 0.585 → 0.652, blue_whitish_veil 0.880.
- So với Additive, chẩn đoán giảm nhẹ: F1 −0.7 điểm, AUC −0.6 điểm.

Theo thứ tự đã ghi, chạy vòng 3.

## Vòng phụ 2b: gộp trọng số Additive + vòng 2 (model soup), ghi TRƯỚC khi chạy (05/12/2026)
User: "kết hợp nó với additive", đồng ý làm model soup. Không train; chỉ chấm lại val trên Kaggle. Chạy song song vòng 3,
không thay thứ tự vòng 1–4.

**Vì sao có thể được.** Additive và vòng 2 train từ cùng khởi tạo, cùng seed, cùng thứ tự batch; chỉ khác trọng số NLL
concept (÷7 hay không). Hai checkpoint cùng seed vì vậy có thể nằm gần nhau trong không gian tham số, và trung bình trọng
số có thể giữ concept của vòng 2 cùng chẩn đoán / can thiệp của Additive. Kết quả vẫn là **một** mô hình, chi phí suy luận
không đổi. Đây là kỹ thuật hậu kiểm, sẽ ghi đúng như vậy khi viết.

**Cách làm.** Với mỗi seed s ∈ {42, 123, 2026}: θ_soup = (1 − α)·θ_Additive(s) + α·θ_vòng2(s), trung bình mọi tensor số thực
của state_dict (gồm thống kê BatchNorm và tham số cổng); num_batches_tracked lấy của Additive. Chấm val bằng đúng code
chấm của notebook vòng 2.

**Quyết định chỉ dựa vào α = 0.5, cố định trước.** Lưới α ∈ {0, 0.25, 0.75, 1} chỉ báo để mô tả, không dùng để chọn
(chọn α trên chính 203 ca val là khớp quá mức). α = 0 và α = 1 là kiểm khớp: phải trùng số đã lưu của Additive và
vòng 2 (accuracy, Macro F1, AUC, concept acc; sai lệch ≤ 0.005), không trùng thì kết quả soup không dùng được.

**Tiêu chí:** đúng 8 tiêu chí giai đoạn 1 ở trên, chấm bằng `grade_concept_rounds.py ga_ecbm_soup050`. Đạt thì sang giai
đoạn 2: train Additive + vòng 2 + ECBM trên seed 7 / 99 / 2027, gộp α = 0.5, so với ECBM cùng seed.

**Rủi ro ghi trước.** Nếu hai checkpoint cách xa nhau (vòng 2 seed 123 chọn epoch 26, Additive epoch 49), trung bình trọng
số có thể tệ hơn cả hai (vùng loss cao giữa hai điểm). Lưới α sẽ cho thấy điều này.

## Kết quả vòng phụ 2b: model soup (05/12/2026, ghi SAU khi chạy)
- Kernel private: `ehehee/dermaxai-nb-ga-soup-512` (chỉ chấm val, khoảng 15 phút GPU).
- Checkpoint vòng 2 ở dataset private `ehehee/derm7pt-dx5-cnllsum-b3isic512-checkpoints`.
- Kiểm khớp α = 0 / α = 1 qua ở cả 3 seed: sai lệch 0.00000 so với số đã lưu, sha256 khớp.
- Notebook: `derm7pt_dx5/notebooks/derm7pt_dx5_ga_ecbm_soup.ipynb`.

TB 3 seed theo α (α = 0 là Additive, α = 1 là vòng 2):

| α | F1 | AUC | concept acc | concept F1 | gây hại k1–3 (w = 1) | int AUC (w = 1) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.7682 | 0.9347 | 0.6981 | 0.4322 | 1.64 % | 0.7793 |
| 0.25 | 0.7610 | 0.9397 | 0.6997 | 0.4356 | 1.75 % | 0.7779 |
| **0.5** | **0.7529** | **0.9385** | **0.7072** | **0.4414** | **1.30 %** | **0.7736** |
| 0.75 | 0.7604 | 0.9339 | 0.7108 | 0.4447 | 1.63 % | 0.7734 |
| 1 | 0.7617 | 0.9286 | 0.7187 | 0.4530 | 1.69 % | 0.7688 |

α = 0.5 theo từng seed:

| seed | F1 | AUC | concept acc | int AUC |
|---|---:|---:|---:|---:|
| 42 | 0.7634 | 0.9380 | 0.6995 | 0.7863 |
| 123 | 0.7636 | 0.9337 | 0.7030 | 0.7524 |
| 2026 | 0.7319 | 0.9438 | 0.7192 | 0.7819 |

Tiêu chí (α = 0.5):
- ✗ 1a. concept acc 0.7072 < 0.7094; ✓ 1b (≥ 0.7031); ✓ 1c (tăng 3/3 seed).
- ✓ 2. concept F1 0.4414.
- ✗ 3a. Macro F1 0.7529 < 0.7586; ✓ 3b. AUC 0.9385.
- ✓ 4a. gây hại 1.30 %.
- ✗ 4b. int AUC 0.7736 < 0.7743.

⇒ **KHÔNG ĐẠT** (5/8).
- Gộp trọng số không lấy được "phần tốt của cả hai". Concept và int AUC nằm đúng khoảng giữa hai mô hình, gần như tuyến tính theo α.
- Macro F1 ở α = 0.5 thấp hơn cả hai đầu. Giảm mạnh nhất ở seed 2026: 0.7319.
- Hai điểm có lợi:
  - AUC 0.9385, cao hơn cả hai mô hình gốc (hiệu ứng làm mượt thường thấy của soup);
  - gây hại 1.30 %, thấp nhất.
- Không có α nào trong lưới đạt đủ 8 tiêu chí:
  - α = 0.75 có concept 0.7108 ≥ ECBM nhưng F1 0.7604 và int AUC 0.7734 vẫn trượt;
  - α không được chọn trên val, theo luật đã ghi.

## Kết quả vòng 3: L_xc trên concept sạch (05/12/2026, ghi SAU khi chạy)
- Kernel: `khnhdngtrnquc/dermaxai-nb-ga-cleanxc-512-s42-123-2026`, cả 3 seed một kernel.
- Kiểm cổng gradient qua. Không kiểm khớp checkpoint mốc, vì tk1/tk3 kẹt hàng chờ; đã kiểm ở vòng 2.

| seed | epoch | F1 | AUC | concept acc (Additive; đọc trực tiếp) | concept F1 | gây hại k1–3 | int AUC |
|---|---:|---:|---:|---|---:|---:|---:|
| 42 | 44 | 0.7913 | 0.9393 | 0.7143 (0.6904; 0.7115) | 0.4472 | 2.43 % | 0.7735 |
| 123 | 78 | 0.7505 | 0.9355 | 0.7037 (0.6995; 0.7199) | 0.4482 | 0.74 % | 0.7843 |
| 2026 | 66 | 0.7553 | 0.9167 | 0.7072 (0.7044; 0.7213) | 0.4534 | 2.05 % | 0.7682 |
| **TB** | | **0.7657** | **0.9305** | **0.7084** (trực tiếp 0.7176) | **0.4496** | **1.74 %** | **0.7753** |

Tiêu chí:
- ✗ 1a. concept acc 0.7084 < 0.7094 (thiếu 0.1 điểm); ✓ 1b, ✓ 1c (3/3 seed).
- ✓ 2. concept F1.
- ✓ 3a, ✓ 3b.
- ✓ 4a, ✓ 4b.

⇒ **KHÔNG ĐẠT** (7/8).
- Lần đầu chẩn đoán và can thiệp đều đạt cùng lúc với concept tăng.
- Đọc trực tiếp argmin E_g cho 0.7176, cao hơn ECBM, nhưng tiêu chí đã ghi dùng posterior nên không đổi cách đọc sau khi
  xem số.

## Vòng 4: ghép, ghi TRƯỚC khi chạy (05/12/2026)
**Thay đổi "có lợi".** Theo thứ tự đã ghi, vòng 4 ghép các thay đổi có lợi ở vòng 1–3.
- Diễn giải "chẩn đoán không giảm" là vẫn qua tiêu chí 3 (Macro F1 ≥ 0.7586, AUC ≥ 0.9247). Ghi rõ diễn giải này trước khi
  chạy.
- Vòng 1: concept 0.6972, không tăng ⇒ không dùng.
- Vòng 2 (concept 0.7187, qua tiêu chí 3) và vòng 3 (0.7084, qua tiêu chí 3) ⇒ dùng cả hai.

**Mô hình.** Train lại với `CONCEPT_NLL_SUM = CLEAN_XC = 1` (`ALLOW_COMBINE = 1`), 3 seed, mọi thứ khác như cũ. Sau đó áp
cổng đọc concept hậu kiểm của `PLAN_concept_gate.md` lên năng lượng val đã lưu, đúng quy tắc đã ghi:
- λ_g ∈ {0, 0.1, …, 1} cho từng nhóm;
- chọn theo NLL trên 4 fold, áp OOF cho fold còn lại;
- fold lấy từ `default_rng(0)`;
- hoà thì lấy λ lớn hơn.

**Quyết định.** Biến thể vòng 4 là mô hình ghép **cộng** cổng đọc concept.
- Concept acc / F1 lấy theo OOF của cổng.
- Chẩn đoán và can thiệp không đổi theo cổng, lấy từ `validation.json`.
- Cùng 8 tiêu chí như trên.
- Số của mô hình ghép không cổng (đọc posterior) báo kèm, không phải tiêu chí.

Không đạt thì hết 4 vòng đã ghi: báo user và đề xuất hướng mới.

## Kết quả vòng 4: ghép + cổng đọc concept (05/12/2026, ghi SAU khi chạy)
- Kernel: `ehehee/dermaxai-nb-ga-combo-512-s42-123` và `khnhdngtrnquc/dermaxai-nb-ga-combo-512-s2026-acc2` (tk3 kẹt hàng chờ,
  đã xoá).
- Kiểm cổng gradient và kiểm khớp checkpoint mốc đều qua.
- Cổng đọc concept: Kaggle CPU `ehehee/dermaxai-combo-concept-gate` v2. v1 lỗi cú pháp (`null`), chưa tính gì. Hai cách
  đọc tính lại trùng `validation.json`, lệch 0.0000.

| seed | epoch | F1 | AUC | concept acc posterior | concept acc cổng OOF | concept F1 cổng | gây hại k1–3 | int AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 81 | 0.7579 | 0.9352 | 0.7424 | 0.7474 | 0.5159 | 1.26 % | 0.7841 |
| 123 | 38 | 0.7352 | 0.9166 | 0.7213 | 0.7157 | 0.4315 | 1.48 % | 0.7433 |
| 2026 | 47 | 0.7969 | 0.9432 | 0.7220 | 0.7270 | 0.4587 | 0.81 % | 0.7983 |
| **TB** | | **0.7634** | **0.9317** | **0.7286** | **0.7300** | **0.4687** | **1.18 %** | **0.7753** |

Tiêu chí, biến thể quyết định = ghép + cổng:
- ✓ 1a. concept acc 0.7300 ≥ 0.7094; ✓ 1b; ✓ 1c (3/3 seed so với Additive).
- ✓ 2. concept F1 0.4687.
- ✓ 3a. F1 0.7634; ✓ 3b. AUC 0.9317.
- ✓ 4a. gây hại 1.18 %; ✓ 4b. int AUC 0.7753.

⇒ **Giai đoạn 1 ĐẠT** (8/8). Bản không cổng (posterior) cũng đạt 8/8: concept 0.7286, F1 concept 0.4763.

Ghi chú:
- Cổng chỉ thêm 0.14 điểm concept acc và làm concept F1 giảm 0.8 điểm. Phần tăng gần như hoàn toàn đến từ cách train.
- int AUC 0.7753 sát ngưỡng 0.7743. Seed 123 vẫn thấp (0.743), cùng kiểu với vòng 2.

## Giai đoạn 2 (xác nhận), ghi TRƯỚC khi chạy (05/12/2026)
**Train.**
- Mô hình ghép (notebook vòng 4, không đổi gì ngoài SEEDS) và ECBM (`derm7pt_dx5_ecbm.ipynb`, chỉ đổi SEEDS) trên seed 7 / 99
  / 2027.
- Cùng công thức, chọn checkpoint theo Macro F1 val.

**Cổng.** Áp cổng đọc concept như vòng 4: cùng code, cùng quy tắc OOF.

**ĐẠT** khi biến thể (ghép + cổng) ≥ ECBM cùng seed, xét TB 3 seed mới, ở cả 4 chỉ số:
- concept accuracy;
- concept Macro F1;
- Macro F1;
- AUC.

**Báo kèm, không phải tiêu chí:**
- bản không cổng;
- gây hại và int AUC (w = 1) của biến thể;
- can thiệp của ECBM theo giao thức đã dùng.

## Kết quả giai đoạn 2 (05/12/2026, ghi SAU khi chạy)
Kernel:
- mô hình ghép: `ehehee/dermaxai-nb-ga-combo-512-s7-99`, `huylenhathehe/dermaxai-nb-ga-combo-512-s2027`;
- ECBM: `khnhdngtrnquc/dermaxai-nb-ecbm-512-s7-99` v2, `ehehee/dermaxai-nb-ecbm-512-s2027` v2. v1 lỗi cú pháp ở dòng SEEDS,
  chưa train.

| val, seed | ghép: F1 | AUC | concept acc | concept F1 | ECBM: F1 | AUC | concept acc | concept F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 0.7372 | 0.9367 | 0.7248 | 0.4744 | 0.7480 | 0.8962 | 0.7150 | 0.4305 |
| 99 | 0.7710 | 0.9281 | 0.6967 | 0.4308 | 0.7809 | 0.8997 | 0.6833 | 0.3520 |
| 2027 | 0.7673 | 0.9298 | 0.7150 | 0.4498 | 0.7971 | 0.8836 | 0.7016 | 0.4086 |
| **TB** | **0.7585** | **0.9315** | **0.7122** | **0.4517** | **0.7753** | **0.8931** | **0.7000** | **0.3970** |

- ✓ concept acc 0.7122 ≥ 0.7000 (bản không cổng);
- ✓ concept F1 0.4517 ≥ 0.3970;
- ✗ **Macro F1 0.7585 < 0.7753**;
- ✓ AUC 0.9315 ≥ 0.8931.

⇒ **Giai đoạn 2 KHÔNG ĐẠT.** Cổng đọc concept không đổi p(y | x) nên không cứu được Macro F1; không chạy cổng cho seed mới.

Báo kèm:
- Ghép, w = 1: gây hại k1–3 1.75 %, int AUC 0.7685.
- ECBM, giao thức đã dùng (suy luận gradient): gây hại k1–3 33.4 %, int AUC 0.509.

Phân tích (hậu kiểm, không phải tiêu chí):
- Macro F1 của mô hình ghép thấp hơn ECBM ở **5/6 seed** (cả 3 seed cũ, trừ 2026). Vòng 4 qua giai đoạn 1 chỉ vì ngưỡng là
  TB của ECBM trên 3 seed cũ (0.7586), thấp hơn TB trên seed mới (0.7753).
- Phần thua tập trung ở MISC: precision 0.60 so với 0.67 (đoán MISC 30.2 ca / 25 ca thật). BCC chỉ có 7 ca nên rất nhiễu.
- Additive gốc trên seed cũ có F1 0.7682. Hai thay đổi về concept đẩy F1 xuống 0.7634.
- Đọc trực tiếp argmin E_concept của mô hình ghép (TB 6 seed 0.7204) ngang đọc posterior (0.7204). Tức là phần tăng concept
  nằm ở chính E_concept, không cần θ.

## Vòng 5: NLL concept chỉ train E_concept, ghi TRƯỚC khi chạy (05/12/2026)
**Giả thuyết.** Ở mô hình ghép, NLL concept (cộng 7 nhóm, trọng số ×7) truyền gradient vào cả θ, b_y và E_class qua
p(y | x). θ vì vậy bị kéo về phía mô tả p(c | y) (sinh), thay vì phân biệt nhãn, làm F1 giảm. Phần tăng concept nằm ở
E_concept (xem trên), nên có thể giữ.

**Thay đổi duy nhất so với vòng 4.** Cờ `CONCEPT_NLL_HEAD = 1`. NLL concept tính với θ, b_y, E_class đã detach:
- giá trị p(c_g | x) không đổi;
- chỉ E_concept nhận gradient từ NLL concept;
- θ, b_y, E_class chỉ học từ loss nhãn (L_xy, L_cy, NLL nhãn của posterior, can thiệp, đơn điệu) như ECBM.

Ô 12a thêm phép kiểm: khi bật cờ, gradient của NLL concept theo θ, b_y, E_class bằng 0; theo E_concept khác 0.

**Train.** 6 seed 42 / 123 / 2026 / 7 / 99 / 2027, mọi thứ khác như vòng 4, chọn checkpoint theo Macro F1 val.

**Tiêu chí.** So với ECBM, TB cùng 6 seed. Đọc concept bằng posterior, không cổng; cổng đã bỏ vì gần như không thêm gì.
1. concept acc ≥ 0.7047;
2. concept Macro F1 ≥ 0.4065;
3. Macro F1 ≥ 0.7670;
4. AUC ≥ 0.9018;
5. w = 1: gây hại k1–3 ≤ 2.14 % và int AUC ≥ 0.7743 (giữ như giai đoạn 1).

Báo kèm: số seed có F1 ≥ ECBM cùng seed; so với vòng 4 trên cùng 6 seed.

**Xác nhận.** Cả 6 seed đều đã được nhìn khi chọn hướng. Nếu ĐẠT 1–5, train vòng 5 và ECBM trên 3 seed mới 11 / 31 / 2028,
cùng tiêu chí 1–5 so với ECBM trên các seed đó. Chỉ khi qua bước này mới gọi là ĐẠT.

## Kết quả vòng 5 (05/12/2026, ghi SAU khi chạy)
Kernel: `ehehee/dermaxai-nb-ga-cnllhead-512-s42-123`, `khnhdngtrnquc/dermaxai-nb-ga-cnllhead-512-s2026-7`,
`huylenhathehe/dermaxai-nb-ga-cnllhead-512-s99-2027`. Các phép kiểm trước khi train đều qua:
- cổng gradient;
- NLL concept bản detach lệch 1.2e-7, gradient vào θ/b_y/E_class = 0;
- kiểm khớp checkpoint mốc.

| seed | epoch | F1 (ECBM) | AUC | concept acc (ECBM) | concept F1 | gây hại k1–3 | int AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 44 | 0.7765 (0.7685) | 0.9326 | 0.7319 (0.6897) | 0.4778 | 2.25 % | 0.7813 |
| 123 | 39 | 0.7575 (0.7432) | 0.9230 | 0.7101 (0.7185) | 0.4507 | 1.62 % | 0.7516 |
| 2026 | 55 | 0.7830 (0.7641) | 0.9397 | 0.7255 (0.7199) | 0.4721 | 1.71 % | 0.7914 |
| 7 | 46 | 0.7463 (0.7480) | 0.9219 | 0.7199 (0.7150) | 0.4659 | 2.31 % | 0.7798 |
| 99 | 29 | 0.7795 (0.7809) | 0.9271 | 0.6918 (0.6833) | 0.4375 | 2.10 % | 0.7481 |
| 2027 | 92 | 0.7540 (0.7971) | 0.9280 | 0.7375 (0.7016) | 0.5152 | 0.92 % | 0.7820 |
| **TB** | | **0.7661** (0.7670) | **0.9287** | **0.7194** (0.7047) | **0.4698** | **1.82 %** | **0.7724** |

- ✓ 1. concept acc 0.7194 ≥ 0.7047;
- ✓ 2. concept F1 0.4698 ≥ 0.4065;
- ✗ **3. Macro F1 0.7661 < 0.7670** (thiếu 0.0009);
- ✓ 4. AUC 0.9287 ≥ 0.9018;
- 5. gây hại ✓ 1.82 % ≤ 2.14 %, nhưng ✗ **int AUC 0.7724 < 0.7743**.

⇒ **Vòng 5 KHÔNG ĐẠT** (4/6).

Báo kèm:
- F1 ≥ ECBM ở 3/6 seed (vòng 4: 1/6).
- So với vòng 4 trên cùng 6 seed:
  - F1 0.7609 → 0.7661;
  - concept 0.7204 → 0.7194;
  - concept F1 0.464 → 0.470;
  - int AUC 0.7719 → 0.7724. Vòng 4 cũng dưới ngưỡng int AUC trên 6 seed.
- Đoán dư MISC đã giảm (TB 24 ca đoán / 25 ca thật).
- Khoảng cách F1 0.0009 nhỏ hơn nhiều so với độ lệch giữa seed (~0.02). Vẫn ghi KHÔNG ĐẠT theo tiêu chí.

## Vòng 6: trọng số NLL nhãn của posterior = 3, ghi TRƯỚC khi chạy (05/12/2026)
**Giả thuyết.** Chẩn đoán của Additive đọc từ posterior p(y | x), nhưng NLL nhãn của posterior chỉ có trọng số 1. Trong khi
đó NLL concept cộng 7 nhóm có trọng số ~7, còn ECBM cho loss chẩn đoán của nó (L_xy) trọng số 3. Cho NLL nhãn của posterior
trọng số 3, ngang L_xy của ECBM, thì đại lượng dùng để chẩn đoán được ưu tiên như ở ECBM. Kỳ vọng: F1 tăng, và accuracy ở
k nhỏ tăng kéo int AUC lên.

**Thay đổi duy nhất so với vòng 5.** Cờ `JOINT_Y3 = 1`: tổng loss dùng 3·NLL nhãn của posterior thay vì 1·. Mọi thứ khác
giữ nguyên.

**Train và tiêu chí.** Như vòng 5: cùng 6 seed, cùng tiêu chí 1–5 so với ECBM TB 6 seed. Đạt thì xác nhận trên seed
11 / 31 / 2028, train cả ECBM.

## Kết quả vòng 6 (05/12/2026, ghi SAU khi chạy)
Kernel: `ehehee/dermaxai-nb-ga-jy3-512-s42-123`, `khnhdngtrnquc/dermaxai-nb-ga-jy3-512-s2026-7`,
`huylenhathehe/dermaxai-nb-ga-jy3-512-s99-2027`. Các phép kiểm trước khi train đều qua.

| TB 6 seed | vòng 6 | vòng 5 | ECBM |
|---|---:|---:|---:|
| concept acc | 0.6995 ✗ | 0.7194 | 0.7047 |
| concept F1 | 0.4396 ✓ | 0.4698 | 0.4065 |
| Macro F1 | 0.7497 ✗ | 0.7661 | 0.7670 |
| AUC | 0.9182 ✓ | 0.9287 | 0.9018 |
| gây hại k1–3 | 1.76 % ✓ | 1.82 % | |
| int AUC | 0.7684 ✗ | 0.7724 | |

⇒ **Vòng 6 KHÔNG ĐẠT** (3/6), kém vòng 5 ở mọi chỉ số chính.
- 4/6 seed chọn epoch rất sớm (24–26): NLL nhãn ×3 làm mô hình khớp nhanh rồi tụt.
- Loss nhãn vẫn truyền vào E_concept, nên khi tăng trọng số, concept giảm.
- Bỏ hướng tăng trọng số nhãn.

Hậu kiểm, không phải tiêu chí (TB 6 seed):
- F1 của riêng nhánh ảnh: vòng 4 0.748, vòng 5 0.7465, ECBM (E_class) 0.7642.
- Accuracy: vòng 5 0.7603, ECBM 0.7611.
- Additive thua ECBM ở Macro F1 vì nhánh ảnh yếu hơn: backbone dùng chung phải gánh thêm NLL concept (×7); posterior chỉ
  bù lại được phần lớn.

## Vòng 7: NLL concept không đi vào backbone, ghi TRƯỚC khi chạy (05/12/2026)
**Giả thuyết.** Ở vòng 5, NLL concept (×7) vẫn truyền gradient qua E_concept vào backbone dùng chung, làm nhánh ảnh yếu
(F1 nhánh ảnh 0.7465 so với 0.7642 của ECBM). Nếu NLL concept chỉ train các tham số của đầu concept, backbone nhận đúng các
loss như ECBM cộng loss nhãn của posterior. Kỳ vọng: nhánh ảnh và F1 tăng; concept giữ được nhờ đầu concept vẫn học từ NLL
concept.

**Thay đổi duy nhất so với vòng 5** (không có cờ của vòng 6). Cờ `CONCEPT_NLL_NOTRUNK = 1`:
- NLL concept tính trên E_concept chạy lại từ đặc trưng đã detach, cùng mặt nạ dropout: lưu rồi đặt lại trạng thái RNG,
  trạng thái RNG sau đó giữ như cũ.
- Giá trị không đổi.
- Gradient vào backbone từ NLL concept bằng 0.

Ô 12a thêm phép kiểm: giá trị NLL concept trùng, gradient theo đặc trưng bằng 0, theo tham số đầu concept khác 0.

**Train và tiêu chí.** Như vòng 5: cùng 6 seed, cùng tiêu chí 1–5 so với ECBM TB 6 seed. Đạt thì xác nhận trên seed
11 / 31 / 2028, train cả ECBM.

## Kết quả vòng 7 (05/12/2026, ghi SAU khi chạy)
Kernel: `ehehee/dermaxai-nb-ga-notrunk-512-s42-123`, `khnhdngtrnquc/dermaxai-nb-ga-notrunk-512-s2026-7`,
`huylenhathehe/dermaxai-nb-ga-notrunk-512-s99-2027`. Các phép kiểm trước khi train đều qua:
- bản không vào backbone lệch 0, gradient vào đặc trưng = 0;
- kiểm khớp checkpoint mốc.

| seed | epoch | F1 (ECBM) | AUC | concept acc (ECBM) | concept F1 | gây hại k1–3 | int AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 87 | 0.8061 (0.7685) | 0.9509 | 0.7220 (0.6897) | 0.4951 | 1.10 % | 0.7939 |
| 123 | 51 | 0.7348 (0.7432) | 0.9355 | 0.7051 (0.7185) | 0.4478 | 1.19 % | 0.7869 |
| 2026 | 100 | 0.7733 (0.7641) | 0.9351 | 0.7347 (0.7199) | 0.5280 | 0.93 % | 0.8151 |
| 7 | 45 | 0.7506 (0.7480) | 0.9266 | 0.7115 (0.7150) | 0.4523 | 1.89 % | 0.7835 |
| 99 | 81 | 0.7303 (0.7809) | 0.9342 | 0.7255 (0.6833) | 0.4855 | 1.34 % | 0.7733 |
| 2027 | 100 | 0.7535 (0.7971) | 0.9303 | 0.7354 (0.7016) | 0.5206 | 1.42 % | 0.7863 |
| **TB** | | **0.7581** (0.7670) | **0.9354** | **0.7224** (0.7047) | **0.4882** | **1.31 %** | **0.7898** |

- ✓ 1. concept acc 0.7224;
- ✓ 2. concept F1 0.4882;
- ✗ **3. Macro F1 0.7581 < 0.7670**;
- ✓ 4. AUC 0.9354;
- ✓ 5. gây hại 1.31 %, int AUC 0.7898.

⇒ **Vòng 7 KHÔNG ĐẠT** (5/6).

Báo kèm:
- Accuracy 0.7767, so với ECBM 0.7611 và vòng 5 0.7603.
- So với vòng 5, vòng 7 tốt hơn ở concept, concept F1, AUC, gây hại và int AUC.
- F1 ≥ ECBM ở 3/6 seed.
- Giả thuyết "nhánh ảnh mạnh lên" sai: F1 nhánh ảnh 0.7441, không tăng.
- Toàn bộ khoảng thua Macro F1 nằm ở BCC, lớp chỉ có 7 ca val:
  - F1 lớp BCC 0.788 so với 0.867 của ECBM, tức TB ~1.5 ca đoán nhầm thành BCC;
  - riêng lớp này kéo Macro F1 xuống ~0.016;
  - các lớp khác ngang hoặc hơn ECBM (NEV 0.822 / 0.795, MEL 0.721 / 0.715, MISC 0.711 / 0.712, SK 0.748 / 0.746).
- Dừng chỉnh tiếp trên 6 seed này: khoảng thua còn lại phụ thuộc 1–2 ca BCC, chỉnh thêm là dò theo nhiễu. Hỏi user về
  tiêu chí.

## Xác nhận vòng 7 trên seed mới, ghi TRƯỚC khi chạy (05/12/2026)
**Quyết định của user (05/12, sau khi xem kết quả vòng 7).** Tiêu chí F1 đổi từ "≥ ECBM" sang "không kém ECBM quá 0.01".
Các tiêu chí khác giữ nguyên. Ghi rõ: tiêu chí này đặt **sau** khi thấy vòng 7 trên 6 seed cũ (F1 thua 0.009), nên chỉ có
giá trị nhờ bước xác nhận trên seed chưa từng dùng.

**Train.** Vòng 7 (notebook `notrunk`, chỉ đổi SEEDS) và ECBM (`derm7pt_dx5_ecbm.ipynb`, chỉ đổi SEEDS) trên seed 11 / 31 /
2028. Chưa seed nào trong ba seed này từng được dùng. Cùng công thức, chọn checkpoint theo Macro F1 val.

**ĐẠT** khi, xét TB 3 seed mới so với ECBM cùng seed:
1. concept acc ≥ ECBM;
2. concept Macro F1 ≥ ECBM;
3. Macro F1 ≥ ECBM − 0.01;
4. AUC ≥ ECBM;
5. w = 1: gây hại k1–3 ≤ 2.14 % và int AUC ≥ 0.7743.

Báo kèm: accuracy, F1 từng lớp, TB 9 seed (6 cũ + 3 mới), can thiệp ECBM theo giao thức đã dùng. Không đụng tập test.

## Kết quả xác nhận vòng 7 trên seed 11 / 31 / 2028 (05/12/2026, ghi SAU khi chạy)
Kernel: `ehehee/dermaxai-nb-ga-notrunk-512-s11-31`, `huylenhathehe/dermaxai-nb-ga-notrunk-512-s2028`,
`khnhdngtrnquc/dermaxai-nb-ecbm-512-s11-31`, `ehehee/dermaxai-nb-ecbm-512-s2028`.

| seed | vòng 7: acc | F1 | AUC | concept acc | concept F1 | ECBM: acc | F1 | AUC | concept acc | concept F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.7833 | 0.7527 | 0.9283 | 0.7213 | 0.4784 | 0.7980 | 0.7830 | 0.9030 | 0.7277 | 0.4545 |
| 31 | 0.7488 | 0.7721 | 0.9336 | 0.7009 | 0.4359 | 0.8079 | 0.7778 | 0.9098 | 0.7262 | 0.4464 |
| 2028 | 0.7586 | 0.7575 | 0.9205 | 0.6995 | 0.4319 | 0.7833 | 0.7741 | 0.8759 | 0.6953 | 0.4051 |
| **TB** | 0.7635 | **0.7608** | **0.9275** | **0.7072** | **0.4487** | 0.7964 | **0.7783** | **0.8962** | **0.7164** | **0.4353** |

- ✗ **1. concept acc 0.7072 < 0.7164**;
- ✓ 2. concept F1 0.4487 ≥ 0.4353;
- ✗ **3. Macro F1 0.7608 < 0.7683** (ECBM − 0.01);
- ✓ 4. AUC 0.9275 ≥ 0.8962;
- ✓ 5. gây hại 2.01 % ≤ 2.14 %, int AUC 0.7759 ≥ 0.7743. ECBM: gây hại 29.7 %, int AUC 0.555.

⇒ **Xác nhận KHÔNG ĐẠT** (4/6). Theo quyết định của user, **dừng chuỗi tại đây**, không chạy thêm vòng nào.

TB 9 seed (6 cũ + 3 mới), chỉ để mô tả:

| | vòng 7 | ECBM |
|---|---:|---:|
| accuracy | 0.7723 | 0.7729 |
| Macro F1 | 0.7590 | 0.7707 |
| AUC | 0.9328 | 0.8999 |
| concept acc | 0.7173 | 0.7086 |
| concept F1 | 0.4751 | 0.4161 |
| gây hại k1–3 | 1.54 % | 32.0 % (giao thức ECBM) |
| int AUC | 0.7852 | 0.528 (giao thức ECBM) |

- F1 ≥ ECBM ở 3/9 seed.

Kết luận chuỗi:
- Additive (vòng 7) hơn ECBM rõ và ổn định ở AUC (+0.033), concept Macro F1 (+0.059) và sửa concept (gây hại ~1.5 %
  so với ~30 %).
- Concept accuracy chỉ hơn nhẹ (+0.9 điểm TB 9 seed) và không vững: thua ở bộ seed xác nhận.
- Macro F1 thua ECBM nhẹ nhưng nhất quán (−0.012 TB 9 seed, 6/9 seed); accuracy ngang.
- Không nên viết "Additive hơn ECBM về chẩn đoán". Nên viết: AUC hơn, Macro F1 / accuracy ngang hoặc thua nhẹ.

## Bổ sung (user yêu cầu 05/12): Additive gốc trên 6 seed còn lại, ghi TRƯỚC khi chạy
**Mục đích.** So vòng 7 với Additive gốc trên cùng 9 seed. Đây là so sánh mô tả, không phải vòng cải tiến mới.

**Train.** Additive gốc trên seed 7 / 99 / 2027 / 11 / 31 / 2028:
- generator `make_notebook.py base`, không bật cờ nào, cách train trùng `derm7pt_dx5_ga_ecbm.ipynb`;
- chỉ thêm chấm can thiệp w = 1 và xuất năng lượng val;
- kernel tài khoản 1 kiểm khớp checkpoint gốc seed 42.

**Cách đọc** (TB 9 seed, cùng seed):
- **"Vòng 7 hơn Additive gốc"** khi cả bốn điều sau đúng:
  - concept acc cao hơn;
  - concept Macro F1 cao hơn;
  - int AUC (w = 1) cao hơn;
  - Macro F1 không thấp hơn quá 0.01.
- Báo kèm: AUC, accuracy, gây hại, số seed vòng 7 hơn ở từng chỉ số, và Additive gốc so với ECBM trên 9 seed.

### Kết quả (05/12, validation, 9 seed)
Chạy xong 3 kernel; kiểm khớp checkpoint mốc qua. 3 seed cũ của Additive gốc lấy can thiệp w = 1 từ `ga_ecbm_soup000_*` (α = 0, trùng mô hình gốc: cùng F1 / concept acc). ECBM dùng can thiệp gốc của nó. Script: `scratchpad/train_gate/grade_base9.py`.

| TB 9 seed | Acc | Macro F1 | AUC | Concept acc | Concept F1 | Gây hại k1–3 | Acc k7 | int AUC |
|---|---|---|---|---|---|---|---|---|
| ECBM | 0.7729 | 0.7707 | 0.8999 | 0.7086 | 0.4161 | 31.95% | 0.522 | 0.528 |
| Additive gốc | 0.7630 | 0.7647 | 0.9280 | 0.6917 | 0.4237 | 1.92% | 0.782 | 0.771 |
| Vòng 7 | 0.7723 | 0.7590 | 0.9328 | 0.7173 | 0.4751 | 1.54% | 0.800 | 0.785 |

Riêng 6 seed mới: Macro F1 gốc 0.7630, vòng 7 0.7528 (−0.010), ECBM 0.7768.

**Số seed / 9.**

| So sánh | Acc | F1 | AUC | Concept acc | Concept F1 | Gây hại thấp hơn | int AUC |
|---|---|---|---|---|---|---|---|
| Vòng 7 hơn gốc | 5 | 5 | 5 | 9 | 9 | 7 | 8 |
| Gốc hơn ECBM | 5 | 4 | 9 | 3 | 6 | 9 | 9 |
| Vòng 7 hơn ECBM | 5 | 3 | 9 | 5 | 8 | 9 | 9 |

**Kết luận theo cách đọc: vòng 7 hơn Additive gốc — ĐÚNG.**
- Concept acc +2.6 điểm, concept F1 +0.051: vững, 9/9 seed.
- int AUC +0.015 (8/9 seed); gây hại thấp hơn.
- Macro F1 −0.006, trong ngưỡng 0.01; AUC +0.005.

**Additive gốc so với ECBM (9 seed).**
- Hơn rõ: AUC (+0.028, 9/9) và sửa concept.
- Thua: Macro F1 (−0.006, 4/9) và concept acc (−1.7 điểm, chỉ 3/9).
- Concept F1 nhỉnh hơn (+0.008, 6/9).

Ghi chú: 3 seed cũ là seed đã dùng để chọn vòng 7 nên lạc quan; 6 seed mới vẫn cho cùng chiều về concept và can thiệp. Riêng F1, trên 6 seed mới vòng 7 kém gốc đúng 0.010.
