# Derm7pt 5 lớp: thứ tự chạy bằng notebook tự chứa (ghi trước khi train)

Ghi ngày 26/11/2026, trước khi chạy bất kỳ lượt nào dưới đây.

- Chỉ dùng validation (203 ảnh), không chấm test.
- Mọi lượt train trên Kaggle T4, `ACCUMULATE = 8`, 100 epoch, seed 42 / 123 / 2026.

## Notebook

`derm7pt_dx5_{blackbox,cbm,ecbm,ga_ecbm}.ipynb` trong thư mục này. Mỗi notebook tự chứa toàn bộ code, không giải nén code từ repo.

Đã kiểm tra trên máy, chạy CPU, so với runner cũ (`b3_512/`, `b0_299r/`, ...):

- **Chấm điểm:** chấm cùng checkpoint B3-ISIC 512 seed 42 của Kaggle bằng code cũ và bằng notebook. Ở cả 4 mô hình, không có giá trị nào khác nhau (2.302–13.449 giá trị mỗi mô hình), và trùng số của lượt Kaggle.
- **Train:** B0 299, 2 epoch × 2 batch, cùng seed. Trọng số và lịch sử loss trùng từng bit ở cả 4 mô hình.
- **Dựng mô hình:** ResNet50, B3 ImageNet, B3-ISIC dựng ra có trọng số khởi tạo trùng code cũ.

Nhờ vậy, kết quả cũ trên Kaggle (cùng code, cùng cấu hình) so được trực tiếp với kết quả mới. Không cần train lại.

## Thứ tự (yêu cầu của user ngày 26/11)

1. Cải tiến #1 của GA-ECBM (`STOP_GRADIENT = True`, tách gradient của ba loss thêm), ảnh 299r, khởi tạo ImageNet.
   Chạy B0 → B3 → ResNet50, lượt nhanh lên trước.
2. Chọn backbone thắng, rồi fine-tune ISIC 2019 cho backbone đó. B3 đã có checkpoint ISIC, sha256 `b4bc11a3…`.
3. Train 4 mô hình trên backbone thắng, khởi tạo ISIC, ảnh 299r. Thêm GA-ECBM cải tiến nếu bước 1 đạt.
4. Nâng lên 512×512.
5. Sau cùng mới làm ViT.

Hai lượt đã chạy từ trước, bằng code cũ đã kiểm trùng:

- GA-ECBM tách gradient, B3-ISIC 512: chấm theo `b3_512/plan_ga_ecbm_sg.md`.
- ViT 299r: chỉ để tham khảo.

## Bước 1: tiêu chí ĐẠT cho từng backbone

Tính trên trung bình 3 seed. Mốc lấy từ kết quả Kaggle đã có, cùng backbone, cùng ảnh 299r, cùng acc8.

Phải thoả **đủ cả 5**:

1. Macro F1 ≥ Macro F1 của ECBM (suy luận chính thức).
2. ROC-AUC ≥ AUC lớn hơn trong hai cách đọc của ECBM: suy luận chính thức, hoặc riêng E_class.
3. Gây hại khi sửa 1–3 nhóm ≤ 2.0%.
4. Accuracy khi sửa 1–3 nhóm ≥ accuracy của GA-ECBM gốc − 0.02.
5. Concept Macro F1 ≥ concept Macro F1 của GA-ECBM gốc.

| Backbone | 1. F1 ≥ | 2. AUC ≥ | 3. Gây hại ≤ | 4. Acc sửa 1–3 ≥ | 5. Concept F1 ≥ |
|---|---|---|---|---|---|
| B0 | 0.5430 | 0.8860 | 2.0% | 0.6781 | 0.4281 |
| B3 | 0.6307 | 0.9005 | 2.0% | 0.6891 | 0.4392 |
| ResNet50 | 0.4721 | 0.8124 | 2.0% | 0.6740 | 0.4214 |

Các mốc lấy từ những số sau.

| Backbone | ECBM F1 | ECBM AUC (chính thức / E_class) | GA gốc: acc sửa 1–3 | GA gốc: concept F1 |
|---|---|---|---|---|
| B0 | 0.5430 | 0.8249 / 0.8860 | 0.6981 | 0.4281 |
| B3 | 0.6307 | 0.8222 / 0.9005 | 0.7091 | 0.4392 |
| ResNet50 | 0.4721 | 0.8085 / 0.8124 | 0.6940 | 0.4214 |

**Kết luận bước 1:**

- Giữ cải tiến #1 cho các bước sau nếu nó ĐẠT ở ít nhất 2/3 backbone.
- Nếu không, dùng GA-ECBM gốc và thử cải tiến #2 đã chốt trong `b3_512/plan_ga_ecbm_sg.md`: trọng số ba loss thêm 0.5, không tách gradient. #2 chạy theo cùng thứ tự B0 → B3 → ResNet50, chấm bằng cùng 5 tiêu chí. Tối đa 2 biến thể.
- Kết quả B3-ISIC 512 báo riêng theo plan của nó. Nếu hai kết luận khác nhau thì ghi thẳng.

## Bước 2: chọn backbone thắng

- Dùng GA-ECBM: bản mang sang từ bước 1, ảnh 299r, khởi tạo ImageNet, trung bình 3 seed.
- Backbone có cả Macro F1 và ROC-AUC cao hơn thì thắng.
- Nếu hai chỉ số chia nhau, backbone có tổng F1 + AUC lớn hơn thì thắng.
- Nếu tổng chênh dưới 0.01 thì coi là hoà, chọn bằng concept Macro F1.
- ECBM, Black-box và CBM được báo kèm, không dùng để chọn.

## Bước 3–5

- **Bước 3:** dùng 4 notebook với `INIT = "isic"`. Nếu backbone thắng không phải B3, trước hết phải fine-tune backbone đó trên ISIC 2019, cùng công thức đã dùng cho B3.
- **Bước 4:** `IMAGE_SIZE = 512`. Với B3-ISIC đã có kết quả Kaggle của 4 mô hình, cùng code, nên chỉ chạy các biến thể còn thiếu.
- **Bước 5 (ViT):** công thức SGD 0.01 hiện tại làm ViT phân kỳ (xem `memory/backbone-comparison`). Cách sửa tối thiểu sẽ được ghi ra trước khi chạy.

---

## Kết quả bước 1 (ghi sau khi chấm, 26/11)

### Cải tiến #1: tách gradient

Mỗi ô ghi `giá trị / mốc`, kèm ✓ (đạt) hoặc ✗ (không đạt).

| Backbone | Macro F1 | ROC-AUC | Gây hại 1–3 | Acc sửa 1–3 | Concept F1 | Kết luận |
|---|---|---|---|---|---|---|
| B0 | 0.5494 / 0.5430 ✓ | 0.8956 / 0.8860 ✓ | 1.40% ✓ | 0.7367 / 0.6781 ✓ | 0.4374 / 0.4281 ✓ | **ĐẠT** |
| B3 | 0.5496 / 0.6307 ✗ | 0.8976 / 0.9005 ✗ | 1.63% ✓ | 0.6997 / 0.6891 ✓ | 0.4531 / 0.4392 ✓ | **KHÔNG ĐẠT** (3/5) |
| ResNet50 | 0.4762 / 0.4721 ✓ | 0.8643 / 0.8124 ✓ | 1.49% ✓ | 0.6761 / 0.6740 ✓ | 0.4175 / 0.4214 ✗ | **KHÔNG ĐẠT** (4/5) |
| B3-ISIC 512 (plan riêng) | 0.7246 / 0.7136 ✓ | 0.9315 / 0.9425 ✗ | 1.85% ✓ | 0.7482 / 0.72 ✓ | 0.4629 / 0.4700 ✗ | **KHÔNG ĐẠT** (3/5) |

**Kết luận:** cải tiến #1 chỉ ĐẠT ở 1/3 backbone, nên không mang sang các bước sau.

- So với ECBM, Macro F1 chênh từ −0.081 đến +0.011 và không có ý nghĩa thống kê ở backbone nào.
- So với GA-ECBM gốc, Macro F1 thay đổi không nhất quán giữa các backbone (B0 +0.068, B3 −0.006, ResNet50 −0.031, B3-ISIC 512 +0.044).

Theo quy tắc ở trên, chạy cải tiến #2 với `EXTRA_LOSS_WEIGHT = 0.5`, không tách gradient, theo thứ tự B0 → B3 → ResNet50, chấm bằng cùng 5 tiêu chí.

- Ở trọng số = 1, notebook đã kiểm lại là vẫn trùng bit với code cũ.
- Tài khoản Kaggle 1 hết quota GPU tuần lúc 03:54. Mọi lượt tiếp theo chạy trên tài khoản 2.

### Cải tiến #2: `EXTRA_LOSS_WEIGHT = 0.5`

Mỗi ô ghi `giá trị / mốc`, kèm ✓ (đạt) hoặc ✗ (không đạt).

| Backbone | Macro F1 | ROC-AUC | Gây hại 1–3 | Acc sửa 1–3 | Concept F1 | Kết luận |
|---|---|---|---|---|---|---|
| B0 | 0.5617 / 0.5430 ✓ | 0.8804 / 0.8860 ✗ | 1.32% ✓ | 0.7257 / 0.6781 ✓ | 0.4305 / 0.4281 ✓ | **KHÔNG ĐẠT** (4/5) |
| B3 | 0.5563 / 0.6307 ✗ | 0.9043 / 0.9005 ✓ | 1.26% ✓ | 0.7101 / 0.6891 ✓ | 0.4420 / 0.4392 ✓ | **KHÔNG ĐẠT** (4/5) |
| ResNet50 | 0.5302 / 0.4721 ✓ | 0.8587 / 0.8124 ✓ | 2.47% ✗ | 0.6755 / 0.6740 ✓ | 0.4064 / 0.4214 ✗ | **KHÔNG ĐẠT** (3/5) |

**Kết luận bước 1:**

- Cải tiến #2 đã KHÔNG ĐẠT ở 2/3 backbone, nên không thể đạt mức 2/3 dù ResNet50 cho kết quả nào.
- Đã dùng hết 2 biến thể cho phép, nên dừng cải tiến ở đây.
- Các bước sau dùng **GA-ECBM gốc**.

## Bước 2: backbone thắng là B3 (chốt 26/11, 04:45)

So bằng GA-ECBM gốc, ảnh 299r, khởi tạo ImageNet, trung bình 3 seed:

| Backbone | Macro F1 | ROC-AUC | Concept F1 |
|---|---|---|---|
| B0 | 0.4810 | 0.8584 | 0.4281 |
| **B3** | **0.5559** | **0.9082** | **0.4392** |
| ResNet50 | 0.5067 | 0.8477 | 0.4214 |

B3 cao hơn cả Macro F1 lẫn ROC-AUC so với hai backbone kia, nên B3 thắng theo luật thứ nhất.

Báo kèm, không dùng để chọn:

- ECBM: Macro F1 / AUC của B0 0.543 / 0.825, B3 0.631 / 0.822, ResNet50 0.472 / 0.809.
- Black-box: B0 0.499 / 0.856, B3 0.482 / 0.840, ResNet50 0.432 / 0.832.

B3 đã có checkpoint ISIC 2019, sha256 `b4bc11a3…`, nên bỏ qua bước fine-tune ISIC.

## Bước 3: B3-ISIC, ảnh 299r, 4 mô hình

- Chạy Black-box, CBM, ECBM và GA-ECBM gốc bằng 4 notebook với `INIT = "isic"`, `IMAGE_SIZE = 299`.
- Dùng 3 seed 42 / 123 / 2026 và chỉ chấm validation.
- Đẩy lượt nhanh lên trước.

### Kết quả bước 3 (xong 26/11, 06:58)

Chạy trên Kaggle T4, tài khoản 2. Validation 203 ảnh, trung bình 3 seed. Checkpoint ISIC đã kiểm sha256 trong từng `validation.json`.

| Mô hình | Macro F1 | ROC-AUC | MEL AUC | Concept F1 | Acc sửa 1–3 | Gây hại 1–3 |
|---|---|---|---|---|---|---|
| Black-box | **0.731** | **0.931** | **0.872** | – | – | – |
| CBM | 0.711 | 0.909 | 0.838 | 0.301 | 0.634 | 14.4% |
| ECBM | 0.694 | 0.880 | 0.861 | 0.414 | 0.538 | 27.0% |
| GA-ECBM | 0.649 | 0.920 | 0.860 | **0.472** | **0.752** | **1.1%** |

So với B3 ImageNet ở cùng ảnh 299r, khởi tạo ISIC làm Macro F1 tăng ở cả 4 mô hình:

| Mô hình | Macro F1 ImageNet | Macro F1 ISIC | Thay đổi |
|---|---|---|---|
| Black-box | 0.482 | 0.731 | +0.249 |
| CBM | 0.283 | 0.711 | +0.428 |
| ECBM | 0.631 | 0.694 | +0.063 |
| GA-ECBM | 0.556 | 0.649 | +0.093 |

## Bước 4: ảnh 512, B3-ISIC

- 4 mô hình đã có kết quả Kaggle chạy bằng code cũ. Code cũ đã kiểm trùng bit với notebook, nên không train lại.
- Chỉ còn thiếu cải tiến #2 ở 512. Theo `b3_512/plan_ga_ecbm_sg.md`, vì #1 KHÔNG ĐẠT nên phải thử #2.
- Lượt #2 đã đẩy lúc 06:59, chấm theo 5 tiêu chí của plan đó.

So sánh B3-ISIC 299r với 512 (các số 512 lấy từ kết quả có sẵn):

| Mô hình | Macro F1 299r | Macro F1 512 | ROC-AUC 299r | ROC-AUC 512 |
|---|---|---|---|---|
| Black-box | 0.731 | 0.751 | 0.931 | 0.928 |
| CBM | 0.711 | 0.582 | 0.909 | 0.885 |
| ECBM | 0.694 | 0.714 | 0.880 | 0.897 |
| GA-ECBM | 0.649 | 0.680 | 0.920 | 0.932 |

### Cải tiến #2 ở B3-ISIC 512 (xong 08:40), chấm theo `b3_512/plan_ga_ecbm_sg.md`

| Macro F1 | ROC-AUC | Gây hại 1–3 | Acc sửa 1–3 | Concept F1 | Kết luận |
|---|---|---|---|---|---|
| 0.6953 / 0.7136 ✗ | 0.9321 / 0.9425 ✗ | 1.51% ✓ | 0.7503 / 0.72 ✓ | 0.4607 / 0.4700 ✗ | **KHÔNG ĐẠT** (2/5) |

**Kết luận chung về cải tiến:**

- Cả hai biến thể (#1 tách gradient, #2 trọng số 0.5) đều KHÔNG ĐẠT. Đã thử ở 3 backbone ảnh 299r và ở B3-ISIC 512.
- Đã hết số biến thể cho phép, nên dừng ở đây.
- Kết quả cuối dùng GA-ECBM gốc.

## Bước 5: ViT-B/16

- Notebook nay có `BACKBONE = "vit_b16"`: timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`, nội suy position embedding cho ảnh 299.
  Riêng ViT có thêm warmup 30 bước và clip gradient 1.0, giống `vit_299r/common.py`.
- Đã kiểm trùng với runner `vit_299r/` ở cả 4 mô hình (1 epoch × 2 batch, CPU): trọng số và lịch sử loss trùng bit.
- Kết quả ViT 299r ImageNet đã có sẵn từ code cũ, chạy Kaggle T4 ngày 26/11, nên không train lại.

Macro F1 / ROC-AUC trên validation, trung bình 3 seed:

| Cấu hình | Black-box | CBM | ECBM | GA-ECBM |
|---|---|---|---|---|
| B0 299r ImageNet | 0.499 / 0.856 | 0.293 / 0.821 | 0.543 / 0.825 | 0.481 / 0.858 |
| B3 299r ImageNet | 0.482 / 0.840 | 0.283 / 0.770 | 0.631 / 0.822 | 0.556 / 0.908 |
| ResNet50 299r ImageNet | 0.432 / 0.832 | 0.275 / 0.717 | 0.472 / 0.809 | 0.507 / 0.848 |
| ViT-B/16 299r ImageNet¹ | 0.532 / 0.865 | 0.351 / 0.816 | 0.521 / 0.801 | 0.537 / 0.893 |
| B3 299r ISIC | 0.731 / 0.931 | 0.711 / 0.909 | 0.694 / 0.880 | 0.649 / 0.920 |
| B3 512 ISIC | 0.751 / 0.928 | 0.582 / 0.885 | 0.714 / 0.897 | 0.680 / 0.932 |

¹ ViT có thêm warmup và clip gradient. Không có hai thứ này ViT phân kỳ, còn các backbone khác thì không cần.

- So bằng GA-ECBM gốc theo luật bước 2, ViT (0.537 / 0.893) thua B3 (0.556 / 0.908) ở cả hai chỉ số.
- Vì vậy, chọn B3 vẫn đúng khi tính cả ViT.

## Bước 6 (26/11): chọn checkpoint theo Macro F1 validation cho cả 4 mô hình

**Lý do.** Trước đây mỗi mô hình chọn checkpoint theo mã gốc của tác giả:
- Black-box, CBM (mã Koh): epoch có accuracy validation cao nhất;
- ECBM, GA-ECBM (mã xmed-lab): epoch cuối (100).

Validation cũng là tập báo cáo, nên Black-box/CBM được ưu ái. Ở B3-ISIC 299r, accuracy ở epoch được chọn cao hơn epoch cuối:
- Black-box: +1.5 đến +3.0 điểm;
- CBM: 0 đến +1.5 điểm.

**Thay đổi** (user yêu cầu 26/11: "set lại checkpoint cho cả 4 model, chọn f1 tốt nhất"):
- Notebook có `CHECKPOINT_RULE = "best_f1"` (mặc định).
- Mỗi epoch chấm Macro F1 trên validation bằng đúng cách chẩn đoán của mô hình:
  - Black-box / CBM: argmax;
  - ECBM: suy luận gradient vòng 1;
  - GA-ECBM: posterior dạng đóng.
- Giữ epoch đầu tiên đạt Macro F1 cao nhất. Mọi thứ khác không đổi: lr, scheduler, loss, sampler, 100 epoch.
- Kết quả nằm trong các nhóm `*_bestf1_paper`.
- `CHECKPOINT_RULE = "author"` cho lại đúng quy tắc cũ.

**Báo cáo:**
- Bảng 6 cấu hình × 4 mô hình: Macro F1, AUC, concept F1, can thiệp.
- Kèm số ở epoch cuối, lấy từ lịch sử, để thấy việc chọn epoch thêm bao nhiêu.
- Không có tiêu chí ĐẠT / KHÔNG ĐẠT: đây là đổi giao thức, không phải cải tiến.

**Giới hạn:** validation vừa dùng để chọn epoch vừa dùng để báo cáo, nên mọi số đều lạc quan, như nhau cho cả 4 mô hình. Số không
lạc quan chỉ có trên test, và chấm test phải hỏi riêng.

**Thứ tự chạy** (nhanh trước, cấu hình chính trước): B3-ISIC 299r → B0 → B3 → R50 → ViT (299r ImageNet) → B3-ISIC 512.

### Kết quả B3-ISIC 299r (26/11 19:31, val, 3 seed, Kaggle T4)

Lịch sử train của cả 4 mô hình trùng với lần chạy cũ:
- Black-box: loss và accuracy val trùng ở cả 100 epoch;
- ECBM / GA-ECBM: F1 ở epoch cuối đúng bằng số cũ.

Vậy chênh lệch dưới đây chỉ do cách chọn checkpoint.

| Mô hình | Accuracy | Macro F1 | AUC | Concept F1 | Acc sửa 1–3 | Gây hại 1–3 | Epoch chọn |
|---|---|---|---|---|---|---|---|
| Black-box | 0.757 | 0.745 | 0.927 | – | – | – | 83 / 83 / 49 |
| CBM | 0.736 | 0.722 | 0.910 | 0.304 | 0.634 | 13.7% | 93 / 96 / 63 |
| ECBM | 0.737 | 0.739 | 0.878 | 0.283 | 0.296 | 49.3% | 30 / 35 / 41 |
| GA-ECBM | **0.764** | **0.752** | 0.908 | **0.434** | **0.769** | **1.7%** | 66 / 41 / 40 |

GA-ECBM − ECBM, từng seed (42 / 123 / 2026), kèm p của t ghép cặp:

| Chỉ số | Từng seed | p |
|---|---|---|
| Accuracy | +0.059 / +0.005 / +0.015 | 0.26 |
| Macro F1 | +0.031 / +0.014 / −0.007 | 0.38 |
| AUC | +0.018 / +0.010 / +0.061 | 0.20 |
| Concept F1 | +0.151 trung bình | 0.05 |
| Gây hại 1–3 | −47.7 điểm trung bình | 0.02 |

**Đọc kết quả:**
- Theo quy tắc mới, GA-ECBM có accuracy và Macro F1 cao nhất trong 4 mô hình. Với 3 seed, phần chẩn đoán hơn ECBM nhưng không có ý nghĩa thống kê.
- ECBM đạt F1 tốt nhất sớm (epoch 30–41), lúc phần concept / E_global của nó chưa hội tụ. Ở các epoch đó concept F1 và can thiệp
  của ECBM rất kém: gây hại 49%, so với 23–35% ở epoch cuối.
- Vì vậy, khoảng cách concept / can thiệp ở bảng này phóng to lợi thế của GA-ECBM so với lúc so ở epoch cuối.

### Kết quả đủ 6 cấu hình (27/11 04:50, val, 3 seed, Kaggle T4)

Chạy trên 2 tài khoản: các cấu hình ImageNet ở `huylenhathehe` (có tràn sang `khnhdngtrnquc`), B3-ISIC 512 ở `khnhdngtrnquc`. Trung bình 3 seed (42 / 123 / 2026).

**Macro F1**

| Cấu hình (trọng số khởi tạo) | Black-box | CBM | ECBM | GA-ECBM |
|---|---|---|---|---|
| B3-ISIC 299r | 0.745 | 0.722 | 0.739 | **0.752** |
| B3-ISIC 512 | 0.756 | 0.602 | 0.759 | **0.768** |
| B0-ImageNet 299r | 0.525 | 0.331 | 0.612 | **0.625** |
| B3-ImageNet 299r | 0.494 | 0.286 | 0.660 | **0.668** |
| R50-ImageNet 299r | 0.458 | 0.296 | **0.588** | 0.562 |
| ViT-ImageNet 299r | 0.540 | 0.382 | 0.656 | **0.658** |

**ROC-AUC**

| Cấu hình (trọng số khởi tạo) | Black-box | CBM | ECBM | GA-ECBM |
|---|---|---|---|---|
| B3-ISIC 299r | **0.927** | 0.910 | 0.878 | 0.908 |
| B3-ISIC 512 | 0.927 | 0.897 | 0.910 | **0.935** |
| B0-ImageNet 299r | 0.861 | 0.826 | 0.861 | **0.889** |
| B3-ImageNet 299r | 0.841 | 0.786 | 0.844 | **0.907** |
| R50-ImageNet 299r | 0.833 | 0.723 | 0.807 | **0.875** |
| ViT-ImageNet 299r | 0.870 | 0.823 | 0.846 | **0.879** |

**Can thiệp concept: accuracy khi sửa 1–3 nhóm, kèm tỉ lệ gây hại 1–3**

| Cấu hình | CBM | ECBM | GA-ECBM |
|---|---|---|---|
| B3-ISIC 299r | 0.634 (13.7%) | 0.296 (49.3%) | **0.769 (1.7%)** |
| B3-ISIC 512 | 0.605 (11.5%) | 0.486 (32.8%) | **0.776 (2.2%)** |
| B0-ImageNet 299r | 0.558 (6.2%) | 0.447 (33.4%) | **0.716 (3.3%)** |
| B3-ImageNet 299r | 0.527 (6.2%) | 0.386 (39.5%) | **0.745 (1.8%)** |
| R50-ImageNet 299r | 0.528 (9.1%) | 0.420 (31.9%) | **0.694 (2.2%)** |
| ViT-ImageNet 299r | 0.583 (8.2%) | 0.345 (42.9%) | **0.708 (0.8%)** |

**GA-ECBM − ECBM, ghép cặp theo seed (p của t ghép cặp, số seed GA hơn)**

| Cấu hình | Macro F1 | AUC | Acc sửa 1–3 |
|---|---|---|---|
| B3-ISIC 299r | +0.012 (0.38, 2/3) | +0.030 (0.20, 3/3) | +0.474 (0.03, 3/3) |
| B3-ISIC 512 | +0.010 (0.31, 3/3) | +0.024 (0.03, 3/3) | +0.290 (0.01, 3/3) |
| B0-ImageNet 299r | +0.013 (0.83, 2/3) | +0.028 (0.42, 2/3) | +0.269 (0.00, 3/3) |
| B3-ImageNet 299r | +0.009 (0.47, 2/3) | +0.063 (0.00, 3/3) | +0.359 (0.02, 3/3) |
| R50-ImageNet 299r | −0.025 (0.35, 1/3) | +0.068 (0.07, 3/3) | +0.274 (0.01, 3/3) |
| ViT-ImageNet 299r | +0.002 (0.90, 1/3) | +0.033 (0.16, 3/3) | +0.363 (0.06, 3/3) |

**Đọc kết quả:**
- **Macro F1:** GA-ECBM ngang ECBM. Chênh lệch nằm trong khoảng −0.025 đến +0.013, và không cấu hình nào có ý nghĩa thống kê.
- **AUC:** GA-ECBM cao hơn ECBM ở cả 6 cấu hình, trong đó 17/18 cặp seed nghiêng về GA. Chỉ B3-ISIC 512 và B3-ImageNet đạt p < 0.05.
- **Can thiệp:** GA-ECBM hơn hẳn ECBM ở mọi cấu hình. Tỉ lệ gây hại của GA là 0.8–3.3%, của ECBM là 32–49%.
- **So với Black-box:** khi khởi tạo bằng ISIC, chẩn đoán của GA-ECBM ngang Black-box. F1 hơn +0.006 / +0.013; AUC −0.020 / +0.007; p ≥ 0.24. Khi khởi tạo bằng ImageNet, Black-box kém hơn nhiều vì công thức Koh không cân lớp. Với lớp ít ảnh như SK, recall chỉ còn 0.03–0.23.
- **Số trên lạc quan:** vì val vừa dùng để chọn checkpoint vừa để báo cáo, mọi con số đều lạc quan. GA-ECBM được lợi nhiều nhất: F1 từ epoch cuối lên checkpoint đã chọn tăng +0.09 đến +0.14, trong khi ECBM chỉ tăng +0.03 đến +0.07.
- **Tái lập:**
  - Với B0, B3, R50 và hai cấu hình ISIC, ECBM và GA-ECBM ở epoch cuối trùng từng bit với lần chạy cũ.
  - ViT thì không tất định: loss lệch khoảng 1e-7 ngay ở epoch 1, đến epoch 6–10 thì lệch hơn 0.1%. Cùng một seed, F1 ở epoch cuối có thể chênh tới 0.07. Nguyên nhân là kernel attention trên GPU, không phải lỗi code. Vì vậy số của ViT có thêm nhiễu giữa các lần chạy.

### Kiểm độ lạc quan do chọn checkpoint trên val (27/11)

Số ở trên lấy tại epoch có Macro F1 val cao nhất, rồi báo cáo luôn trên chính val đó. Để ước lượng phần bị thổi lên, so với trung bình epoch 81–100. Trung bình này không chọn gì nên không bị thổi. Script ở scratchpad `selection_bias.py`.

| Cấu hình | F1 thổi lên: Black-box / ECBM / GA | GA − ECBM, không chọn (F1 · AUC) | GA − Black-box, không chọn (F1 · AUC) |
|---|---|---|---|
| B3-ISIC 512 | +0.037 / +0.048 / +0.084 | −0.027 (p 0.07) · +0.019 (3/3) | −0.034 (1/3) · −0.003 |
| B3-ISIC 299r | +0.027 / +0.055 / +0.090 | −0.023 · +0.041 (p 0.01, 3/3) | −0.056 (p 0.00, 0/3) · −0.009 |
| B3-ImageNet 299r | +0.059 / +0.059 / +0.085 | −0.017 · +0.078 (p 0.01, 3/3) | +0.148 (p 0.01) · +0.063 |
| ViT-ImageNet 299r | +0.023 / +0.088 / +0.101 | −0.011 · +0.061 (p 0.03, 3/3) | +0.040 · +0.010 |
| B0-ImageNet 299r | +0.052 / +0.092 / +0.127 | −0.022 · +0.056 (3/3) | +0.025 · +0.014 |
| R50-ImageNet 299r | +0.042 / +0.121 / +0.083 | +0.012 · +0.049 (3/3) | +0.063 · +0.003 |

**Đọc kết quả:**
- **Ai được thổi nhiều hơn:** F1 của GA và ECBM dao động mạnh giữa các epoch (SD 0.02–0.04), Black-box ổn định hơn (0.01–0.02). Vì vậy việc chọn epoch tốt nhất có lợi cho GA và ECBM nhiều hơn cho Black-box.
- **GA − ECBM về F1:** khi bỏ phần chọn checkpoint, GA thấp hơn ECBM một chút ở 5/6 cấu hình (−0.011 đến −0.027), không cấu hình nào có p < 0.05. Kết luận nên viết là "ngang hoặc thấp hơn chút", không viết "GA cao hơn".
- **GA − ECBM về AUC:** vẫn giữ được khi bỏ phần chọn checkpoint, 18/18 cặp seed nghiêng về GA.
- **GA − Black-box khi khởi tạo ISIC:** khi bỏ phần chọn checkpoint, GA thua Black-box về F1, ở B3-ISIC 299r thì thua cả 3 seed. Nhận định "GA ngang Black-box" chỉ đúng khi có bước chọn checkpoint.
- **Cần số test:** muốn biết checkpoint đã chọn đứng ở đâu thì phải chấm test.

### Chấm test (user đồng ý 27/11: "đồng ý chấm test"), chốt TRƯỚC khi chấm

- **Phạm vi:** cả 6 cấu hình × 4 mô hình × 3 seed = 72 checkpoint `best.pth` của các nhóm `_bestf1_paper`. Không train lại; checkpoint được nhận diện bằng sha256 đã ghi trong `validation.json`.
- **Cấu hình chính:** B3-ISIC 512, chọn theo val trước khi thấy số test. Không đổi sau khi có số test.
- **Báo cáo:** báo đủ cả 6 cấu hình, kể cả cấu hình ra xấu. Chấm xong không train lại, không chọn lại checkpoint, không đổi ngưỡng hay cách suy luận theo số test.
- **Cách chấm:** dùng cùng tiền xử lý, không TTA, cùng chỉ số như val (Accuracy, Macro F1, AUC, concept, can thiệp). Notebook chấm lại val trước, bắt buộc khớp `validation.json`, rồi mới chấm test.

### Kết quả TEST (28/11 00:01, 395 ảnh, 3 seed, Kaggle T4)

- **Phạm vi:** đủ 72 checkpoint. Notebook `derm7pt_dx5_test_<mô hình>.ipynb`, kernel `dermaxai-nb-test-*` trên acc2 / acc3.
- **Kiểm lại val:** chấm lại val của cả 72 checkpoint đều khớp tuyệt đối với `validation.json` (lệch xác suất 0).
- **Kết quả:** `notebooks/results/derm7pt_dx5/<nhóm>/seed*/test.json`. Bảng đầy đủ ở scratchpad `test_report.txt` (script `compare_test.py`).

**Macro F1 / AUC trên test (mean 3 seed), BB / CBM / ECBM / GA**

| Cấu hình | Macro F1 | AUC |
|---|---|---|
| **B3-ISIC 512 (chính)** | 0.741 / 0.590 / 0.721 / 0.739 | 0.948 / 0.925 / 0.928 / 0.948 |
| B3-ISIC 299r | 0.720 / 0.649 / 0.725 / 0.703 | 0.950 / 0.938 / 0.923 / 0.937 |
| B3-ImageNet 299r | 0.453 / 0.309 / 0.561 / 0.566 | 0.861 / 0.808 / 0.857 / 0.901 |
| B0-ImageNet 299r | 0.507 / 0.321 / 0.577 / 0.565 | 0.879 / 0.850 / 0.868 / 0.873 |
| R50-ImageNet 299r | 0.431 / 0.294 / 0.538 / 0.562 | 0.860 / 0.737 / 0.821 / 0.856 |
| ViT-ImageNet 299r | 0.462 / 0.395 / 0.587 / 0.574 | 0.871 / 0.843 / 0.823 / 0.869 |

**Can thiệp trên test:** accuracy chưa sửa → khi sửa 1–3 nhóm (gây hại 1–3)

| Cấu hình | CBM | ECBM | GA-ECBM |
|---|---|---|---|
| B3-ISIC 512 | 0.758 → 0.689 (10.1%) | 0.790 → 0.498 (33.6%) | 0.805 → **0.810 (1.8%)** |
| B3-ISIC 299r | 0.776 → 0.702 (10.5%) | 0.783 → 0.302 (52.9%) | 0.773 → **0.792 (1.6%)** |
| B3-ImageNet 299r | 0.617 → 0.583 (6.0%) | 0.704 → 0.395 (37.4%) | 0.728 → **0.742 (2.0%)** |
| B0-ImageNet 299r | 0.656 → 0.621 (6.1%) | 0.724 → 0.457 (33.6%) | 0.684 → **0.711 (3.1%)** |
| R50-ImageNet 299r | 0.585 → 0.545 (10.1%) | 0.674 → 0.410 (34.3%) | 0.694 → **0.714 (2.0%)** |
| ViT-ImageNet 299r | 0.672 → 0.640 (7.8%) | 0.741 → 0.330 (46.1%) | 0.710 → **0.716 (0.8%)** |

**GA-ECBM − ECBM, ghép cặp 3 seed trên test**
- **Macro F1:** ngang. Chênh từ −0.022 đến +0.024, không cấu hình nào có p < 0.05.
- **AUC:** cao hơn ở 6/6 cấu hình (+0.005 đến +0.046), 17/18 cặp seed nghiêng về GA.
  - p < 0.05 ở B3-ImageNet (0.04) và ViT (0.00).
  - B3-ISIC 512: +0.020, p 0.06.
- **Can thiệp (sửa 1–3 nhóm):** accuracy +0.25 đến +0.49, p ≤ 0.04 ở 5/6 cấu hình (ViT p 0.08). Gây hại −0.30 đến −0.51.

**GA-ECBM − Black-box**
- **Khởi tạo ISIC:** ngang. B3-ISIC 512: F1 −0.002, AUC −0.000. B3-ISIC 299r: F1 −0.017, AUC −0.013, p ≥ 0.24.
- **Khởi tạo ImageNet:** F1 hơn +0.06 đến +0.13 nhờ recall lớp hiếm. Recall SK của GA 0.21–0.35, của Black-box 0.04–0.14, vì Black-box theo công thức Koh không cân lớp. AUC ngang, trừ B3-ImageNet (+0.040).

**Đọc kết quả:**
- **Số test thấp hơn số val**, đúng như dự đoán vì val vừa chọn checkpoint vừa báo cáo.
  - Macro F1 giảm ở hầu hết các nhóm. Ví dụ GA 512: 0.768 → 0.739; GA B3-ImageNet: 0.668 → 0.566.
  - AUC giảm ít hơn F1: GA tăng ở hai cấu hình ISIC (512: 0.935 → 0.948) và giảm 0.006–0.019 ở ImageNet.
- **Ước lượng "không chọn checkpoint" trên val** từng gợi ý GA thua Black-box khi khởi tạo ISIC. Trên test thì ở cấu hình chính hai mô hình ngang nhau.
- **Kết luận đứng vững trên test:**
  - GA-ECBM chẩn đoán ngang ECBM và Black-box (ISIC) về Macro F1;
  - AUC của GA không thấp hơn ECBM ở cấu hình nào;
  - can thiệp concept an toàn, gây hại ≤ 3.1%.
- **Giới hạn cần ghi rõ:**
  - So với chính nó lúc chưa sửa, can thiệp của GA chỉ tăng nhẹ: +0.005 đến +0.027 khi sửa 1–3 nhóm, tối đa +0.057 khi sửa cả 7 (B3-ISIC 512 sửa cả 7 thì không tăng). Lợi thế so với ECBM / CBM chủ yếu vì hai mô hình đó **tệ đi** khi sửa concept.
  - Concept F1 của GA không hơn ECBM ở mọi cấu hình. Hơn ở 4/6 cấu hình (rõ nhất B3-ISIC 299r +0.137; B3-ISIC 512 chỉ +0.012), thấp hơn chút ở B0 và ViT.
