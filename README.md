# DermaXAI: Explainable AI for Skin Lesion Classification

Mã nguồn so sánh bốn mô hình phân loại melanoma / không melanoma có và không có giải thích trên Derm7pt. Mỗi mô hình
được train theo đúng công thức trong code công bố của tác giả. Cả bốn dùng chung backbone **EfficientNet-B0** (ImageNet),
**100 epoch** và **3 seed** (42, 123, 2026).

| Mô hình | Công thức theo | Runner |
|---|---|---|
| Black-box | Koh et al. 2020, [yewsiang/ConceptBottleneck](https://github.com/yewsiang/ConceptBottleneck) `d6353f2`, README "4b. Standard, No Bottleneck" | `experiments/run_blackbox_efficientnet_b0_paper.py` |
| CBM (Joint) | Koh et al. 2020, cùng repo, README "3. Joint" (λ = 0.01) | `experiments/run_cbm_efficientnet_b0_paper.py` |
| ECBM | Xu et al. 2024, [xmed-lab/ECBM](https://github.com/xmed-lab/ECBM) `d38c43a` | `experiments/run_ecbm_efficientnet_b0_paper.py` |
| GA-ECBM | [GA-ECBM](https://github.com/LeNhatHuy219/GA-ECBM), gắn vào công thức xmed-lab như bản CUB | `experiments/run_ga_ecbm_efficientnet_b0_paper.py` |

Phần docstring đầu mỗi runner ghi chi tiết những gì giữ nguyên theo code gốc và những gì phải điều chỉnh cho Derm7pt.
Tóm tắt:

- **Black-box, CBM:** transform CUB 299, SGD (lr 0.01 / 1e-3), batch 64, chọn checkpoint theo accuracy validation.
  CBM dùng 28 trạng thái concept làm 28 thuộc tính nhị phân, loss có trọng số mất cân bằng như code gốc.
- **ECBM:** ba năng lượng E_class, E_concept, E_global (hidden 512); loss 3:1:1 với xáo trộn concept; SGD 0.01,
  ReduceLROnPlateau; checkpoint cuối. Suy luận gradient 1:1:0.01; can thiệp hai vòng 0:0:3 như code gốc.
- **GA-ECBM:** giữ nguyên công thức ECBM; E_global thay bằng bảng điểm cộng tính θ; nhánh ảnh nhân với cổng w(k) theo
  số nhóm concept đã xác minh (khởi tạo w(7) ≈ 0.24); thêm loss biên, loss can thiệp và loss đơn điệu. Posterior nhãn và
  concept tính chính xác dạng đóng, không cần tối ưu lặp.

## Kết quả trên validation

203 ca, 61 melanoma. Mean ± SD qua 3 seed. Accuracy, BAcc và Macro F1 tính ở quyết định argmax. **Chưa chấm test.**

| Mô hình | Acc | BAcc | Macro F1 | ROC-AUC | Concept acc % | Concept Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Black-box | 0.783 ± 0.009 | 0.724 ± 0.015 | 0.732 ± 0.013 | 0.806 ± 0.009 | — | — |
| CBM (Joint) | 0.767 ± 0.006 | 0.671 ± 0.016 | 0.685 ± 0.016 | 0.767 ± 0.008 | 57.2 ± 3.1 | 0.294 ± 0.024 |
| ECBM | 0.793 ± 0.025 | 0.743 ± 0.022 | 0.747 ± 0.017 | 0.787 ± 0.072 | 71.4 ± 1.1 | 0.437 ± 0.018 |
| GA-ECBM | 0.782 ± 0.025 | 0.743 ± 0.031 | 0.741 ± 0.030 | 0.839 ± 0.029 | 71.3 ± 0.3 | 0.452 ± 0.009 |

Can thiệp concept: sửa k trong 7 nhóm về nhãn thật, lấy trung bình trên mọi tổ hợp nhóm cùng kích thước.

| Mô hình | ROC-AUC, k = 1–3 | ROC-AUC, k = 7 | Macro F1, k = 1–3 | Macro F1, k = 7 |
|---|---:|---:|---:|---:|
| CBM (Joint) | 0.764 | 0.643 | 0.603 | 0.417 |
| ECBM | 0.732 | 0.873 | 0.738 | 0.841 |
| GA-ECBM | **0.867** | **0.938** | **0.770** | **0.848** |

Kết quả từng seed (chỉ số, đường can thiệp, lịch sử train, dự đoán từng ca) nằm trong
`results/derm7pt/<mô hình>_efficientnet_b0_paper/seed<S>_e100_acc4/validation.json`; log train ở `logs/`.

## Cài đặt và chạy

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Tải Derm7pt từ [derm.cs.sfu.ca](http://derm.cs.sfu.ca/) và đặt `release_v0/` (gồm `images/` và `meta/`) vào `Derm7pt/`.
`data/manifest.csv` dùng split chính thức (413 / 203 / 395 ca); melanoma là mọi chẩn đoán bắt đầu bằng "melanoma".

```bash
# Train và chấm validation một seed (--accumulate 4: chia batch 64 thành 4 lần 16 ảnh khi thiếu bộ nhớ GPU)
python experiments/run_ga_ecbm_efficientnet_b0_paper.py --seed 42 --accumulate 4

# Kiểm tra
python -m unittest discover -s tests -t .
```

Các runner không bao giờ đọc tập test. Mỗi lần chạy mất khoảng 30 phút một seed trên Apple M-series (MPS).

## Cấu trúc thư mục

```text
experiments/   4 runner và run_ecbm_original.py (hằng số và suy luận/can thiệp ECBM theo code gốc)
src/           dữ liệu, mô hình ECBM và GA-ECBM, metric, chọn ngưỡng, tiện ích chạy
tests/         kiểm tra loss, cộng dồn gradient, lịch learning rate, suy luận chính xác của GA-ECBM
data/          manifest.csv và label_mapping.json (không chứa ảnh)
results/       kết quả validation của 4 mô hình; checkpoint (*.pth) không đưa lên Git
Derm7pt/       dữ liệu gốc tải riêng, không đưa lên Git
```

## Giấy phép dữ liệu

Derm7pt được phát hành theo CC BY-NC-ND 4.0. Repo không chứa ảnh Derm7pt và không phân phối lại ảnh.
