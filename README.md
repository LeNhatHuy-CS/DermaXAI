# DermaXAI: Explainable AI for Skin Lesion Classification

Mã nguồn phần Derm7pt 5 lớp (BCC, NEV, MEL, MISC, SK) của khoá luận: so sánh bốn mô hình phân loại tổn thương da có và
không có giải thích, mỗi mô hình train theo đúng công thức trong code công bố của tác giả.

| Mô hình | Công thức theo | Code |
|---|---|---|
| Black-box | Koh et al. 2020, [yewsiang/ConceptBottleneck](https://github.com/yewsiang/ConceptBottleneck) `d6353f2`, README "4b. Standard, No Bottleneck" | `derm7pt_dx5/dx5/models/blackbox.py`, `trainers/blackbox.py` |
| Joint CBM | Koh et al. 2020, cùng repo, README "3. Joint" (λ = 0.01) | `derm7pt_dx5/dx5/models/cbm.py`, `trainers/cbm.py` |
| ECBM | Xu et al. 2024, [xmed-lab/ECBM](https://github.com/xmed-lab/ECBM) `d38c43a` | `derm7pt_dx5/dx5/models/ecbm.py`, `trainers/ecbm.py` |
| GA-ECBM | [GA-ECBM](https://github.com/LeNhatHuy-CS/GA-ECBM): E_global là bảng cộng tính, hậu nghiệm đóng, cổng w(k) | `derm7pt_dx5/dx5/models/ga_ecbm.py`, `trainers/ga_ecbm.py` |

<a id="derm7pt-five-classes"></a>

## Derm7pt 5 lớp (DX5)

Thư mục [`derm7pt_dx5/`](derm7pt_dx5) so sánh Black-box, Joint CBM, ECBM và GA-ECBM trên Derm7pt 5 lớp
(BCC, NEV, MEL, MISC, SK) với sáu cấu hình backbone. Code chạy trên máy là gói `dx5/` tách module (dữ liệu, backbone,
mô hình, công thức train, chỉ số); mỗi mô hình còn có một notebook Kaggle tự chứa là bản đã chạy ra các số dưới đây.
Train trên máy (mặc định CUDA, không có thì MPS, không có nữa thì CPU):

```bash
python derm7pt_dx5/train.py --model ga_ecbm --backbone efficientnet_b3 --init isic --image-size 512
bash derm7pt_dx5/scripts/train_all.sh          # đủ 6 cấu hình x 4 mô hình x 3 seed
```

Cách chuẩn bị dữ liệu, cấu hình, train, suy luận và can thiệp nằm trong [README của thư mục](derm7pt_dx5/README.md).

**Macro F1 / ROC-AUC (macro one-vs-rest) trên validation** (203 ca; mean ± SD mẫu qua seed 42, 123, 2026). Mọi lượt
train 100 epoch và lấy epoch đầu tiên có Macro F1 cao nhất trên chính tập validation 203 ca này. Bảng chỉ có số validation.

| Backbone · khởi tạo · pixel | Black-box | Joint CBM | ECBM | GA-ECBM |
|---|---:|---:|---:|---:|
| EfficientNet-B0 · ImageNet · 299 | 0.525 ± 0.057 / 0.861 ± 0.020 | 0.331 ± 0.031 / 0.826 ± 0.004 | 0.612 ± 0.072 / 0.861 ± 0.025 | 0.625 ± 0.025 / 0.889 ± 0.026 |
| EfficientNet-B3 · ImageNet · 299 | 0.494 ± 0.026 / 0.841 ± 0.017 | 0.286 ± 0.040 / 0.786 ± 0.032 | 0.660 ± 0.013 / 0.844 ± 0.010 | 0.668 ± 0.011 / 0.907 ± 0.008 |
| ResNet-50 · ImageNet · 299 | 0.458 ± 0.047 / 0.833 ± 0.017 | 0.296 ± 0.029 / 0.723 ± 0.024 | 0.588 ± 0.013 / 0.807 ± 0.011 | 0.562 ± 0.042 / 0.875 ± 0.023 |
| ViT-B/16 · ImageNet · 299 | 0.540 ± 0.070 / 0.870 ± 0.019 | 0.382 ± 0.050 / 0.823 ± 0.030 | 0.656 ± 0.027 / 0.846 ± 0.024 | 0.658 ± 0.012 / 0.879 ± 0.007 |
| EfficientNet-B3 · ISIC 2019 · 299 | 0.745 ± 0.006 / 0.927 ± 0.005 | 0.722 ± 0.024 / 0.910 ± 0.005 | 0.739 ± 0.011 / 0.878 ± 0.014 | 0.752 ± 0.024 / 0.908 ± 0.017 |
| EfficientNet-B3 · ISIC 2019 · 512 | 0.756 ± 0.030 / 0.927 ± 0.005 | 0.602 ± 0.003 / 0.897 ± 0.010 | 0.759 ± 0.014 / 0.910 ± 0.008 | 0.768 ± 0.001 / 0.935 ± 0.014 |

GA-ECBM với EfficientNet-B3 / ISIC 2019 ở 512 pixel có Macro F1 và ROC-AUC validation trung bình cao nhất trong so sánh này.
Kết quả can thiệp concept (concept F1, giúp / gây hại, đường accuracy) của cả sáu cấu hình nằm trong
[README DX5](derm7pt_dx5/README.md#concept-intervention); số tổng hợp từng seed ở
[`results/derm7pt_dx5/validation_runs.json`](results/derm7pt_dx5/validation_runs.json).

## Cài đặt và kiểm tra

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r derm7pt_dx5/requirements.txt
python -m unittest discover -s derm7pt_dx5/tests -t derm7pt_dx5      # không cần dữ liệu, không cần GPU
```

Tải Derm7pt từ [derm.cs.sfu.ca](http://derm.cs.sfu.ca/) và đặt `release_v0/` (gồm `images/` và `meta/`) vào `Derm7pt/`
ở gốc repo. Code train và chấm validation không đọc tập test.

## Cấu trúc thư mục

```text
derm7pt_dx5/       Derm7pt 5 lớp: gói dx5/ (data, backbones, models, trainers, metrics), train.py, evaluate.py,
                   report.py, notebook Kaggle, tests/ (xem README trong thư mục)
results/           số tổng hợp validation (derm7pt_dx5/validation_runs.json)
figures/           hình can thiệp concept
Derm7pt/           dữ liệu gốc tải riêng, không đưa lên Git
```

Phần không còn dùng đã bỏ khỏi repo và vẫn xem được trong lịch sử Git ở commit `2174ca3`: `derm7pt_binary/` (bài toán
melanoma / không melanoma, EfficientNet-B0) và `archive/derm7pt_dx5_experiments_2026-12/` (các thí nghiệm không giữ).

## Giấy phép dữ liệu

Derm7pt được phát hành theo CC BY-NC-ND 4.0. Repo không chứa ảnh Derm7pt và không phân phối lại ảnh.
