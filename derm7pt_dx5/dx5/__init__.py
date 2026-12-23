# dx5: Derm7pt 5 lớp (BCC, NEV, MEL, MISC, SK) với 4 mô hình Black-box, Joint CBM, ECBM và GA-ECBM.
#
# Gói này tách module từ 4 runner một-file trước đây (cùng code với notebook Kaggle trong ../notebooks/). Mục tiêu:
# train và chấm validation trên một máy có GPU CUDA (không có CUDA thì MPS, không có nữa thì CPU).
#
# Cấu trúc:
#     schema.py      hằng số của bộ dữ liệu: 5 lớp, 7 nhóm concept (28 trạng thái), sha256 file meta
#     config.py      RunConfig: mọi tuỳ chọn của một lượt chạy, tên nhóm kết quả, thư mục từng seed
#     runtime.py     chọn thiết bị, đặt seed, giữ nguyên RNG, lưu checkpoint và kết quả
#     data.py        đọc Derm7pt release_v0, kiểm sha256, Dataset, tiền xử lý ảnh, DataLoader
#     backbones.py   EfficientNet-B0/B3, ResNet-50, ViT-B/16, nạp trọng số EfficientNet-B3 ISIC 2019
#     metrics.py     chỉ số chẩn đoán, chỉ số concept, can thiệp concept (mọi tập con của 7 nhóm)
#     models/        các nn.Module: StandardModel, JointCBM, ECBM (kèm suy luận gradient), GAECBM
#     trainers/      công thức train và chấm validation của từng mô hình
#     summary.py     bảng tóm tắt mean ± SD qua các seed
#
# Tập test không được đọc ở bất cứ đâu trong gói này.
import os

# Đặt trước khi torch tạo CUDA context: cuBLAS chạy tất định (cần cho torch.use_deterministic_algorithms).
# Với MPS (Apple), op nào MPS chưa hỗ trợ thì chạy trên CPU thay vì báo lỗi.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
