"""Số liệu khoá luận cho trang tổng hợp (Phụ lục A của đặc tả: chương Derm7pt, tập test 395 ca, trung bình 5 seed)."""

SOURCE = "Chương Derm7pt của khoá luận, tập test 395 ca, trung bình 5 seed."

MAIN = [  # A.1 chẩn đoán khi chưa sửa khái niệm: (giá trị, độ lệch chuẩn)
    {"model": "blackbox", "accuracy": [0.812, 0.014], "f1_macro": [0.745, 0.016], "roc_auc": [0.947, 0.004],
     "concept_accuracy": None, "concept_f1": None},
    {"model": "cbm", "accuracy": [0.756, 0.012], "f1_macro": [0.590, 0.010], "roc_auc": [0.926, 0.004],
     "concept_accuracy": [0.547, 0.023], "concept_f1": [0.292, 0.027]},
    {"model": "ecbm", "accuracy": [0.795, 0.013], "f1_macro": [0.728, 0.016], "roc_auc": [0.932, 0.008],
     "concept_accuracy": [0.710, 0.016], "concept_f1": [0.416, 0.039]},
    {"model": "ga_ecbm", "accuracy": [0.796, 0.015], "f1_macro": [0.727, 0.017], "roc_auc": [0.946, 0.005],
     "concept_accuracy": [0.701, 0.006], "concept_f1": [0.438, 0.012]},
]

INTERVENTION = [  # A.2 sửa khái niệm về đúng, trung bình k = 1–3 (% trên toàn bộ ca test)
    {"model": "cbm", "accuracy_1_3": [0.690, 0.004], "help": [3.6, 0.7], "harm": [10.2, 1.3],
     "delta": [-6.5, 1.2], "accuracy_7": [0.565, 0.020]},
    {"model": "ecbm", "accuracy_1_3": [0.495, 0.058], "help": [4.5, 0.4], "harm": [34.5, 6.2],
     "delta": [-30.0, 6.3], "accuracy_7": [0.537, 0.013]},
    {"model": "ga_ecbm", "accuracy_1_3": [0.800, 0.014], "help": [2.5, 0.8], "harm": [2.1, 0.9],
     "delta": [0.4, 0.6], "accuracy_7": [0.793, 0.022]},
]

BY_K = {  # A.3 theo số nhóm được sửa k
    "k": [0, 1, 2, 3, 4, 5, 6, 7],
    "accuracy": {"cbm": [0.756, 0.725, 0.690, 0.657, 0.627, 0.601, 0.580, 0.565],
                 "ecbm": [0.795, 0.490, 0.495, 0.502, 0.509, 0.517, 0.525, 0.537],
                 "ga_ecbm": [0.796, 0.799, 0.800, 0.803, 0.804, 0.804, 0.799, 0.793]},
    "harm": {"cbm": [None, 6.0, 10.3, 14.1, 17.4, 20.2, 22.5, 24.1],
             "ecbm": [None, 34.3, 34.5, 34.6, 34.7, 34.8, 34.8, 34.5],
             "ga_ecbm": [None, 1.3, 2.1, 2.8, 3.8, 4.9, 6.3, 7.9]},
}

READING = ("Khi chưa sửa khái niệm, mô hình Black-box có Macro F1 cao nhất (0.745); GA-ECBM đạt 0.727 và ROC-AUC "
           "0.946, gần bằng. Ưu điểm của GA-ECBM là giải thích được từng quyết định và cho phép bác sĩ sửa khái niệm "
           "an toàn: khi sửa 1–3 khái niệm về đúng, chỉ 2.1% tổng số ca test bị đổi từ đúng thành sai, so với 34.5% "
           "ở ECBM và 10.2% ở CBM. Việc sửa khái niệm không làm GA-ECBM chẩn đoán chính xác hơn đáng kể (+0.4 điểm).")

LIMITATIONS = [
    "Chỉ được train trên ảnh soi da của Derm7pt (413 ca train), 5 lớp; ảnh khác loại có thể cho kết quả sai.",
    "Không có lớp \"không phải tổn thương da\"; ảnh bất kỳ vẫn được xếp vào một trong 5 lớp.",
    "Lớp hiếm (BCC, SK) có ít ca, độ tin cậy thấp hơn.",
    "Sửa 1–3 nhóm khái niệm với GA-ECBM chỉ tăng độ chính xác rất ít (+0.4 ± 0.6 điểm, tập test). Sửa càng nhiều nhóm "
    "thì tỉ lệ ca đổi từ đúng thành sai càng tăng: 1.3% khi sửa 1 nhóm, 7.9% khi sửa cả 7 nhóm.",
    "Web dùng một seed (42), nên kết quả trên từng ca có thể khác trung bình 5 seed trong khoá luận.",
]

MODELS = {
    "ga_ecbm": {"name": "GA-ECBM", "role": "Mô hình chính của khoá luận", "has_concepts": True,
                "intervention": "Có, tính chính xác dạng đóng"},
    "ecbm": {"name": "ECBM", "role": "Mô hình gốc (Xu và cộng sự, 2024)", "has_concepts": True,
             "intervention": "Có, tối ưu gradient, vòng hai bỏ ảnh"},
    "cbm": {"name": "Joint CBM", "role": "Mô hình nút thắt khái niệm cổ điển (Koh và cộng sự, 2020)",
            "has_concepts": True, "intervention": "Có, thay logit bằng phân vị"},
    "blackbox": {"name": "Black-box", "role": "Mạng phân loại thường, mốc so sánh", "has_concepts": False,
                 "intervention": "Không"},
}
