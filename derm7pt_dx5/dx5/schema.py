"""Hằng số của Derm7pt 5 lớp: lớp chẩn đoán, nhóm concept của thang 7 điểm, sha256 của file meta.

Không phụ thuộc torch, nên dùng được cả trong test và script báo cáo.
"""

# 7 nhóm concept của thang 7 điểm và trạng thái của từng nhóm (thứ tự trong danh sách = chỉ số trạng thái).
# Tổng cộng 28 trạng thái.
CONCEPT_STATES = {
    "pigment_network": ["absent", "atypical", "typical"],
    "streaks": ["absent", "irregular", "regular"],
    "pigmentation": ["absent", "diffuse irregular", "diffuse regular", "localized irregular", "localized regular"],
    "regression_structures": ["absent", "blue areas", "combinations", "white areas"],
    "dots_and_globules": ["absent", "irregular", "regular"],
    "blue_whitish_veil": ["absent", "present"],
    "vascular_structures": ["absent", "arborizing", "comma", "dotted", "hairpin", "linear irregular",
                            "within regression", "wreath"],
}
CONCEPT_NAMES = list(CONCEPT_STATES)
STATE_COUNTS = [len(CONCEPT_STATES[name]) for name in CONCEPT_NAMES]   # [3, 3, 5, 4, 3, 2, 8]

# 5 lớp chẩn đoán theo Derm7PtDatasetGroupInfrequent của tác giả Derm7pt (github.com/jeremykawahara/derm7pt).
DX5_CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
DX5_GROUPS = {
    "BCC": ("basal cell carcinoma",),
    "NEV": ("nevus", "blue nevus", "clark nevus", "combined nevus", "congenital nevus", "dermal nevus",
            "recurrent nevus", "reed or spitz nevus"),
    "MEL": ("melanoma", "melanoma (in situ)", "melanoma (less than 0.76 mm)", "melanoma (0.76 to 1.5 mm)",
            "melanoma (more than 1.5 mm)", "melanoma metastasis"),
    "MISC": ("dermatofibroma", "lentigo", "melanosis", "miscellaneous", "vascular lesion"),
    "SK": ("seborrheic keratosis",),
}
DX5_INDEX = {diagnosis: index for index, label in enumerate(DX5_CLASSES) for diagnosis in DX5_GROUPS[label]}
MEL = DX5_CLASSES.index("MEL")
NUM_CLASSES = len(DX5_CLASSES)

# sha256 của file meta trong Derm7pt release_v0: bảo đảm đúng bản dữ liệu và đúng cách chia train / valid chính thức.
META_SHA256 = {
    "meta.csv": "471199fb86bcc97cd1521bcc4255bb3f9c563e2ed0ad3ff836392d81a3ed9d3b",
    "train_indexes.csv": "09b90fbb1e1244b182701fc5903742d3f09a556b9e56e085d2b56f812828abb3",
    "valid_indexes.csv": "faf999df0f6a5db24f0bbb02aa6716cab29030f934e32ece68c667e976b19608",
}

# Số ca mỗi lớp (BCC, NEV, MEL, MISC, SK): kiểm lại sau khi gán nhãn.
EXPECTED_COUNTS = {"train": [19, 256, 90, 32, 16], "valid": [7, 100, 61, 25, 10]}
