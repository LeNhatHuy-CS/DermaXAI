"""TC-12 với mô hình thật (Phụ lục B.4). Chỉ chạy khi có REAL_AI=1 và DERM7PT_DIR trỏ tới bản Derm7pt.

    $env:REAL_AI="1"; $env:DERM7PT_DIR="...\\KLTN\\Derm7pt"; python -m pytest tests/test_real_ai.py
"""
import os
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(not (os.environ.get("REAL_AI") == "1" and os.environ.get("DERM7PT_DIR")),
                                reason="cần REAL_AI=1 và DERM7PT_DIR")


def test_TC12_melanoma_case_appendix_b4():
    sys.path.insert(0, str(KIT))
    from infer import DermDemo, load_validation_cases

    cases = load_validation_cases(os.environ["DERM7PT_DIR"])
    mel = next(c for c in cases if c["label"] == "MEL")          # ca u hắc tố đầu tiên của tập validation
    demo = DermDemo()
    case = demo.analyze(mel["image_path"])
    gt = mel["concepts"]
    verified = {g: gt[g] for g in ("pigment_network", "streaks", "blue_whitish_veil")}
    before, after = case.results, demo.intervene(case, verified)
    assert before["ga_ecbm"]["prediction"] == "MEL" and after["ga_ecbm"]["prediction"] == "MEL"
    assert before["ecbm"]["prediction"] == "MEL" and after["ecbm"]["prediction"] == "BCC"   # Đúng -> Sai
