"""Bọc infer.DermDemo (mục 11 của đặc tả): nạp một lần, một khoá cho mọi lời gọi, giữ Case của ~50 ca gần nhất."""
import json
import logging
import sys
import threading
from collections import OrderedDict

from . import config

log = logging.getLogger("dermaxai.ai")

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
CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
MODEL_KEYS = ("ga_ecbm", "ecbm", "cbm", "blackbox")


class AIUnavailable(RuntimeError):
    pass


class AIService:
    def __init__(self, cache_size=50):
        self.demo = None
        self.device = None
        self.error = None
        self.lock = threading.Lock()          # mô hình: mỗi lúc một lượt
        self.cache_lock = threading.Lock()    # riêng cho self.cases, để lưu kết quả không phải chờ lượt AI của người khác
        self.cases = OrderedDict()            # ai_result_id -> Case
        self.cache_size = cache_size
        self._validation = None
        self.manifest = {}

    # ------------------------------------------------------------ nạp
    def load(self):
        manifest_path = config.AI_KIT_DIR / "checkpoints" / "MANIFEST.json"
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        try:
            if config.AI_FAKE:
                from .ai_fake import FakeDemo
                self.demo = FakeDemo()
            else:
                if str(config.AI_KIT_DIR) not in sys.path:
                    sys.path.insert(0, str(config.AI_KIT_DIR))
                from infer import DermDemo
                self.demo = DermDemo(device=config.AI_DEVICE)
            self.device = str(self.demo.device)
            log.info("Đã nạp mô hình AI trên thiết bị: %s", self.device)
        except Exception as exc:  # web vẫn chạy được phần không cần AI
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("Không nạp được mô hình AI")

    @property
    def ready(self):
        return self.demo is not None

    def _require(self):
        if self.demo is None:
            raise AIUnavailable(self.error or "Mô hình AI chưa được nạp")

    def checkpoint_sha256(self):
        return {name: info.get("sha256") for name, info in self.manifest.get("models", {}).items()}

    # ------------------------------------------------------------ ca
    def analyze(self, image):
        """image: đường dẫn hoặc tệp ảnh trong bộ nhớ -> (case_cache để lưu CSDL, kết quả chưa sửa của 4 mô hình, Case)."""
        self._require()
        with self.lock:
            case = self.demo.analyze(image)
            return self.demo.export_case(case), case.results, case

    def remember(self, ai_result_id, case):
        with self.cache_lock:
            self.cases[ai_result_id] = case
            self.cases.move_to_end(ai_result_id)
            while len(self.cases) > self.cache_size:
                self.cases.popitem(last=False)

    def _case(self, ai_result):
        with self.cache_lock:
            case = self.cases.get(ai_result.id)
        if case is None:
            case = self.demo.import_case(ai_result.case_cache)
        self.remember(ai_result.id, case)
        return case

    def intervene(self, ai_result, verified, models=None):
        self._require()
        with self.lock:
            results = self.demo.intervene(self._case(ai_result), verified)
        if models:
            results = {k: v for k, v in results.items() if k in models}
        return results

    def explain(self, ai_result, verified, target=None, rival=None):
        self._require()
        with self.lock:
            return self.demo.explain(self._case(ai_result), verified, target=target, rival=rival)

    def sweep(self, ai_result, states, order=None, target=None):
        self._require()
        with self.lock:
            return self.demo.sweep(self._case(ai_result), states, order=order, target=target)

    # ------------------------------------------------------------ ca mẫu Derm7pt
    def validation_cases(self):
        if self._validation is None:
            if config.AI_FAKE:
                self._validation = []
            else:
                if str(config.AI_KIT_DIR) not in sys.path:
                    sys.path.insert(0, str(config.AI_KIT_DIR))
                from infer import load_validation_cases
                self._validation = load_validation_cases(config.DERM7PT_DIR)
        return self._validation


ai = AIService()


def validate_verified(verified):
    """Kiểm tên nhóm / trạng thái trước khi gọi mô hình; trả thông báo lỗi tiếng Việt hoặc None."""
    if not isinstance(verified, dict):
        return "verified phải là object {nhóm: trạng thái}"
    for group, state in verified.items():
        if group not in CONCEPT_STATES:
            return f"Nhóm khái niệm lạ: {group}"
        if state not in CONCEPT_STATES[group]:
            return f"Trạng thái lạ cho {group}: {state}"
    return None
