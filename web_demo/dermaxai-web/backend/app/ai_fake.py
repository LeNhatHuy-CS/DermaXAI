"""Mô hình giả cùng giao diện với infer.DermDemo, chỉ dùng cho test tự động (AI_FAKE=true).

Không cần PyTorch, checkpoint hay ảnh Derm7pt. Kết quả có cùng định dạng và cùng tính chất cần kiểm
(xác suất cộng bằng 1, phân rã cộng đúng bằng log-odds, w(k) giảm theo k), nhưng KHÔNG phải kết quả thật.
"""
import hashlib
import math
import random

CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
CLASS_NAMES_VI = {"BCC": "Ung thư biểu mô tế bào đáy", "NEV": "Nốt ruồi", "MEL": "U hắc tố",
                  "MISC": "Nhóm khác", "SK": "Dày sừng tiết bã"}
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
NAMES = list(CONCEPT_STATES)
GATE = [1.0, 0.8578, 0.7336, 0.6246, 0.5291, 0.4453, 0.372, 0.3083]
MODEL_LABELS = {"ga_ecbm": "GA-ECBM", "blackbox": "Black-box", "ecbm": "ECBM", "cbm": "Joint CBM"}

_rng = random.Random(0)
THETA = {g: [[_rng.uniform(-1.5, 1.5) for _ in states] for _ in CLASSES] for g, states in CONCEPT_STATES.items()}
BIAS = [_rng.uniform(-0.5, 0.5) for _ in CLASSES]


def _lse(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _softmax(values):
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


class FakeCase:
    def __init__(self, data):
        self.data = data
        self.results = {}


class FakeDemo:
    device = "fake"

    def analyze(self, image):
        raw = image.read_bytes() if hasattr(image, "read_bytes") else open(image, "rb").read()
        seed = int(hashlib.sha256(raw).hexdigest()[:8], 16)
        rng = random.Random(seed)
        data = {"format": "dermdemo-case-v1", "models": {
            "ga_ecbm": {"e_class": [rng.uniform(-2, 2) for _ in CLASSES],
                        "e_concepts": [[rng.uniform(-2, 2) for _ in s] for s in CONCEPT_STATES.values()]},
            "blackbox": {"logits": [rng.uniform(-2, 2) for _ in CLASSES]},
        }}
        case = FakeCase(data)
        case.results = self.intervene(case, {})
        for result in case.results.values():
            result["analyze_ms"] = 1.0
        return case

    def export_case(self, case):
        return case.data

    def import_case(self, data):
        if data.get("format") != "dermdemo-case-v1":
            raise ValueError("Không phải dữ liệu do export_case tạo ra")
        case = FakeCase(data)
        case.results = self.intervene(case, {})
        return case

    @staticmethod
    def _parse(verified):
        groups = {}
        for group, state in verified.items():
            if group not in CONCEPT_STATES:
                raise ValueError(f"Nhóm khái niệm lạ: {group}. Có: {NAMES}")
            if state not in CONCEPT_STATES[group]:
                raise ValueError(f"Trạng thái lạ cho {group}: {state}. Có: {CONCEPT_STATES[group]}")
            groups[NAMES.index(group)] = CONCEPT_STATES[group].index(state)
        return groups

    def _terms(self, case, groups, y):
        ga = case.data["models"]["ga_ecbm"]
        w = GATE[len(groups)]
        terms = {"image": -w * ga["e_class"][y], "label_bias": BIAS[y]}
        for g, group in enumerate(NAMES):
            t = [-ga["e_concepts"][g][s] + THETA[group][y][s] for s in range(len(CONCEPT_STATES[group]))]
            terms[group] = t[groups[g]] if g in groups else _lse(t)
        return terms, w

    def _ga(self, case, groups):
        scores, w = [], 1.0
        for y in range(len(CLASSES)):
            terms, w = self._terms(case, groups, y)
            scores.append(sum(terms.values()))
        probs = _softmax(scores)
        ga = case.data["models"]["ga_ecbm"]
        concepts = []
        for g, group in enumerate(NAMES):
            n = len(CONCEPT_STATES[group])
            if g in groups:
                concepts.append([1.0 if s == groups[g] else 0.0 for s in range(n)])
                continue
            mix = [0.0] * n
            for y, p_y in enumerate(probs):
                pi = _softmax([-ga["e_concepts"][g][s] + THETA[group][y][s] for s in range(n)])
                mix = [m + p_y * q for m, q in zip(mix, pi)]
            concepts.append(mix)
        return probs, concepts, w

    def _format(self, name, probs, concepts, groups, extra):
        best = max(range(len(CLASSES)), key=lambda c: probs[c])
        out = {"model": MODEL_LABELS[name], "probabilities": dict(zip(CLASSES, probs)),
               "prediction": CLASSES[best], "prediction_vi": CLASS_NAMES_VI[CLASSES[best]], "concepts": None,
               **extra}
        if concepts is not None:
            out["concepts"] = {}
            for g, group in enumerate(NAMES):
                states = CONCEPT_STATES[group]
                values = concepts[g]
                predicted = states[groups[g]] if g in groups else states[max(range(len(states)), key=lambda s: values[s])]
                out["concepts"][group] = {"prediction": predicted, "verified": g in groups,
                                          "scores": dict(zip(states, values))}
        return out

    def intervene(self, case, verified):
        groups = self._parse(verified)
        probs, concepts, w = self._ga(case, groups)
        results = {"ga_ecbm": self._format("ga_ecbm", probs, concepts, groups, {"image_weight_w_k": round(w, 4)})}
        results["blackbox"] = self._format("blackbox", _softmax(case.data["models"]["blackbox"]["logits"]),
                                           None, groups, {})
        # ECBM / CBM giả: dùng cùng posterior nhưng bỏ ảnh khi có xác minh, để có khác biệt giữa các cột.
        alt = _softmax([math.log(max(p, 1e-9)) * (0.3 if groups else 1.0) for p in probs])
        results["ecbm"] = self._format("ecbm", alt, concepts, groups, {"optimizer_steps": 10})
        results["cbm"] = self._format("cbm", _softmax([math.log(max(p, 1e-9)) * 0.7 for p in probs]), concepts,
                                      groups, {"concept_scores": "sigmoid per state, not normalised within a group"})
        for result in results.values():
            result["elapsed_ms"] = 0.1
        return results

    def explain(self, case, verified=None, target=None, rival=None):
        groups = self._parse(verified or {})
        probs, _, w = self._ga(case, groups)
        order = sorted(range(len(CLASSES)), key=lambda c: -probs[c])
        a = CLASSES.index(target) if target else order[0]
        b = CLASSES.index(rival) if rival else (order[1] if order[0] == a else order[0])
        ta, _ = self._terms(case, groups, a)
        tb, _ = self._terms(case, groups, b)
        terms = [{"name": "image", "value": ta["image"] - tb["image"]},
                 {"name": "label_bias", "value": ta["label_bias"] - tb["label_bias"]}]
        for g, group in enumerate(NAMES):
            terms.append({"name": group, "verified": g in groups,
                          "state": CONCEPT_STATES[group][groups[g]] if g in groups else None,
                          "value": ta[group] - tb[group]})
        return {"target": CLASSES[a], "rival": CLASSES[b],
                "log_odds": math.log(probs[a]) - math.log(probs[b]), "image_weight_w_k": round(w, 4),
                "terms": sorted(terms, key=lambda t: -abs(t["value"]))}

    def sweep(self, case, states, order=None, target=None):
        order = list(order) if order else [g for g in NAMES if g in states]
        if sorted(order) != sorted(states):
            raise ValueError("order phải chứa đúng các nhóm trong states, mỗi nhóm một lần")
        if target is not None and target not in CLASSES:
            raise ValueError(f"Lớp lạ: {target}")
        self._parse(states)
        steps = []
        for k in range(len(order) + 1):
            verified = {g: states[g] for g in order[:k]}
            results = self.intervene(case, verified)
            steps.append({"k": k, "verified": verified, "models": {
                name: {"prediction": r["prediction"], "probabilities": r["probabilities"],
                       **({"p_target": r["probabilities"][target]} if target else {})}
                for name, r in results.items()}})
        return {"order": order, "target": target, "steps": steps}
