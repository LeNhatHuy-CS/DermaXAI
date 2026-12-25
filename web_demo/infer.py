#!/usr/bin/env python
"""Suy luận một ảnh soi da cho web demo của khoá luận: Derm7pt 5 lớp, 4 mô hình (EfficientNet-B3 tinh chỉnh trên
ISIC 2019, ảnh 512 x 512, seed 42).

Dùng trong code web:

    from infer import DermDemo
    demo = DermDemo()                                   # nạp 4 checkpoint trong checkpoints/
    case = demo.analyze("anh.jpg")                      # chạy backbone một lần cho mỗi mô hình
    case.results                                        # {mô hình: kết quả khi chưa sửa khái niệm}
    after = demo.intervene(case, {"pigment_network": "atypical", "streaks": "absent"})
    why = demo.explain(case, {"pigment_network": "atypical"})   # phân rã log-odds của GA-ECBM
    steps = demo.sweep(case, {"pigment_network": "atypical", "streaks": "absent"}, target="MEL")  # sửa lần lượt
    saved = demo.export_case(case)                      # dict nhỏ, lưu vào CSDL dạng JSON
    case = demo.import_case(saved)                      # mở lại ca mà không chạy lại backbone

Sau analyze(), mọi lần intervene() / explain() chỉ tính lại phần đầu mô hình: GA-ECBM và CBM gần như tức thì,
ECBM chạy lại tối ưu gradient (vẫn dưới một giây). Black-box không có khái niệm nên không đổi khi sửa.

Chạy thử từ dòng lệnh:
    python infer.py anh.jpg
    python infer.py anh.jpg --verify pigment_network=atypical blue_whitish_veil=present
"""
import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))

import dx5  # noqa: E402,F401  (đặt biến môi trường cho CUDA / MPS trước khi import torch)
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from dx5.backbones import FEATURE_DIM, build_backbone  # noqa: E402
from dx5.data import image_transforms  # noqa: E402
from dx5.models.blackbox import StandardModel  # noqa: E402
from dx5.models.cbm import GROUP_SLICES, JointCBM, intervene_attributes  # noqa: E402
from dx5.models.ecbm import (ECBM, INFERENCE_SETTINGS, INFERENCE_WEIGHTS, INTERVENTION_WEIGHTS,  # noqa: E402
                             MAX_INFERENCE_STEPS, official_gradient_inference, official_intervention)
from dx5.models.ga_ecbm import GAECBM  # noqa: E402
from dx5.runtime import get_device  # noqa: E402
from dx5.schema import CONCEPT_NAMES, CONCEPT_STATES, DX5_CLASSES  # noqa: E402

BACKBONE, IMAGE_SIZE = "efficientnet_b3", 512
# Tiền xử lý đúng như lúc train và chấm validation: resize cả ảnh về 512 x 512 (không cắt), chuẩn hoá mean 0.5 / std 2.
PREPROCESS = image_transforms(IMAGE_SIZE)[1]

MODELS = {   # khoá: (tên hiển thị, lớp mô hình, file checkpoint)
    "ga_ecbm": ("GA-ECBM", GAECBM, "ga_ecbm_seed42.pth"),
    "blackbox": ("Black-box", StandardModel, "blackbox_seed42.pth"),
    "ecbm": ("ECBM", ECBM, "ecbm_seed42.pth"),
    "cbm": ("Joint CBM", JointCBM, "cbm_seed42.pth"),
}
# Tên lớp tiếng Việt như trong chương Derm7pt của khoá luận.
CLASS_NAMES_VI = {"BCC": "Ung thư biểu mô tế bào đáy", "NEV": "Nốt ruồi", "MEL": "U hắc tố",
                  "MISC": "Nhóm khác", "SK": "Dày sừng tiết bã"}


@dataclass
class Case:
    """Kết quả backbone của một ảnh, giữ lại để sửa khái niệm mà không chạy lại backbone."""
    results: dict = field(default_factory=dict)       # {mô hình: kết quả chưa can thiệp}
    cache: dict = field(default_factory=dict)         # dữ liệu nội bộ của từng mô hình
    analyze_ms: dict = field(default_factory=dict)    # thời gian analyze() của từng mô hình (backbone + vòng 1 ECBM)


class DermDemo:
    """Nạp các mô hình và trả kết quả dạng dict (chuyển thẳng sang JSON được)."""

    def __init__(self, models=tuple(MODELS), device="auto", checkpoint_dir=KIT / "checkpoints"):
        self.device = get_device(device)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.models, self.heads = {}, {}
        for name in models:
            _, cls, filename = MODELS[name]
            # pretrained=False: không tải trọng số ImageNet / ISIC, vì checkpoint chứa toàn bộ trọng số đã train.
            model = cls(build_backbone(BACKBONE, "isic", pretrained=False), FEATURE_DIM[BACKBONE])
            state = torch.load(self.checkpoint_dir / filename, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            # Backbone chạy trên thiết bị nhanh nhất; phần đầu mô hình chạy trên CPU như lúc chấm validation.
            self.heads[name] = copy.deepcopy(model)
            self.models[name] = model.to(self.device)
        if "cbm" in self.models:
            replacement = json.loads((self.checkpoint_dir / "cbm_replacement_seed42.json").read_text())
            self.cbm_low = torch.tensor(replacement["low"])
            self.cbm_high = torch.tensor(replacement["high"])

    # ------------------------------------------------------------------ ảnh -> kết quả
    @staticmethod
    def load_image(image):
        """Đường dẫn ảnh hoặc PIL.Image -> tensor [1, 3, 512, 512]."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        # Ảnh chụp bằng điện thoại thường lưu ngang kèm thẻ EXIF: xoay theo thẻ để mô hình thấy đúng hướng bác sĩ thấy.
        return PREPROCESS(ImageOps.exif_transpose(image).convert("RGB"))[None]

    @torch.no_grad()
    def analyze(self, image):
        """Chạy backbone của mỗi mô hình một lần và trả về Case chứa kết quả khi chưa sửa khái niệm."""
        x = self.load_image(image).to(self.device)
        case = Case()
        for name, model in self.models.items():
            start = time.perf_counter()
            if name == "ga_ecbm":
                features = model.extract_features(x)
                case.cache[name] = {"e_class": model.class_energies(features).cpu(),
                                    "e_concepts": [e.cpu() for e in model.concept_energies(features)]}
            elif name == "ecbm":
                features = model.extract_features(x).cpu()
                first = official_gradient_inference(self.heads[name], features, INFERENCE_WEIGHTS,
                                                    max_steps=MAX_INFERENCE_STEPS, **INFERENCE_SETTINGS)
                case.cache[name] = {"features": features, "first": first}
            elif name == "cbm":
                case.cache[name] = {"attribute_logits": model.attribute_logits(x).cpu()}
            else:
                case.cache[name] = {"logits": model(x).cpu()}
            case.analyze_ms[name] = round((time.perf_counter() - start) * 1000, 1)
        case.results = self.intervene(case, {})
        for name, result in case.results.items():
            result["analyze_ms"] = case.analyze_ms[name]
        return case

    def intervene(self, case, verified):
        """Kết quả của mọi mô hình khi bác sĩ xác nhận / sửa các nhóm khái niệm trong verified.

        verified: {tên nhóm: tên trạng thái}, ví dụ {"pigment_network": "atypical"}; {} = chưa can thiệp."""
        groups = self._parse(verified)
        results = {}
        for name in self.models:
            if name not in case.cache:
                continue
            start = time.perf_counter()
            results[name] = self._result(name, case.cache[name], groups)
            results[name]["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)   # chỉ phần tính lại
        return results

    def sweep(self, case, states, order=None, target=None):
        """Thử sửa lần lượt: xác minh 0, 1, ..., n nhóm theo thứ tự order (mặc định thứ tự của 7 nhóm), mỗi bước giữ
        các nhóm đã xác minh ở bước trước. Dùng để vẽ đường can thiệp của một ca cho từng mô hình.

        states: {tên nhóm: tên trạng thái} cần xác minh (ca mẫu: trạng thái thật; ca thật: các nhóm bác sĩ đã chốt).
        target: tên lớp cần theo dõi xác suất (ví dụ chẩn đoán đúng của ca mẫu); None thì chỉ trả xác suất 5 lớp."""
        order = list(order) if order else [g for g in CONCEPT_NAMES if g in states]
        if sorted(order) != sorted(states):
            raise ValueError("order phải chứa đúng các nhóm trong states, mỗi nhóm một lần")
        if target is not None and target not in DX5_CLASSES:
            raise ValueError(f"Lớp lạ: {target}. Có: {list(DX5_CLASSES)}")
        self._parse(states)
        steps = []
        for k in range(len(order) + 1):
            verified = {group: states[group] for group in order[:k]}
            results = self.intervene(case, verified)
            steps.append({"k": k, "verified": verified, "models": {
                name: {"prediction": r["prediction"], "probabilities": r["probabilities"],
                       **({"p_target": r["probabilities"][target]} if target else {})}
                for name, r in results.items()}})
        return {"order": order, "target": target, "steps": steps}

    # ------------------------------------------------------------------ lưu và mở lại một ca
    @staticmethod
    def export_case(case):
        """Dữ liệu tối thiểu để mở lại ca mà không chạy backbone (lưu vào CSDL dạng JSON, vài chục KB).
        GA-ECBM: 33 số; CBM: 28; Black-box: 5; ECBM: 1536 đặc trưng (vòng 1 tính lại khi mở)."""
        data = {"format": "dermdemo-case-v1", "models": {}}
        for name, cache in case.cache.items():
            if name == "ga_ecbm":
                data["models"][name] = {"e_class": cache["e_class"][0].tolist(),
                                        "e_concepts": [e[0].tolist() for e in cache["e_concepts"]]}
            elif name == "ecbm":
                data["models"][name] = {"features": cache["features"][0].tolist()}
            elif name == "cbm":
                data["models"][name] = {"attribute_logits": cache["attribute_logits"][0].tolist()}
            else:
                data["models"][name] = {"logits": cache["logits"][0].tolist()}
        return data

    def import_case(self, data):
        """Ngược với export_case: dựng lại Case (kết quả giống hệt lúc analyze)."""
        if data.get("format") != "dermdemo-case-v1":
            raise ValueError("Không phải dữ liệu do export_case tạo ra")
        case = Case()
        for name, saved in data["models"].items():
            if name not in self.models:
                continue
            if name == "ga_ecbm":
                case.cache[name] = {"e_class": torch.tensor([saved["e_class"]]),
                                    "e_concepts": [torch.tensor([e]) for e in saved["e_concepts"]]}
            elif name == "ecbm":
                features = torch.tensor([saved["features"]])
                first = official_gradient_inference(self.heads[name], features, INFERENCE_WEIGHTS,
                                                    max_steps=MAX_INFERENCE_STEPS, **INFERENCE_SETTINGS)
                case.cache[name] = {"features": features, "first": first}
            elif name == "cbm":
                case.cache[name] = {"attribute_logits": torch.tensor([saved["attribute_logits"]])}
            else:
                case.cache[name] = {"logits": torch.tensor([saved["logits"]])}
        case.results = self.intervene(case, {})
        return case

    # ------------------------------------------------------------------ từng mô hình
    @staticmethod
    def _parse(verified):
        """{tên nhóm: tên trạng thái} -> {chỉ số nhóm: chỉ số trạng thái}; báo lỗi nếu tên sai."""
        groups = {}
        for group, state in verified.items():
            if group not in CONCEPT_STATES:
                raise ValueError(f"Nhóm khái niệm lạ: {group}. Có: {CONCEPT_NAMES}")
            if state not in CONCEPT_STATES[group]:
                raise ValueError(f"Trạng thái lạ cho {group}: {state}. Có: {CONCEPT_STATES[group]}")
            groups[CONCEPT_NAMES.index(group)] = CONCEPT_STATES[group].index(state)
        return groups

    @torch.no_grad()
    def _result(self, name, cache, groups):
        head, extra = self.heads[name], {}
        concepts = None
        if name == "ga_ecbm":
            log_p, p_concepts, weight = self._ga_posterior(head, cache, groups)
            probabilities = log_p.exp()[0]
            concepts = [p[0] for p in p_concepts]
            extra["image_weight_w_k"] = round(float(weight), 4)
        elif name == "ecbm":
            if groups:
                clamp = {g: torch.tensor([s]) for g, s in groups.items()}
                out = official_intervention(head, cache["features"], cache["first"], clamp, INTERVENTION_WEIGHTS,
                                            max_steps=MAX_INFERENCE_STEPS, **INFERENCE_SETTINGS)
            else:
                out = cache["first"]
            probabilities = out["class_probabilities"][0]
            concepts = [p[0] for p in out["concept_probabilities"]]
            extra["optimizer_steps"] = out["steps"]
        elif name == "cbm":
            inputs = head.bottleneck(cache["attribute_logits"])
            if groups:
                truth = torch.zeros_like(inputs)
                for g, s in groups.items():
                    truth[0, GROUP_SLICES[g].start + s] = 1.0
                inputs = intervene_attributes(inputs, truth, list(groups), self.cbm_low, self.cbm_high)
            probabilities = head.class_fc(inputs).softmax(1)[0]
            # Như khi chấm: mỗi trạng thái có một điểm sigmoid riêng (tổng trong nhóm không bằng 1).
            concepts = [inputs[0, part].sigmoid() for part in GROUP_SLICES]
            extra["concept_scores"] = "sigmoid per state, not normalised within a group"
        else:
            probabilities = cache["logits"].softmax(1)[0]
        return self._format(name, probabilities, concepts, groups, extra)

    @staticmethod
    def _ga_posterior(head, cache, groups):
        """Posterior chính xác của GA-ECBM (như GAECBMTrainer.evaluate): nhánh ảnh nhân w(k), k = số nhóm đã xác minh."""
        if not groups:
            log_p, p_concepts = head.posterior_from_energies(cache["e_class"], cache["e_concepts"])
            return log_p, p_concepts, 1.0
        mask = torch.zeros(1, len(CONCEPT_NAMES), dtype=torch.bool)
        values = torch.zeros(1, len(CONCEPT_NAMES), dtype=torch.long)
        for g, s in groups.items():
            mask[0, g], values[0, g] = True, s
        weight = head.gate(torch.tensor([len(groups)]))
        log_p, p_concepts = head.posterior_from_energies(cache["e_class"], cache["e_concepts"], mask, values, weight)
        return log_p, p_concepts, float(weight[0])

    @staticmethod
    def _format(name, probabilities, concepts, groups, extra):
        probabilities = probabilities.double().clamp(0, 1).tolist()
        best = max(range(len(DX5_CLASSES)), key=lambda c: probabilities[c])
        out = {"model": MODELS[name][0],
               "probabilities": {c: probabilities[i] for i, c in enumerate(DX5_CLASSES)},
               "prediction": DX5_CLASSES[best], "prediction_vi": CLASS_NAMES_VI[DX5_CLASSES[best]],
               "concepts": None, **extra}
        if concepts is not None:
            out["concepts"] = {}
            for g, group in enumerate(CONCEPT_NAMES):
                values = concepts[g].double().tolist()
                states = CONCEPT_STATES[group]
                verified = g in groups
                predicted = states[groups[g]] if verified else states[max(range(len(states)), key=lambda s: values[s])]
                out["concepts"][group] = {"prediction": predicted, "verified": verified,
                                          "scores": {s: values[i] for i, s in enumerate(states)}}
        return out

    # ------------------------------------------------------------------ giải thích GA-ECBM
    @torch.no_grad()
    def explain(self, case, verified=None, target=None, rival=None):
        """Phân rã chính xác log-odds của GA-ECBM giữa hai lớp (mặc định: lớp dự đoán và lớp xếp thứ hai).

        log p(target) − log p(rival) = phần ảnh + phần độ lệch nhãn + Σ phần của từng nhóm khái niệm.
        Phần dương nghiêng về target, phần âm nghiêng về rival. Nhóm đã xác minh dùng trạng thái được xác minh,
        nhóm chưa xác minh được cộng trên mọi trạng thái (logsumexp)."""
        groups = self._parse(verified or {})
        head, cache = self.heads["ga_ecbm"], case.cache["ga_ecbm"]
        log_p, _, weight = self._ga_posterior(head, cache, groups)
        order = log_p[0].argsort(descending=True).tolist()
        a = DX5_CLASSES.index(target) if target else order[0]
        b = DX5_CLASSES.index(rival) if rival else (order[1] if order[0] == a else order[0])
        e_class, e_concepts = cache["e_class"][0], cache["e_concepts"]
        terms = [{"name": "image", "value": float(-weight * (e_class[a] - e_class[b]))},
                 {"name": "label_bias", "value": float(head.label_bias[a] - head.label_bias[b])}]
        for g, group in enumerate(CONCEPT_NAMES):
            t = -e_concepts[g][0][None, :] + head.theta[g]                  # [5 lớp, số trạng thái]
            score = t[:, groups[g]] if g in groups else torch.logsumexp(t, -1)
            terms.append({"name": group, "verified": g in groups,
                          "state": CONCEPT_STATES[group][groups[g]] if g in groups else None,
                          "value": float(score[a] - score[b])})
        log_odds = float(log_p[0, a] - log_p[0, b])
        total = sum(t["value"] for t in terms)
        assert abs(total - log_odds) < 1e-3, (total, log_odds)            # phân rã phải cộng đúng bằng log-odds
        return {"target": DX5_CLASSES[a], "rival": DX5_CLASSES[b], "log_odds": log_odds,
                "image_weight_w_k": round(weight, 4),
                "terms": sorted(terms, key=lambda t: -abs(t["value"]))}


def load_validation_cases(data_root=KIT / "Derm7pt"):
    """Các ca validation của Derm7pt (203 ca, đọc từ bản Derm7pt bạn tự tải): đường dẫn ảnh, chẩn đoán 5 lớp và
    trạng thái thật của 7 nhóm khái niệm. Dùng làm ca mẫu cho web; không dùng tập test."""
    from dx5.data import Derm7ptData
    table = Derm7ptData(data_root, verbose=False).valid_table
    return [{"source_index": int(row["source_index"]), "image_path": str(row["image_path"]),
             "diagnosis": str(row["diagnosis"]), "label": DX5_CLASSES[int(row["label"])],
             "concepts": {group: str(row[group]) for group in CONCEPT_NAMES}}
            for _, row in table.iterrows()]


def main():
    parser = argparse.ArgumentParser(description="Suy luận một ảnh với 4 mô hình (có thể sửa khái niệm)")
    parser.add_argument("image")
    parser.add_argument("--verify", nargs="*", default=[], help="nhóm=trạng thái, ví dụ pigment_network=atypical")
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    args = parser.parse_args()
    verified = dict(item.split("=", 1) for item in args.verify)
    demo = DermDemo(device=args.device)
    case = demo.analyze(args.image)
    results = demo.intervene(case, verified) if verified else case.results
    for out in results.values():
        probs = ", ".join(f"{c} {p:.3f}" for c, p in out["probabilities"].items())
        print(f"{out['model']:10s} -> {out['prediction']} ({out['prediction_vi']}) | {probs}")
    explanation = demo.explain(case, verified)
    print(f"\nGA-ECBM: {explanation['target']} so với {explanation['rival']}, log-odds {explanation['log_odds']:+.2f} "
          f"(w(k) = {explanation['image_weight_w_k']})")
    for term in explanation["terms"]:
        note = f" = {term['state']} (đã xác minh)" if term.get("verified") else ""
        print(f"  {term['name']:22s}{note:30s} {term['value']:+.2f}")


if __name__ == "__main__":
    main()
