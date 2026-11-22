import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.run_ecbm_original import configuration_name, run
from src.ecbm import CategoricalECBM, _gate, official_gradient_inference, official_intervention


def _tiny_model(groups=3, seed=0):
    torch.manual_seed(seed)
    names = [f"g{i}" for i in range(groups)]
    return CategoricalECBM(names, dict.fromkeys(names, 2), num_classes=4, pretrained=False, hidden_dim=6,
                           backbone="none", in_features=10).eval()


class _AuthorEarlyStopping:
    # Chép lại utils.EarlyStopping của mã gốc (patience, delta=1; điểm = −loss).
    def __init__(self, patience, delta):
        self.patience, self.delta, self.counter, self.best_score, self.early_stop = patience, delta, 0, None, False

    def __call__(self, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score, self.counter = score, 0


def _author_run_optim(model, features, weights, c_logits, y_logits, lr=0.1, patience=10, delta=1.0):
    # Viết lại GradientInference.run_optim với concept nhị phân, giữ bố cục tham số của mã gốc:
    # c_prob [B, G, 2] softmax theo trạng thái, y_prob [B, C, 1] softmax theo nhãn, hai nhóm Adam,
    # E_global nhận concept làm cứng, dừng theo trung bình E_class của batch, đọc kết quả ở bước cuối.
    c_prob = torch.nn.Parameter(c_logits.clone())
    y_prob = torch.nn.Parameter(y_logits.clone()[:, :, None])
    optim = torch.optim.Adam([{"params": [c_prob], "lr": lr}, {"params": [y_prob], "lr": lr}])
    stop = _AuthorEarlyStopping(patience, delta)
    lambda_xy, lambda_xc, lambda_cy = weights
    steps = 0
    while True:
        optim.zero_grad()
        y = F.softmax(y_prob, dim=-2)[:, :, 0]
        c = F.softmax(c_prob, dim=-1)
        y_embed = y @ model.class_embedding
        xy_en = model.class_output(_gate(model.class_projection(features), y_embed))
        hidden = model.concept_projection(features)
        c_en = torch.stack([model.concept_outputs[g](_gate(hidden, c[:, g] @ model.concept_embeddings[g]))
                            for g in range(c.shape[1])], 1)
        hard = c.argmax(-1).detach()
        cy_en = model._global_energy(model.concept_vector(hard), y_embed)
        cpt_loss = sum(c_en[:, g].mean() for g in range(c_en.shape[1]))
        loss = lambda_xy * xy_en.mean() + lambda_xc * cpt_loss + lambda_cy * cy_en.mean()
        stop(float(xy_en.mean()))
        loss.backward()
        optim.step()
        steps += 1
        if stop.early_stop:
            break
    return F.softmax(c_prob.detach(), -1), F.softmax(y_prob.detach(), dim=-2)[:, :, 0], steps


class OfficialInferenceTests(unittest.TestCase):
    def test_matches_author_loop_layout_stopping_and_last_step_readout(self):
        # 1. Cùng kết quả với vòng lặp viết theo bố cục mã gốc, ở cả suy luận thường lẫn vòng 2 của can thiệp
        model = _tiny_model()
        features = torch.randn(7, 10) * 3
        for weights, delta in (((1.0, 1.0, 0.01), 1.0), ((1.0, 1.0, 0.01), 0.01), ((0.0, 0.0, 3.0), 0.01)):
            c_logits, y_logits = torch.randn(7, 3, 2), torch.randn(7, 4)
            ours = official_gradient_inference(model, features, weights, delta=delta, patience=5,
                                               concept_logits=list(c_logits.unbind(1)), class_logits=y_logits)
            concepts, classes, steps = _author_run_optim(model, features, weights, c_logits, y_logits,
                                                         patience=5, delta=delta)
            self.assertEqual(ours["steps"], steps)
            self.assertTrue(ours["stopped_early"])
            torch.testing.assert_close(ours["class_probabilities"], classes)
            torch.testing.assert_close(torch.stack(ours["concept_probabilities"], 1), concepts)

    def test_intervention_clamps_given_groups_keeps_others_and_ignores_image(self):
        # 2. Vòng 2: nhóm được sửa nhận đúng trạng thái, nhóm khác giữ nguyên, chẩn đoán không phụ thuộc ảnh
        model = _tiny_model()
        features = torch.randn(5, 10)
        first = official_gradient_inference(model, features)
        clamp = {1: torch.tensor([0, 1, 1, 0, 1])}
        out = official_intervention(model, features, first, clamp)
        self.assertTrue(torch.equal(out["concept_probabilities"][1].argmax(1), clamp[1]))
        self.assertGreater(float(out["concept_probabilities"][1].max(1).values.min()), 0.999)
        for group in (0, 2):
            torch.testing.assert_close(out["concept_logits"][group], first["concept_logits"][group])
        other = official_intervention(model, torch.randn(5, 10) * 5, first, clamp)
        torch.testing.assert_close(out["class_probabilities"], other["class_probabilities"])

    def test_guard_and_train_mode(self):
        # 3. max_steps chỉ chặn vòng lặp và được báo lại; dropout phải tắt
        model = _tiny_model()
        out = official_gradient_inference(model, torch.randn(3, 10), patience=10 ** 6, max_steps=7)
        self.assertEqual((out["steps"], out["stopped_early"]), (7, False))
        with self.assertRaises(ValueError):
            official_gradient_inference(model.train(), torch.randn(3, 10))

    def test_resnet101_backbone_matches_author_feature_size(self):
        # 4. Backbone ResNet101 bỏ lớp fc, ra 2048 chiều như networks/backbone.py
        model = CategoricalECBM(["a"], {"a": 3}, pretrained=False, hidden_dim=4, backbone="resnet101").eval()
        with torch.no_grad():
            self.assertEqual(tuple(model.extract_features(torch.randn(1, 3, 64, 64)).shape), (1, 2048))

    def test_configuration_name_and_argument_checks(self):
        # 5. Tên cấu hình ghi đủ lệch so với mã gốc; batch phải chia hết cho số lần cộng dồn
        self.assertEqual(configuration_name("resnet101", 300, 64, 4, (299, 299), "d4a"),
                         "resnet101_original_e300_b64_acc4_r299_d4a")
        self.assertEqual(configuration_name("resnet101", 300, 64, 1, (299, 299), None), "resnet101_original_e300_b64_r299")
        with self.assertRaises(ValueError):
            run(batch_size=64, accumulate=3, save=False)
        with self.assertRaises(ValueError):
            run(backbone="vit", save=False)


if __name__ == "__main__":
    unittest.main()
