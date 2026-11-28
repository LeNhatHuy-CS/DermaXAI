import unittest

import torch

from src.ecbm import ecbm_training_loss, exact_inference
from src.ga_ecbm import GatedAdditiveECBM, ga_training_loss

NAMES = ["pigment_network", "streaks", "pigmentation", "regression_structures", "dots_and_globules",
         "blue_whitish_veil", "vascular_structures"]
COUNTS = dict(zip(NAMES, [3, 3, 5, 4, 3, 2, 8]))


def _model(seed=0):
    torch.manual_seed(seed)
    model = GatedAdditiveECBM(NAMES, COUNTS, 2, pretrained=False, backbone="none", in_features=16)
    with torch.no_grad():
        for theta in model.theta:
            theta.normal_()
        model.label_bias.normal_()
        model.gate_steps.normal_()
    return model


class GatedAdditiveECBMTest(unittest.TestCase):
    def test_posterior_matches_exact_enumeration(self):
        model = _model().eval()
        features = torch.randn(5, 16)
        values = torch.stack([torch.randint(0, c, (5,)) for c in COUNTS.values()], 1)
        with torch.no_grad():
            for mask in (torch.zeros(5, 7, dtype=torch.bool), torch.rand(5, 7) < 0.5, torch.ones(5, 7, dtype=torch.bool)):
                for b in range(5):
                    w = float(model.gate(mask[b].sum()))
                    clamp = {g: values[b:b + 1, g] for g in range(7) if mask[b, g]}
                    ref = exact_inference(model, features[b:b + 1], (w, 1.0, 1.0), clamp or None)
                    log_p, p_c = model.intervene(features[b:b + 1], mask[b:b + 1], values[b:b + 1])
                    self.assertTrue(torch.allclose(log_p.exp(), ref["class_probabilities"], atol=1e-5))
                    for g in range(7):
                        self.assertTrue(torch.allclose(p_c[g], ref["concept_probabilities"][g], atol=1e-5))

    def test_gate_starts_at_one_and_decreases(self):
        w = _model().gate(torch.arange(8))
        self.assertAlmostEqual(float(w[0]), 1.0)
        self.assertTrue(bool((w[1:] < w[:-1]).all()))

    def test_base_loss_equals_ecbm_training_loss(self):
        model = _model().train()
        images = torch.randn(8, 16)
        labels = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])
        concepts = torch.stack([torch.randint(0, c, (8,)) for c in COUNTS.values()], 1)
        class_weights = torch.tensor([0.7, 2.0])
        state_weights = [torch.rand(c) + 0.5 for c in COUNTS.values()]
        torch.manual_seed(1)
        _, ref = ecbm_training_loss(model, images, concepts, labels, class_weights=class_weights,
                                    concept_state_weights=state_weights)
        torch.manual_seed(1)
        total, parts = ga_training_loss(model, images, concepts, labels, class_weights=class_weights,
                                        concept_state_weights=state_weights)
        for key in ("class", "concept", "global"):
            self.assertAlmostEqual(parts[key], ref[key], places=5)
        total.backward()
        self.assertIsNotNone(model.gate_steps.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
