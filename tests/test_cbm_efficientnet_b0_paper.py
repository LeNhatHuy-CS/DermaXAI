import unittest

import numpy as np
import torch

from experiments.run_cbm_efficientnet_b0_paper import (GROUP_SLICES, N_ATTRIBUTES, STATE_COUNTS, JointCBM,
                                                       attribute_targets, imbalance_weights, intervene, joint_loss,
                                                       replacement_values, train_one_epoch)


def _indices(size=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, c, (size,), generator=generator) for c in STATE_COUNTS], 1)


def _batch(size=64, seed=1):
    generator = torch.Generator().manual_seed(seed + 100)
    return {"image": torch.randn(size, 16, generator=generator),
            "label": torch.randint(0, 2, (size,), generator=generator),
            "concept_indices": _indices(size, seed)}


class JointCBMTest(unittest.TestCase):
    def test_attribute_targets_are_one_hot_per_group(self):
        targets = attribute_targets(_indices())
        self.assertEqual(targets.shape[1], N_ATTRIBUTES)
        for part in GROUP_SLICES:
            self.assertTrue(torch.equal(targets[:, part].sum(1), torch.ones(len(targets))))

    def test_imbalance_weights_follow_find_class_imbalance(self):
        indices = _indices(200)
        indices[:, 6] = 0                     # vascular states 1..7 never positive
        positives = attribute_targets(indices).sum(0)
        weights = imbalance_weights(indices)
        observed = positives > 0
        self.assertTrue(torch.allclose(weights[observed], 200 / positives[observed] - 1))
        self.assertTrue(torch.equal(weights[~observed], torch.zeros(int((~observed).sum()))))

    def test_loss_matches_author_bce_with_weight_and_normalisation(self):
        torch.manual_seed(0)
        class_logits, attribute_logits = torch.randn(8, 2), torch.randn(8, N_ATTRIBUTES)
        labels, attributes = torch.randint(0, 2, (8,)), attribute_targets(_indices(8))
        weights = torch.rand(N_ATTRIBUTES) * 10
        total, _ = joint_loss(class_logits, attribute_logits, labels, attributes, weights, 0.01)
        losses = [torch.nn.CrossEntropyLoss()(class_logits, labels)]
        for i in range(N_ATTRIBUTES):
            criterion = torch.nn.BCEWithLogitsLoss(weight=weights[i:i + 1])
            losses.append(0.01 * criterion(attribute_logits[:, i], attributes[:, i]))
        self.assertAlmostEqual(float(total), float(sum(losses) / (1 + 0.01 * N_ATTRIBUTES)), places=5)

    def test_accumulation_gives_the_full_batch_gradient(self):
        grads, losses = [], []
        weights = torch.rand(N_ATTRIBUTES) * 5
        for accumulate in (1, 4):
            torch.manual_seed(0)
            model = JointCBM(backbone="none", in_features=16, dropout=0.0)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            losses.append(train_one_epoch(model, [_batch()], optimizer, torch.device("cpu"), weights, 0.01, accumulate))
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        self.assertAlmostEqual(losses[0]["total"], losses[1]["total"], places=5)
        self.assertEqual(losses[0]["accuracy"], losses[1]["accuracy"])
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-6))

    def test_intervention_uses_percentiles_for_logits_and_one_hot_for_sigmoid(self):
        torch.manual_seed(0)
        logits, truth = torch.randn(50, N_ATTRIBUTES), attribute_targets(_indices(50))
        low, high = replacement_values(logits, use_sigmoid=False)
        self.assertTrue(torch.allclose(low, torch.as_tensor(np.percentile(logits.numpy(), 5, axis=0), dtype=torch.float32)))
        corrected = intervene(logits, truth, [2], low, high)
        part = GROUP_SLICES[2]
        expected = torch.where(truth[:, part] == 1, high[part].expand(50, -1), low[part].expand(50, -1))
        self.assertTrue(torch.equal(corrected[:, part], expected))
        untouched = torch.ones(N_ATTRIBUTES, dtype=torch.bool)
        untouched[part] = False
        self.assertTrue(torch.equal(corrected[:, untouched], logits[:, untouched]))
        low, high = replacement_values(logits, use_sigmoid=True)
        full = intervene(logits.sigmoid(), truth, range(len(STATE_COUNTS)), low, high)
        self.assertTrue(torch.equal(full, truth))

    def test_attribute_head_init_is_truncated_normal_and_bottleneck_passes_logits(self):
        torch.manual_seed(0)
        model = JointCBM(backbone="none", in_features=1280)
        weight = model.attribute_fc.weight.detach()
        self.assertLessEqual(float(weight.abs().max()), 0.2 + 1e-6)
        self.assertAlmostEqual(float(weight.std()), 0.1 * 0.8796, delta=0.003)   # std of N(0, 0.1) cut at ±2σ
        x = torch.randn(3, 1280)
        model.eval()
        class_logits, logits = model(x)
        self.assertTrue(torch.allclose(class_logits, model.class_fc(logits)))
        sigmoid_model = JointCBM(backbone="none", in_features=1280, use_sigmoid=True).eval()
        class_logits, logits = sigmoid_model(x)
        self.assertTrue(torch.allclose(class_logits, sigmoid_model.class_fc(logits.sigmoid())))


if __name__ == "__main__":
    unittest.main()
