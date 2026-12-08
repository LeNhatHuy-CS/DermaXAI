"""Kiểm tra gói dx5 không cần dữ liệu Derm7pt (chạy được trên mọi máy, kể cả không có GPU).

Chạy từ gốc repo:
    python -m unittest discover -s derm7pt_dx5/tests -t derm7pt_dx5
"""
import itertools
import math
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from dx5.config import RunConfig
from dx5.metrics import score_interventions
from dx5.models import ECBM, GAECBM, JointCBM, StandardModel
from dx5.models.cbm import GROUP_SLICES, N_ATTRIBUTES, attribute_targets, imbalance_weights
from dx5.models.ecbm import first_round, merge
from dx5.models.energy import perturb_concepts
from dx5.runtime import get_device
from dx5.schema import STATE_COUNTS


class DeviceOrderTest(unittest.TestCase):
    """auto: CUDA nếu có, không có thì MPS, không có nữa thì CPU."""

    def pick(self, cuda, mps):
        with mock.patch("torch.cuda.is_available", return_value=cuda), \
                mock.patch("torch.backends.mps.is_available", return_value=mps):
            return get_device("auto").type

    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        self.assertEqual(self.pick(cuda=True, mps=True), "cuda")
        self.assertEqual(self.pick(cuda=False, mps=True), "mps")
        self.assertEqual(self.pick(cuda=False, mps=False), "cpu")

    def test_explicit_device_is_kept(self):
        self.assertEqual(get_device("cpu").type, "cpu")


class RunConfigTest(unittest.TestCase):
    def test_group_names_match_existing_results(self):
        self.assertEqual(RunConfig("ga_ecbm", "efficientnet_b3", "isic", 512).run_group,
                         "ga_ecbm_efficientnet_b3_isic_512_bestf1_paper")
        self.assertEqual(RunConfig("blackbox", "resnet50", "imagenet", 299).run_group, "blackbox_resnet50_299r_bestf1_paper")
        self.assertEqual(RunConfig("ga_ecbm", "resnet50", "imagenet", 299, checkpoint_rule="author",
                                   extra_loss_weight=0.5).run_group, "ga_ecbm_w05_resnet50_299r_paper")
        self.assertEqual(RunConfig("cbm", "efficientnet_b0", "imagenet", 299).run_dir(42).name, "seed42_e100_acc8")

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            RunConfig("ecbm", "resnet50", "isic", 299)            # ISIC chỉ có cho EfficientNet-B3
        with self.assertRaises(ValueError):
            RunConfig("ecbm", "efficientnet_b0", "imagenet", 299, stop_gradient=True)   # chỉ cho ga_ecbm
        with self.assertRaises(ValueError):
            RunConfig("cbm", "efficientnet_b0", "imagenet", 299, accumulate=3)          # 64 không chia hết 3


class FlattenBackbone(nn.Module):
    """Backbone giả: ảnh [B, 3, 4, 4] -> đặc trưng [B, 48] (đủ để kiểm hình dạng đầu ra)."""

    def forward(self, images):
        return images.flatten(1)


class ModelShapeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.images = torch.randn(6, 3, 4, 4)

    def test_blackbox_and_cbm_outputs(self):
        self.assertEqual(StandardModel(FlattenBackbone(), 48)(self.images).shape, (6, 5))
        class_logits, attribute_logits = JointCBM(FlattenBackbone(), 48)(self.images)
        self.assertEqual(class_logits.shape, (6, 5))
        self.assertEqual(attribute_logits.shape, (6, N_ATTRIBUTES))

    def test_energy_heads_shapes(self):
        for model in (ECBM(FlattenBackbone(), 48, hidden_dim=16), GAECBM(FlattenBackbone(), 48, hidden_dim=16)):
            features = model.extract_features(self.images)
            self.assertEqual(model.class_energies(features).shape, (6, 5))
            self.assertEqual([e.shape[1] for e in model.concept_energies(features)], STATE_COUNTS)
            concepts = torch.stack([torch.randint(0, k, (6,)) for k in STATE_COUNTS], 1)
            self.assertEqual(model.global_class_energies(concepts).shape, (6, 5))

    def test_ecbm_and_ga_share_initialisation_of_common_heads(self):
        # Cùng seed: E_class / E_concept của ECBM và GA-ECBM khởi tạo giống nhau, và cả hai tiêu thụ RNG như nhau
        # (GA-ECBM tạo rồi bỏ MLP E_global), nên lượt train sau đó rút cùng dãy số ngẫu nhiên.
        torch.manual_seed(1)
        ecbm = ECBM(FlattenBackbone(), 48, hidden_dim=16)
        after_ecbm = torch.rand(3)
        torch.manual_seed(1)
        ga = GAECBM(FlattenBackbone(), 48, hidden_dim=16)
        after_ga = torch.rand(3)
        for name, value in ga.state_dict().items():
            if name in ecbm.state_dict():
                self.assertTrue(torch.equal(value, ecbm.state_dict()[name]), name)
        self.assertTrue(torch.equal(after_ecbm, after_ga))

    def test_ecbm_gradient_inference_returns_distributions(self):
        model = ECBM(FlattenBackbone(), 48, hidden_dim=16).eval()
        merged = merge(first_round(model, model.extract_features(self.images), max_steps=50))
        self.assertTrue(np.allclose(merged["class_probabilities"].sum(1), 1, atol=1e-5))
        self.assertEqual([p.shape for p in merged["concept_probabilities"]], [(6, k) for k in STATE_COUNTS])


class GAPosteriorTest(unittest.TestCase):
    """Posterior dạng đóng của GA-ECBM phải bằng cách cộng tay trên mọi profile concept."""

    def setUp(self):
        torch.manual_seed(0)
        self.counts = [2, 3, 2]
        self.model = GAECBM(FlattenBackbone(), 48, state_counts=self.counts, num_classes=3, hidden_dim=8).double()
        with torch.no_grad():
            for theta in self.model.theta:
                theta.normal_()
            self.model.label_bias.normal_()
        self.e_class = torch.randn(4, 3, dtype=torch.double)
        self.e_concepts = [torch.randn(4, k, dtype=torch.double) for k in self.counts]

    def brute_force(self, case, verified=(), values=None, weight=1.0):
        """log p(y | x, c_S) bằng cách liệt kê mọi profile c phù hợp với các nhóm đã xác minh."""
        scores = []
        for y in range(3):
            terms = []
            for profile in itertools.product(*[range(k) for k in self.counts]):
                if any(profile[g] != values[g] for g in verified):
                    continue
                terms.append(sum(float(-self.e_concepts[g][case, s] + self.model.theta[g][y, s])
                                 for g, s in enumerate(profile)))
            scores.append(-weight * float(self.e_class[case, y]) + float(self.model.label_bias[y])
                          + math.log(sum(math.exp(t) for t in terms)))
        scores = np.array(scores)
        return scores - np.log(np.exp(scores).sum())

    def test_unintervened_posterior(self):
        log_p, p_concepts = self.model.posterior_from_energies(self.e_class, self.e_concepts)
        for case in range(4):
            np.testing.assert_allclose(log_p[case].detach().numpy(), self.brute_force(case), atol=1e-9)
        for p in p_concepts:
            np.testing.assert_allclose(p.sum(1).detach().numpy(), 1, atol=1e-9)

    def test_intervened_posterior_with_gate(self):
        values = torch.tensor([[1, 2, 0]] * 4)
        mask = torch.tensor([[True, False, True]] * 4)
        weight = torch.full((4,), 0.3, dtype=torch.double)
        log_p, _ = self.model.posterior_from_energies(self.e_class, self.e_concepts, mask, values, weight)
        for case in range(4):
            np.testing.assert_allclose(log_p[case].detach().numpy(),
                                       self.brute_force(case, verified=(0, 2), values=[1, 2, 0], weight=0.3), atol=1e-6)

    def test_gate_starts_at_one_and_decreases(self):
        w = self.model.gate(torch.arange(len(self.counts) + 1)).detach()
        self.assertAlmostEqual(float(w[0]), 1.0)
        self.assertTrue(bool((w[1:] < w[:-1]).all()))


class ConceptPerturbationTest(unittest.TestCase):
    def test_changes_exactly_the_chosen_cells_to_other_valid_states(self):
        torch.manual_seed(3)
        concepts = torch.stack([torch.randint(0, k, (64,)) for k in STATE_COUNTS], 1)
        perturbed = perturb_concepts(concepts, STATE_COUNTS)
        changed = perturbed != concepts
        self.assertEqual(int(changed.any(1).sum()), math.ceil(64 * 0.2))           # 13 ca
        self.assertEqual(int(changed.any(0).sum()), math.ceil(7 * 0.2))            # 2 nhóm
        for g, k in enumerate(STATE_COUNTS):
            self.assertTrue(bool(((perturbed[:, g] >= 0) & (perturbed[:, g] < k)).all()))


class CBMHelpersTest(unittest.TestCase):
    def test_attribute_targets_are_one_hot_per_group(self):
        concepts = torch.stack([torch.randint(0, k, (10,)) for k in STATE_COUNTS], 1)
        targets = attribute_targets(concepts)
        self.assertEqual(targets.shape, (10, 28))
        for part in GROUP_SLICES:
            self.assertTrue(torch.equal(targets[:, part].sum(1), torch.ones(10)))

    def test_imbalance_weights(self):
        concepts = torch.zeros(4, 7, dtype=torch.long)
        concepts[0, 0] = 1                                    # trạng thái 1 của nhóm 0 có 1/4 ca dương
        weights = imbalance_weights(concepts)
        self.assertAlmostEqual(float(weights[1]), 4 / 1 - 1)
        self.assertAlmostEqual(float(weights[0]), 4 / 3 - 1)
        self.assertEqual(float(weights[2]), 0.0)              # không có ca dương -> 0


class InterventionScoringTest(unittest.TestCase):
    def test_all_subsets_and_perfect_intervention(self):
        labels = np.array([0, 1, 2, 3, 4, 0, 1, 2])
        base = np.full((8, 5), 0.2)
        base[np.arange(8), (labels + 1) % 5] = 0.6            # chưa can thiệp: sai hết
        perfect = np.eye(5)[labels]                           # sửa bất kỳ nhóm nào: đúng hết
        result = score_interventions(labels, base, lambda subset: perfect, "test")
        self.assertEqual(len(result["subsets"]), 128)
        self.assertEqual(result["curve"][0]["accuracy"], 0.0)
        self.assertEqual(result["accuracy_k1_3"], 1.0)
        self.assertEqual(result["help_k1_3"], 1.0)
        self.assertEqual(result["harm_k1_3"], 0.0)


class NoGateTest(unittest.TestCase):
    # Additive ECBM không cổng (--no-gate): w(k) = 1 ở mọi k và tên nhóm kết quả trùng notebook Kaggle
    def test_gate_is_one_and_run_group(self):
        from dx5.config import RunConfig
        from dx5.models.ga_ecbm import GAECBM
        model = GAECBM(torch.nn.Identity(), 8, no_gate=True)
        w = model.gate(torch.arange(8))
        self.assertTrue(torch.equal(w, torch.ones(8)))            # không giảm theo k
        self.assertFalse(w.requires_grad)                         # tham số cổng không nhận gradient
        config = RunConfig(model="ga_ecbm", no_gate=True)
        self.assertEqual(config.run_group, "ga_ecbm_nogate_efficientnet_b3_isic_512_bestf1_paper")
        with self.assertRaises(ValueError):                       # chỉ dùng cho ga_ecbm
            RunConfig(model="ecbm", no_gate=True)
        with self.assertRaises(ValueError):                       # mỗi lượt chỉ một thay đổi
            RunConfig(model="ga_ecbm", no_gate=True, stop_gradient=True)


if __name__ == "__main__":
    unittest.main()
