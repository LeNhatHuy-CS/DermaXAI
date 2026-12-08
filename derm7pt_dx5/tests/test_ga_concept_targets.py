"""concept_targets của GA-ECBM: "perturbed" cho ba loss thêm dùng đúng tensor concept đã xáo trộn của loss nền."""
import unittest

import torch
import torch.nn as nn

from dx5.config import RunConfig
from dx5.models import GAECBM
from dx5.models.energy import perturb_concepts
from dx5.schema import STATE_COUNTS
from dx5.trainers.ga_ecbm import draw_interventions, ga_loss


class FlattenBackbone(nn.Module):
    def forward(self, x):
        return x


def setup(seed=0):
    torch.manual_seed(seed)
    model = GAECBM(FlattenBackbone(), 48, hidden_dim=16).double().eval()      # eval: dropout tắt, so sánh tất định
    images = torch.randn(64, 48, dtype=torch.double)
    labels = torch.randint(0, 5, (64,))
    clean = torch.stack([torch.randint(k, (64,)) for k in STATE_COUNTS], 1)
    perturbed = perturb_concepts(clean, STATE_COUNTS, 0.2, 0.2)
    draws = draw_interventions(64, len(STATE_COUNTS))
    return model, images, labels, clean, perturbed, draws


class ConceptTargetsTest(unittest.TestCase):
    def test_config(self):
        cfg = RunConfig("ga_ecbm", concept_targets="perturbed")
        self.assertEqual(cfg.run_group, "ga_ecbm_pert_efficientnet_b3_isic_512_bestf1_paper")
        self.assertEqual(RunConfig("ga_ecbm").run_group, "ga_ecbm_efficientnet_b3_isic_512_bestf1_paper")
        with self.assertRaises(ValueError):
            RunConfig("ecbm", concept_targets="perturbed")                    # chỉ cho ga_ecbm
        with self.assertRaises(ValueError):
            RunConfig("ga_ecbm", concept_targets="perturbed", extra_loss_weight=0.5)   # mỗi lượt một thay đổi
        with self.assertRaises(ValueError):
            RunConfig("ga_ecbm", concept_targets="noisy")

    def test_perturbed_mode_feeds_the_perturbed_tensor_to_every_added_loss(self):
        model, images, labels, clean, perturbed, draws = setup()
        self.assertTrue((perturbed != clean).any())
        weights = (3.0, 1.0, 1.0)
        total_p, parts_p, _ = ga_loss(model, images, perturbed, clean, labels, draws, weights,
                                      concept_targets="perturbed")
        # Đưa chính tensor xáo trộn vào chỗ concept sạch ở bản gốc: phải ra đúng cùng loss
        total_ref, parts_ref, _ = ga_loss(model, images, perturbed, perturbed, labels, draws, weights)
        self.assertEqual(float(total_p), float(total_ref))
        self.assertEqual(parts_p, parts_ref)
        # Bản gốc (concept sạch) khác ở các loss thêm, giống ở loss nền
        total_c, parts_c, _ = ga_loss(model, images, perturbed, clean, labels, draws, weights)
        self.assertNotEqual(parts_c["joint"], parts_p["joint"])
        for key in ("class", "concept", "global"):
            self.assertEqual(parts_c[key], parts_p[key])

    def test_default_is_the_original_ga_loss(self):
        model, images, labels, clean, perturbed, draws = setup(1)
        a = ga_loss(model, images, perturbed, clean, labels, draws, (3.0, 1.0, 1.0))
        b = ga_loss(model, images, perturbed, clean, labels, draws, (3.0, 1.0, 1.0), concept_targets="clean")
        self.assertEqual(float(a[0]), float(b[0]))


if __name__ == "__main__":
    unittest.main()
