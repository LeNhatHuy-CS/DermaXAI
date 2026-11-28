import unittest

import torch
import torch.nn.functional as F

from experiments.run_ecbm_efficientnet_b0_paper import author_loss, train_one_epoch
from src.ecbm import CategoricalECBM, perturb_concepts

NAMES = ["pigment_network", "streaks", "pigmentation", "regression_structures", "dots_and_globules",
         "blue_whitish_veil", "vascular_structures"]
COUNTS = dict(zip(NAMES, [3, 3, 5, 4, 3, 2, 8]))


def _model(seed=0):
    torch.manual_seed(seed)
    return CategoricalECBM(NAMES, COUNTS, 2, pretrained=False, backbone="none", in_features=16, hidden_dim=8,
                           dropout=0.0)


def _batch(size=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return {"image": torch.randn(size, 16, generator=generator),
            "label": torch.randint(0, 2, (size,), generator=generator),
            "concept_indices": torch.stack([torch.randint(0, c, (size,), generator=generator)
                                            for c in COUNTS.values()], 1)}


class AuthorLossTest(unittest.TestCase):
    def test_concept_and_global_losses_use_perturbed_concepts(self):
        model, batch = _model().train(), _batch()
        torch.manual_seed(3)
        perturbed = perturb_concepts(batch["concept_indices"], model.state_counts, 0.2, 0.2)
        self.assertGreater(int((perturbed != batch["concept_indices"]).any(1).sum()), 0)
        _, parts = author_loss(model, batch["image"], perturbed, batch["label"], (3.0, 1.0, 1.0))
        features = model.extract_features(batch["image"])
        expected_concept = sum(F.cross_entropy(-e, perturbed[:, g]) for g, e in enumerate(model.concept_energies(features)))
        expected_global = F.cross_entropy(-model.global_class_energies(perturbed), batch["label"])
        self.assertAlmostEqual(parts["concept"], float(expected_concept), places=5)
        self.assertAlmostEqual(parts["global"], float(expected_global), places=5)

    def test_accumulation_gives_the_full_batch_gradient(self):
        grads = []
        for accumulate in (1, 4):
            model = _model()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)   # lr 0: keep the weights, read the gradient
            torch.manual_seed(5)
            losses = train_one_epoch(model, [_batch()], optimizer, torch.device("cpu"), accumulate)
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
            if accumulate == 1:
                reference_loss = losses["total"]
            else:
                self.assertAlmostEqual(losses["total"], reference_loss, places=5)
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
