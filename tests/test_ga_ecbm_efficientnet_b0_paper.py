import unittest

import torch

from experiments.run_ecbm_efficientnet_b0_paper import author_loss
from experiments.run_ga_ecbm_efficientnet_b0_paper import draw_interventions, ga_loss, train_one_epoch
from src.ecbm import exact_inference, perturb_concepts
from src.ga_ecbm import GatedAdditiveECBM

NAMES = ["pigment_network", "streaks", "pigmentation", "regression_structures", "dots_and_globules",
         "blue_whitish_veil", "vascular_structures"]
COUNTS = dict(zip(NAMES, [3, 3, 5, 4, 3, 2, 8]))


def _model(seed=0):
    torch.manual_seed(seed)
    model = GatedAdditiveECBM(NAMES, COUNTS, 2, pretrained=False, backbone="none", in_features=16, hidden_dim=8,
                              dropout=0.0)
    with torch.no_grad():
        for theta in model.theta:
            theta.normal_()
        model.label_bias.normal_()
    return model


def _batch(size=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return {"image": torch.randn(size, 16, generator=generator),
            "label": torch.randint(0, 2, (size,), generator=generator),
            "concept_indices": torch.stack([torch.randint(0, c, (size,), generator=generator)
                                            for c in COUNTS.values()], 1)}


class GALossTest(unittest.TestCase):
    def test_official_terms_equal_the_ecbm_runner_and_added_terms_match_enumeration(self):
        model, batch = _model().train(), _batch(6)
        images, labels, clean = batch["image"], batch["label"], batch["concept_indices"]
        torch.manual_seed(3)
        perturbed = perturb_concepts(clean, model.state_counts, 0.5, 0.5)
        draws = draw_interventions(6, 7)
        draws["drop"] = torch.tensor([True, False, True, False, False, True])
        total, parts, _ = ga_loss(model, images, perturbed, clean, labels, draws)
        official, reference = author_loss(model, images, perturbed, labels, (3.0, 1.0, 1.0))
        for key in ("class", "concept", "global"):
            self.assertAlmostEqual(parts[key], reference[key], places=5)

        features = model.extract_features(images)
        with torch.no_grad():
            marginal = exact_inference(model, features, (1.0, 1.0, 1.0))
            joint = -marginal["class_probabilities"][torch.arange(6), labels].log().mean()
            joint = joint - sum(p[torch.arange(6), clean[:, g]].log().mean()
                                for g, p in enumerate(marginal["concept_probabilities"])) / 7

            def verified_nll(mask):
                losses = []
                for b in range(6):
                    w = 0.0 if draws["drop"][b] else float(model.gate(mask[b].sum()))
                    clamp = {g: clean[b:b + 1, g] for g in range(7) if mask[b, g]}
                    p = exact_inference(model, features[b:b + 1], (w, 1.0, 1.0), clamp or None)["class_probabilities"]
                    losses.append(-p[0, labels[b]].log())
                return torch.stack(losses)

            loss_int, loss_more = verified_nll(draws["mask"]), verified_nll(draws["mask_more"])
        self.assertTrue(bool((draws["mask_more"].sum(1) >= draws["mask"].sum(1)).all()))
        self.assertAlmostEqual(parts["joint"], float(joint), places=4)
        self.assertAlmostEqual(parts["int"], float(loss_int.mean()), places=4)
        self.assertAlmostEqual(parts["mono"], float(torch.relu(loss_more - loss_int).mean()), places=4)
        expected = float(official.detach()) + float(joint) + float(loss_int.mean()) + float(torch.relu(loss_more - loss_int).mean())
        self.assertAlmostEqual(float(total), expected, places=4)

    def test_accumulation_gives_the_full_batch_gradient(self):
        grads, losses = [], []
        for accumulate in (1, 4):
            model = _model()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)   # lr 0: keep the weights, read the gradient
            torch.manual_seed(5)
            losses.append(train_one_epoch(model, [_batch()], optimizer, torch.device("cpu"), accumulate))
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
        for key in ("total", "joint", "int", "mono", "posterior_accuracy"):
            self.assertAlmostEqual(losses[0][key], losses[1][key], places=5)
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-6))
        self.assertGreater(float(grads[0].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
