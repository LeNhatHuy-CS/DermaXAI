"""Kiểm engine posterior chính xác của derm7pt_dx5/posthoc/exact.py (không cần dữ liệu hay GPU)."""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "posthoc"))

from dx5.models.ecbm import ECBM  # noqa: E402
from dx5.models.ga_ecbm import GAECBM  # noqa: E402
from exact import (additive_table, brute_force_posterior, concept_energy_sum, ecbm_table,  # noqa: E402
                   enumerate_combos, exact_posterior)

STATES = [2, 3, 2]
CLASSES = 3


def random_energies(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    e_class = torch.randn(n, CLASSES, generator=g, dtype=torch.float64) * 2
    e_concepts = [torch.randn(n, k, generator=g, dtype=torch.float64) * 2 for k in STATES]
    values = torch.stack([torch.randint(k, (n,), generator=g) for k in STATES], 1)
    return e_class, e_concepts, values


class ExactPosteriorTest(unittest.TestCase):
    def test_row_normalised_table_is_a_conditional(self):
        torch.manual_seed(0)
        model = ECBM(nn.Identity(), 8, state_counts=STATES, num_classes=CLASSES).eval()
        combos = enumerate_combos(STATES)
        table = ecbm_table(model, combos, row_normalize=True)
        self.assertEqual(tuple(table.shape), (2 * 3 * 2, CLASSES))
        self.assertTrue(torch.allclose(torch.logsumexp(table, 1), torch.zeros(len(combos), dtype=torch.float64),
                                       atol=1e-10))

    def test_vectorised_equals_brute_force(self):
        e_class, e_concepts, values = random_energies()
        combos = enumerate_combos(STATES)
        g = torch.Generator().manual_seed(1)
        table = torch.randn(len(combos), CLASSES, generator=g, dtype=torch.float64)
        lookup = {tuple(c.tolist()): table[i] for i, c in enumerate(combos)}
        concept_sum = concept_energy_sum(e_concepts, combos)
        for weights in ((1.0, 1.0, 1.0), (0.3, 1.0, 3.0)):
            for groups in ((), (0,), (1, 2), (0, 1, 2)):
                log_p, marg = exact_posterior(e_class, concept_sum, table, combos, weights, groups, values, STATES)
                ref_p, ref_m = brute_force_posterior(e_class, e_concepts, lambda c: lookup[c], weights, groups, values,
                                                     STATES)
                self.assertTrue(torch.allclose(log_p, ref_p, atol=1e-9), (weights, groups))
                for a, b in zip(marg, ref_m):
                    self.assertTrue(torch.allclose(a, b, atol=1e-9), (weights, groups))
                for g_, v in zip(groups, values.T[list(groups)] if groups else []):
                    self.assertTrue(torch.allclose(marg[g_][torch.arange(len(v)), v], torch.ones(len(v),
                                                                                             dtype=torch.float64)))

    def test_additive_table_reproduces_ga_closed_form(self):
        """Với bảng cộng tính và trọng số (w(k), 1, 1), engine phải khớp đúng posterior dạng đóng của GA-ECBM."""
        torch.manual_seed(0)
        model = GAECBM(nn.Identity(), 8, state_counts=STATES, num_classes=CLASSES).double().eval()
        with torch.no_grad():
            for t in model.theta:
                t.copy_(torch.randn_like(t))
            model.label_bias.copy_(torch.randn_like(model.label_bias))
            model.gate_steps.copy_(torch.randn_like(model.gate_steps))
        e_class, e_concepts, values = random_energies(seed=3)
        combos = enumerate_combos(STATES)
        table = additive_table(list(model.theta), model.label_bias, combos)
        concept_sum = concept_energy_sum(e_concepts, combos)
        for groups in ((), (1,), (0, 2), (0, 1, 2)):
            w = model.gate(torch.tensor([len(groups)])).expand(len(e_class)).detach()
            mask = torch.zeros(len(e_class), len(STATES), dtype=torch.bool)
            mask[:, list(groups)] = True
            with torch.no_grad():
                ga_log_p, ga_marg = model.posterior_from_energies(e_class, e_concepts, mask, values, w)
            log_p, marg = exact_posterior(e_class, concept_sum, table, combos, (w, 1.0, 1.0), groups, values, STATES)
            self.assertTrue(torch.allclose(log_p, ga_log_p, atol=1e-8), groups)
            for a, b in zip(marg, ga_marg):
                self.assertTrue(torch.allclose(a, b, atol=1e-8), groups)


if __name__ == "__main__":
    unittest.main()
