import unittest
import warnings

import torch

from experiments.run_blackbox_efficientnet_b0_paper import (LEARNING_RATE, SCHEDULER_STEP, STOP_EPOCH, StandardModel,
                                                            learning_rate_after, train_one_epoch)


def _batch(size=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return {"image": torch.randn(size, 16, generator=generator), "label": torch.randint(0, 2, (size,), generator=generator)}


class StandardModelTest(unittest.TestCase):
    def test_schedule_matches_author_steplr_with_stop_epoch(self):
        self.assertEqual(STOP_EPOCH, 40)
        parameter = torch.nn.Parameter(torch.zeros(1))
        author = torch.optim.SGD([parameter], lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.StepLR(author, step_size=SCHEDULER_STEP, gamma=0.1)
        ours = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LEARNING_RATE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for epoch in range(100):
                self.assertAlmostEqual(ours.param_groups[0]["lr"], author.param_groups[0]["lr"], places=12, msg=epoch)
                if epoch <= STOP_EPOCH:
                    scheduler.step(epoch)                    # train.py: scheduler.step(epoch) at the end of the epoch
                    ours.param_groups[0]["lr"] = learning_rate_after(epoch)
        self.assertAlmostEqual(ours.param_groups[0]["lr"], 1e-4, places=12)

    def test_accumulation_gives_the_full_batch_gradient(self):
        grads, stats = [], []
        for accumulate in (1, 4):
            torch.manual_seed(0)
            model = StandardModel(backbone="none", in_features=16, dropout=0.0)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            stats.append(train_one_epoch(model, [_batch()], optimizer, torch.device("cpu"), accumulate))
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        self.assertAlmostEqual(stats[0]["loss"], stats[1]["loss"], places=5)
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-6))

    def test_head_init_is_truncated_normal(self):
        torch.manual_seed(0)
        weight = StandardModel(backbone="none", in_features=1280).fc.weight.detach()
        self.assertLessEqual(float(weight.abs().max()), 0.2 + 1e-6)
        self.assertAlmostEqual(float(weight.std()), 0.1 * 0.8796, delta=0.004)


if __name__ == "__main__":
    unittest.main()
