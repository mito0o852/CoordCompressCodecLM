"""Check Muon parameter coverage and the full-corpus BPB loss denominator."""

import unittest

import torch
from torch.nn import functional as F

from coordcompresscodeclm import ModelConfig, TrainConfig
from coordcompresscodeclm.model import CausalTransformer
from coordcompresscodeclm.training import evaluate_loss, make_optimizers


class OptimizerComparisonTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "optional Muon optimizer unavailable")
    def test_muon_and_adamw_cover_every_parameter_once_and_update_both(self):
        torch.manual_seed(31)
        model = CausalTransformer(32, ModelConfig(
            context_length=8, d_model=16, n_heads=4, n_layers=1,
        ))
        optimizers = make_optimizers(model, TrainConfig(optimizer="muon"))
        assigned = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(assigned), len(set(map(id, assigned))))
        self.assertEqual(set(map(id, assigned)), set(map(id, model.parameters())))
        self.assertIsInstance(optimizers[0], torch.optim.AdamW)
        self.assertIsInstance(optimizers[1], torch.optim.Muon)
        expected = {id(p) for name, p in model.named_parameters() if name.startswith("blocks.") and p.ndim == 2}
        self.assertEqual({id(p) for g in optimizers[1].param_groups for p in g["params"]}, expected)
        before = [p.detach().clone() for p in assigned]
        x = torch.arange(8).reshape(1, 8)
        F.cross_entropy(model(x).reshape(-1, 32), (x + 1).reshape(-1)).backward()
        for optimizer in optimizers:
            optimizer.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in assigned))
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, assigned)))

    def test_full_validation_counts_the_short_final_window(self):
        class ToyModel(torch.nn.Module):
            def forward(self, token_ids):
                return torch.stack((torch.zeros_like(token_ids).float(), token_ids.float() * 2), dim=-1)

        model = ToyModel()
        stream = [0, 1] * 6
        expected = F.cross_entropy(
            model(torch.tensor([stream[:-1]])).reshape(-1, 2),
            torch.tensor(stream[1:]),
        ).item()
        actual = evaluate_loss(model, stream, context_length=8, batch_size=2, device=torch.device("cpu"))
        self.assertAlmostEqual(actual, expected, places=6)


if __name__ == "__main__":
    unittest.main()
