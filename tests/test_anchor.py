import tempfile
import unittest
from pathlib import Path

import torch

from forecasting.anchor import build_anchor_model, load_anchor_checkpoint, state_hash
from forecasting.export import predict_original
from forecasting.data import TargetScaler
from forecasting.losses import gaussian_nll
from forecasting.models import ModelConfig


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(input_length=8, n_features=7, horizon=3, patch_length=2,
                                  d_model=8, n_heads=2, n_layers=1, dim_feedforward=16, dropout=0.)

    def test_identical_initial_weights_and_parameter_counts(self):
        hashes, counts = [], []
        for variant in ("absolute", "output_anchor", "relative_anchor"):
            torch.manual_seed(0)
            model = build_anchor_model(variant, self.config)
            hashes.append(state_hash(model))
            counts.append(sum(p.numel() for p in model.parameters()))
        self.assertEqual(len(set(hashes)), 1)
        self.assertEqual(len(set(counts)), 1)

    def test_output_only_anchor_adds_last_value_and_keeps_variance(self):
        torch.manual_seed(0)
        base = build_anchor_model("absolute", self.config).eval()
        anchored = build_anchor_model("output_anchor", self.config).eval()
        anchored.load_state_dict(base.state_dict())
        x = torch.randn(2, 8, 7)
        a, b = base(x), anchored(x)
        torch.testing.assert_close(b["mean"], a["mean"]+x[:, -1, -1:])
        torch.testing.assert_close(b["variance"], a["variance"])

    def test_relative_model_is_ot_translation_equivariant_without_changing_loads(self):
        model = build_anchor_model("relative_anchor", self.config).eval()
        x = torch.randn(2, 8, 7)
        shifted = x.clone()
        shifted[:, :, -1] += 5.
        a, b = model(x), model(shifted)
        torch.testing.assert_close(b["mean"], a["mean"]+5., atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b["variance"], a["variance"], atol=1e-5, rtol=1e-5)

    def test_centering_is_ot_only_and_does_not_mutate_input(self):
        model = build_anchor_model("relative_anchor", self.config).eval()
        x = torch.randn(2, 8, 7)
        original = x.clone()
        observed = []
        hook = model.backbone.register_forward_pre_hook(lambda _, args: observed.append(args[0].detach().clone()))
        model(x)
        hook.remove()
        torch.testing.assert_close(x, original)
        torch.testing.assert_close(observed[0][:, :, :-1], x[:, :, :-1])
        torch.testing.assert_close(observed[0][:, :, -1], x[:, :, -1]-x[:, -1, -1:])
        torch.testing.assert_close(observed[0][:, -1, -1], torch.zeros(2))

    def test_zero_residual_equals_persistence_in_original_units(self):
        model = build_anchor_model("relative_anchor", self.config).eval()
        with torch.no_grad():
            model.head.weight[0::2].zero_()
            model.head.bias[0::2].zero_()
        x = torch.randn(2, 8, 7)
        scaler = TargetScaler(17., 8.)
        output = predict_original(model, x, scaler)
        expected = scaler.inverse(x[:, -1, -1:]).expand(2, 3)
        torch.testing.assert_close(output["mean"], expected)

    def test_nll_for_absolute_and_residual_targets_is_identical(self):
        last, delta, y = torch.randn(2, 1), torch.randn(2, 3), torch.randn(2, 3)
        variance = torch.ones(2, 3)
        torch.testing.assert_close(gaussian_nll(last+delta, variance, y),
                                   gaussian_nll(delta, variance, y-last))

    def test_anchor_gradients_and_checkpoint_round_trip(self):
        for variant in ("output_anchor", "relative_anchor"):
            model = build_anchor_model(variant, self.config)
            x, y = torch.randn(2, 8, 7), torch.randn(2, 3)
            output = model(x)
            gaussian_nll(output["mean"], output["variance"], y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            model.eval()
            before = model(x)
            with tempfile.TemporaryDirectory() as folder:
                from dataclasses import asdict
                path = Path(folder)/"model.pt"
                torch.save({"variant": variant, "model_config": asdict(self.config),
                            "state_dict": model.state_dict()}, path)
                restored, _ = load_anchor_checkpoint(path)
                for key, value in before.items():
                    torch.testing.assert_close(restored(x)[key], value)


if __name__ == "__main__":
    unittest.main()
