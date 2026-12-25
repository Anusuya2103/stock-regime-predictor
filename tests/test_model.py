"""Tests for the HMMGatedBiLSTM model and baseline models.

All tests run on CPU with small synthetic tensors.
"""

import numpy as np
import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.neural.hmm_gated_bilstm import HMMGatedBiLSTM
from src.models.neural.baseline_models import VanillaLSTM, LSTMMultimodal, TransformerBaseline
from src.models.neural.model_factory import ModelFactory


# ── Shared dimensions ─────────────────────────────────────────────────────────
INPUT_DIM  = 19
SEQ_LEN    = 30
BATCH_SIZE = 8
N_REGIMES  = 3
HIDDEN_DIM = 32   # small for test speed


@pytest.fixture
def x_batch():
    torch.manual_seed(0)
    return torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM)


@pytest.fixture
def regime_probs():
    torch.manual_seed(1)
    r = torch.rand(BATCH_SIZE, N_REGIMES)
    return r / r.sum(dim=1, keepdim=True)   # normalise to probabilities


# ─────────────────────────────────────────────────────────────────────────────
# HMMGatedBiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class TestHMMGatedBiLSTM:

    @pytest.fixture
    def model(self):
        return HMMGatedBiLSTM(
            input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
            num_layers=1, num_regimes=N_REGIMES,
            dropout=0.0, bidirectional=True,
            gate_type="multiplicative", use_attention=False,
        )

    def test_output_shape_no_regime(self, model, x_batch):
        out = model(x_batch)
        assert out.shape == (BATCH_SIZE, 1)

    def test_output_shape_with_regime(self, model, x_batch, regime_probs):
        out = model(x_batch, regime_probs)
        assert out.shape == (BATCH_SIZE, 1)

    def test_output_is_finite(self, model, x_batch, regime_probs):
        out = model(x_batch, regime_probs)
        assert torch.isfinite(out).all()

    def test_return_internals(self, model, x_batch, regime_probs):
        pred, internals = model(x_batch, regime_probs, return_internals=True)
        assert pred.shape == (BATCH_SIZE, 1)
        assert "gate" in internals
        assert "gated" in internals

    def test_additive_gate(self, x_batch, regime_probs):
        model = HMMGatedBiLSTM(
            input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
            num_layers=1, num_regimes=N_REGIMES,
            dropout=0.0, gate_type="additive",
        )
        out = model(x_batch, regime_probs)
        assert out.shape == (BATCH_SIZE, 1)

    def test_attention_enabled(self, x_batch, regime_probs):
        model = HMMGatedBiLSTM(
            input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
            num_layers=1, num_regimes=N_REGIMES,
            dropout=0.0, use_attention=True,
        )
        pred, internals = model(x_batch, regime_probs, return_internals=True)
        assert pred.shape == (BATCH_SIZE, 1)
        assert "attention_weights" in internals

    def test_invalid_gate_type(self):
        with pytest.raises(ValueError, match="gate_type"):
            HMMGatedBiLSTM(
                input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                gate_type="unknown",
            )

    def test_unidirectional(self, x_batch):
        model = HMMGatedBiLSTM(
            input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
            num_layers=1, num_regimes=N_REGIMES,
            dropout=0.0, bidirectional=False,
        )
        out = model(x_batch)
        assert out.shape == (BATCH_SIZE, 1)

    def test_gradient_flows(self, model, x_batch, regime_probs):
        """Ensure gradients propagate to the first layer."""
        x_batch = x_batch.requires_grad_(True)
        out = model(x_batch, regime_probs)
        loss = out.sum()
        loss.backward()
        assert x_batch.grad is not None
        assert torch.isfinite(x_batch.grad).all()

    def test_regime_modulation_changes_output(self, model, x_batch):
        """Different regime inputs should produce different outputs."""
        low_vol  = torch.zeros(BATCH_SIZE, N_REGIMES); low_vol[:, 0]  = 1.0
        high_vol = torch.zeros(BATCH_SIZE, N_REGIMES); high_vol[:, 2] = 1.0
        with torch.no_grad():
            out_low  = model(x_batch, low_vol)
            out_high = model(x_batch, high_vol)
        assert not torch.allclose(out_low, out_high), \
            "Regime gating has no effect — check gate implementation."


# ─────────────────────────────────────────────────────────────────────────────
# Baseline models
# ─────────────────────────────────────────────────────────────────────────────

class TestBaselineModels:

    def test_vanilla_lstm_shape(self, x_batch):
        m = VanillaLSTM(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_layers=1, dropout=0.0)
        out = m(x_batch)
        assert out.shape == (BATCH_SIZE, 1)

    def test_vanilla_lstm_ignores_regime(self, x_batch, regime_probs):
        m = VanillaLSTM(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_layers=1, dropout=0.0)
        out = m(x_batch, regime_probs)
        assert out.shape == (BATCH_SIZE, 1)

    def test_lstm_multimodal_shape(self, x_batch, regime_probs):
        m = LSTMMultimodal(input_dim=INPUT_DIM, regime_dim=N_REGIMES,
                           hidden_dim=HIDDEN_DIM, num_layers=1, dropout=0.0)
        out = m(x_batch, regime_probs)
        assert out.shape == (BATCH_SIZE, 1)

    def test_transformer_baseline_shape(self, x_batch):
        m = TransformerBaseline(input_dim=INPUT_DIM, d_model=HIDDEN_DIM,
                                nhead=4, num_layers=1, dropout=0.0)
        out = m(x_batch)
        assert out.shape == (BATCH_SIZE, 1)


# ─────────────────────────────────────────────────────────────────────────────
# ModelFactory
# ─────────────────────────────────────────────────────────────────────────────

class TestModelFactory:

    @pytest.mark.parametrize("model_type", [
        "hmm_gated_bilstm", "vanilla_lstm", "transformer",
    ])
    def test_factory_creates_model(self, model_type, x_batch):
        cfg = {"hidden_dim": HIDDEN_DIM, "num_layers": 1, "dropout": 0.0,
               "bidirectional": True, "gate_type": "multiplicative",
               "use_attention": False, "d_model": HIDDEN_DIM, "nhead": 4}
        model = ModelFactory.create_model(
            model_type=model_type,
            input_dim=INPUT_DIM,
            config=cfg,
            num_regimes=N_REGIMES,
        )
        assert model is not None
        out = model(x_batch)
        assert out.shape == (BATCH_SIZE, 1)

    def test_factory_lstm_multimodal(self, x_batch, regime_probs):
        """LSTMMultimodal requires regime_probs — test it separately."""
        cfg = {"hidden_dim": HIDDEN_DIM, "num_layers": 1, "dropout": 0.0}
        model = ModelFactory.create_model(
            model_type="lstm_multimodal",
            input_dim=INPUT_DIM,
            config=cfg,
            num_regimes=N_REGIMES,
        )
        assert model is not None
        out = model(x_batch, regime_probs)
        assert out.shape == (BATCH_SIZE, 1)

    def test_factory_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            ModelFactory.create_model("does_not_exist", INPUT_DIM, {})
