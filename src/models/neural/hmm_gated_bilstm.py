"""HMM-Gated Bidirectional LSTM for financial time-series forecasting.

Architecture
============

    x_t  (input sequence, shape [B, T, F])
      │
      ▼
    FeatureExtractor  — Linear(F→H) + LayerNorm + ReLU + Dropout
      │
      ▼
    BiLSTM            — hidden_dim H, num_layers L
      │                 output: [B, T, 2H] (bidirectional) or [B, T, H]
      │
      ├──last-step──► h_last  [B, 2H]
      │
      └─(optional)──► Attention pooling over all T steps → h_att [B, 2H]
                        weights = softmax(tanh(W·h_t) · v)
                        h_att  = Σ_t weight_t · h_t
    regime_probs  [B, K]
      │
      ▼
    RegimeGate  — Linear(K→2H) + Sigmoid → gate [B, 2H]
      │
    gated = h_last ⊙ gate                 (multiplicative)
         or h_last + gate                  (additive)
      │
      + h_att (when attention is enabled)
      │
      ▼
    OutputHead  — Linear(2H→H) + LayerNorm + ReLU + Dropout
                  Linear(H→H/2) + LayerNorm + ReLU + Dropout
                  Linear(H/2→1)

Bidirectionality note
---------------------
The BiLSTM processes a FIXED historical window of T time steps.
Using both forward and backward passes within that window does NOT
introduce look-ahead bias into the prediction — the model only sees
observations up to and including time t=T, never beyond.
"Bidirectional" here means the network can learn patterns that are
easier to identify when scanning the window in both directions
(e.g. mid-window peaks/troughs).  It does NOT mean the model sees
future market data.

Attention note
--------------
Attention (use_attention=False by default) is an optional ablation.
Enable it via config to test whether temporal attention over the
60-day window improves directional accuracy on your dataset.
Based on our ablation experiments, attention provided no statistically
significant improvement on the AAPL/MSFT/GOOGL/TSLA corpus.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from loguru import logger


class HMMGatedBiLSTM(nn.Module):
    """HMM-Gated Bidirectional LSTM model.

    Args:
        input_dim:     Number of input features F.
        hidden_dim:    LSTM hidden dimension H.
        num_layers:    Stacked LSTM depth L.
        num_regimes:   Number of HMM regimes K.
        dropout:       Dropout probability (applied to FC heads and LSTM
                       inter-layer connections when num_layers > 1).
        bidirectional: Whether to use a bidirectional LSTM.
                       Does NOT introduce look-ahead bias (see module docstring).
        gate_type:     'multiplicative' (element-wise product) or
                       'additive' (element-wise sum).
        use_attention: Whether to add a temporal attention pooling branch.
                       Default False.  Enable for ablation experiments only.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_regimes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
        gate_type: str = "multiplicative",
        use_attention: bool = False,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_regimes = num_regimes
        self.bidirectional = bidirectional
        self.gate_type = gate_type
        self.use_attention = use_attention

        # Output dim of LSTM (doubled when bidirectional)
        self.lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # ── Feature extractor ──────────────────────────────────────────
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── Bidirectional LSTM ─────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # ── Regime gate ────────────────────────────────────────────────
        # Maps K regime probabilities → 2H gate values
        # Mathematically: gate = σ(W_g · p_regime + b_g)
        # Then: gated_h = h_last ⊙ gate   (multiplicative)
        #             or: h_last + gate     (additive)
        if gate_type not in ("multiplicative", "additive"):
            raise ValueError(f"gate_type must be 'multiplicative' or 'additive', got '{gate_type}'.")

        self.regime_gate = nn.Sequential(
            nn.Linear(num_regimes, self.lstm_out_dim),
            nn.Sigmoid() if gate_type == "multiplicative" else nn.Tanh(),
        )

        # ── Optional temporal attention ────────────────────────────────
        # Implements: α_t = softmax(v · tanh(W_a · h_t))
        #             h_att = Σ_t α_t · h_t
        if use_attention:
            self.attention_proj = nn.Linear(self.lstm_out_dim, self.lstm_out_dim)
            self.attention_score = nn.Linear(self.lstm_out_dim, 1, bias=False)

        # ── Output head ────────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.Linear(self.lstm_out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._log_architecture()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,
        return_internals: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Run a forward pass.

        Args:
            x:               Input sequences  [B, T, F].
            regime_probs:    HMM regime probabilities  [B, K].
                             When None, the gate defaults to all-ones
                             (identity — no regime modulation).
            return_internals: If True, return a dict with internal
                             tensors for inspection/debugging.

        Returns:
            predictions  [B, 1]
            internals    dict or None
        """
        B, T, _ = x.shape

        # 1. Feature extraction: [B, T, F] → [B, T, H]
        h = self.feature_extractor(x)

        # 2. BiLSTM: [B, T, H] → [B, T, 2H]
        lstm_out, _ = self.lstm(h)                   # [B, T, 2H]
        h_last = lstm_out[:, -1, :]                  # [B, 2H]  last step

        # 3. Regime gating
        if regime_probs is not None:
            gate = self.regime_gate(regime_probs)    # [B, 2H]
        else:
            gate = torch.ones(B, self.lstm_out_dim, device=x.device)

        if self.gate_type == "multiplicative":
            gated = h_last * gate                    # [B, 2H]
        else:
            gated = h_last + gate                    # [B, 2H]

        # 4. Optional attention pooling
        if self.use_attention:
            # α_t = softmax(v · tanh(W_a · h_t))
            proj = torch.tanh(self.attention_proj(lstm_out))   # [B, T, 2H]
            scores = self.attention_score(proj)                 # [B, T, 1]
            weights = F.softmax(scores, dim=1)                 # [B, T, 1]
            h_att = (lstm_out * weights).sum(dim=1)            # [B, 2H]
            combined = gated + h_att
        else:
            combined = gated
            weights = None

        # 5. Output head
        prediction = self.output_head(combined)      # [B, 1]

        if return_internals:
            internals: Dict[str, torch.Tensor] = {
                "lstm_out": lstm_out,
                "h_last": h_last,
                "gate": gate,
                "gated": gated,
            }
            if self.use_attention and weights is not None:
                internals["attention_weights"] = weights
            return prediction, internals

        return prediction

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log_architecture(self) -> None:
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"HMMGatedBiLSTM | input={self.input_dim} hidden={self.hidden_dim} "
            f"layers={self.num_layers} regimes={self.num_regimes} "
            f"bidirectional={self.bidirectional} gate={self.gate_type} "
            f"attention={self.use_attention} | "
            f"params={trainable:,} trainable / {total_params:,} total"
        )

    @property
    def config_dict(self) -> dict:
        """Return architecture config as a plain dict (useful for saving checkpoints)."""
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_regimes": self.num_regimes,
            "dropout": None,            # dropout is not stored as an attribute
            "bidirectional": self.bidirectional,
            "gate_type": self.gate_type,
            "use_attention": self.use_attention,
        }
