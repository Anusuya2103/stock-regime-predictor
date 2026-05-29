"""
HMM-Gated Bidirectional LSTM for financial forecasting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import numpy as np
from loguru import logger

class HMMGatedBiLSTM(nn.Module):
    """
    HMM-Gated Bidirectional LSTM model that adapts to market regimes
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_regimes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
        gate_type: str = 'multiplicative',
        use_attention: bool = False
    ):
        """
        Initialize HMM-Gated BiLSTM model
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension of LSTM
            num_layers: Number of LSTM layers
            num_regimes: Number of market regimes
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
            gate_type: Type of gating mechanism
            use_attention: Whether to use attention mechanism
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_regimes = num_regimes
        self.bidirectional = bidirectional
        self.gate_type = gate_type
        self.use_attention = use_attention
        
        # Determine LSTM output dimension
        self.lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Feature extraction layer
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Simple gate (no complex dependencies for now)
        self.regime_gate = nn.Sequential(
            nn.Linear(num_regimes, self.lstm_output_dim),
            nn.Sigmoid()
        )
        
        # Optional attention
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(self.lstm_output_dim, self.lstm_output_dim),
                nn.Tanh(),
                nn.Linear(self.lstm_output_dim, 1)
            )
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(self.lstm_output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Forward pass through the model
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
            regime_probs: Regime probabilities [batch_size, num_regimes]
            return_attention: Whether to return attention weights
            
        Returns:
            Predictions and optional attention weights
        """
        # Extract features
        x = self.feature_extractor(x)
        
        # Pass through LSTM
        lstm_out, _ = self.lstm(x)
        
        # Get the last timestep's output
        last_output = lstm_out[:, -1, :]
        
        # Apply regime gating if regime probabilities are provided
        if regime_probs is not None:
            gates = self.regime_gate(regime_probs)
            gated_output = last_output * gates
        else:
            gated_output = last_output
        
        # Apply attention if enabled
        if self.use_attention:
            attention_scores = self.attention(lstm_out)
            attention_weights = F.softmax(attention_scores, dim=1)
            attended_output = torch.sum(lstm_out * attention_weights, dim=1)
            combined_output = gated_output + attended_output
            output = self.output_layers(combined_output)
        else:
            output = self.output_layers(gated_output)
        
        if return_attention:
            return output, {'gated_output': gated_output}
        
        return output
