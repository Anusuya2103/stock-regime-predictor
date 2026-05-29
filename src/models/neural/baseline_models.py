"""
Baseline models for comparison
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple

class VanillaLSTM(nn.Module):
    """
    Standard LSTM model without regime gating
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        """
        Initialize Vanilla LSTM
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output dimension
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, x: torch.Tensor, regime_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
            regime_probs: Optional regime probabilities (ignored for baseline)
            
        Returns:
            Predictions [batch_size, 1]
        """
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.output_layers(last_output)
        
        return output


class LSTMMultimodal(nn.Module):
    """
    LSTM with explicit regime features (not gated)
    """
    
    def __init__(
        self,
        input_dim: int,
        regime_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize LSTM with regime features
        
        Args:
            input_dim: Number of input features
            regime_dim: Number of regime features (e.g., regime probabilities)
            hidden_dim: Hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()
        
        # Combine features with regime information
        self.feature_combiner = nn.Sequential(
            nn.Linear(input_dim + regime_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
            regime_probs: Regime features [batch_size, regime_dim]
            
        Returns:
            Predictions [batch_size, 1]
        """
        batch_size, seq_len, _ = x.shape
        
        if regime_probs is not None:
            # Repeat regime features for each timestep
            regime_features = regime_probs.unsqueeze(1).repeat(1, seq_len, 1)
            # Combine features
            combined = torch.cat([x, regime_features], dim=-1)
        else:
            combined = x
        
        combined = self.feature_combiner(combined)
        
        # LSTM
        lstm_out, _ = self.lstm(combined)
        
        # Output
        last_output = lstm_out[:, -1, :]
        output = self.output_layers(last_output)
        
        return output


class TransformerBaseline(nn.Module):
    """
    Transformer model as advanced baseline
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.3
    ):
        """
        Initialize Transformer model
        
        Args:
            input_dim: Number of input features
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
        """
        super().__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, x: torch.Tensor, regime_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
            regime_probs: Optional regime probabilities (ignored for baseline)
            
        Returns:
            Predictions [batch_size, 1]
        """
        # Project input
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x)
        
        # Use last timestep
        last_output = x[:, -1, :]
        output = self.output_layers(last_output)
        
        return output


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
