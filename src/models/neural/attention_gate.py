"""
Attention-based gating mechanisms for regime adaptation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class RegimeAdaptiveGate(nn.Module):
    """
    Simple regime-adaptive gating mechanism
    """
    
    def __init__(self, hidden_dim: int, num_regimes: int, gate_type: str = 'multiplicative', dropout: float = 0.2):
        """
        Initialize regime-adaptive gate
        
        Args:
            hidden_dim: Dimension of LSTM hidden states
            num_regimes: Number of market regimes
            gate_type: Type of gate ('multiplicative', 'additive')
            dropout: Dropout rate
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_regimes = num_regimes
        self.gate_type = gate_type
        
        if gate_type == 'multiplicative':
            self.gate = nn.Sequential(
                nn.Linear(num_regimes, hidden_dim),
                nn.Sigmoid()
            )
        elif gate_type == 'additive':
            self.gate = nn.Sequential(
                nn.Linear(num_regimes, hidden_dim),
                nn.Tanh()
            )
        else:
            raise ValueError(f"Unknown gate type: {gate_type}")
    
    def forward(self, hidden_states: torch.Tensor, regime_probs: torch.Tensor) -> torch.Tensor:
        """
        Apply regime-adaptive gating
        
        Args:
            hidden_states: LSTM hidden states [batch_size, hidden_dim]
            regime_probs: Regime probabilities [batch_size, num_regimes]
            
        Returns:
            Gated hidden states [batch_size, hidden_dim]
        """
        gate_values = self.gate(regime_probs)
        
        if self.gate_type == 'multiplicative':
            return hidden_states * gate_values
        else:
            return hidden_states + gate_values


# Alias for backward compatibility
AttentionGate = RegimeAdaptiveGate
