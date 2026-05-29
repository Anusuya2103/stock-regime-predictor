"""
Factory for creating different model variants
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from loguru import logger

from .hmm_gated_bilstm import HMMGatedBiLSTM
from .baseline_models import VanillaLSTM, LSTMMultimodal, TransformerBaseline

class ModelFactory:
    """
    Factory for creating different model architectures
    """
    
    @staticmethod
    def create_model(
        model_type: str,
        input_dim: int,
        config: Dict[str, Any],
        num_regimes: Optional[int] = None
    ) -> nn.Module:
        """
        Create a model based on type and configuration
        
        Args:
            model_type: Type of model to create
            input_dim: Input feature dimension
            config: Model configuration dictionary
            num_regimes: Number of regimes (for regime-aware models)
            
        Returns:
            PyTorch model
        """
        logger.info(f"Creating model: {model_type}")
        
        if model_type == 'hmm_gated_bilstm':
            return HMMGatedBiLSTM(
                input_dim=input_dim,
                hidden_dim=config.get('hidden_dim', 128),
                num_layers=config.get('num_layers', 2),
                num_regimes=num_regimes or 3,
                dropout=config.get('dropout', 0.3),
                bidirectional=config.get('bidirectional', True),
                gate_type=config.get('gate_type', 'multiplicative'),
                use_attention=config.get('use_attention', False)
            )
        
        elif model_type == 'vanilla_lstm':
            return VanillaLSTM(
                input_dim=input_dim,
                hidden_dim=config.get('hidden_dim', 128),
                num_layers=config.get('num_layers', 2),
                dropout=config.get('dropout', 0.3),
                bidirectional=config.get('bidirectional', True)
            )
        
        elif model_type == 'lstm_multimodal':
            return LSTMMultimodal(
                input_dim=input_dim,
                regime_dim=num_regimes or 3,
                hidden_dim=config.get('hidden_dim', 128),
                num_layers=config.get('num_layers', 2),
                dropout=config.get('dropout', 0.3)
            )
        
        elif model_type == 'transformer':
            return TransformerBaseline(
                input_dim=input_dim,
                d_model=config.get('d_model', 128),
                nhead=config.get('nhead', 8),
                num_layers=config.get('num_layers', 3),
                dropout=config.get('dropout', 0.3)
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
