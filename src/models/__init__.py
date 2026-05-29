"""
Models module for regime detection and neural networks
"""

from .regime.hmm_regime_detector import HMMRegimeDetector
from .regime.regime_analyzer import RegimeAnalyzer
from .regime.regime_visualizer import RegimeVisualizer
from .neural.hmm_gated_bilstm import HMMGatedBiLSTM
from .neural.baseline_models import VanillaLSTM, LSTMMultimodal, TransformerBaseline
from .neural.attention_gate import RegimeAdaptiveGate, AttentionGate
from .neural.model_factory import ModelFactory

__all__ = [
    'HMMRegimeDetector',
    'RegimeAnalyzer',
    'RegimeVisualizer',
    'HMMGatedBiLSTM',
    'VanillaLSTM',
    'LSTMMultimodal',
    'TransformerBaseline',
    'RegimeAdaptiveGate',
    'AttentionGate',
    'ModelFactory'
]
