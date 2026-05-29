"""
Loss functions for training models
"""

import torch
import torch.nn as nn
from typing import Callable, Optional


def get_loss_function(loss_name: str, **kwargs) -> nn.Module:
    """
    Get loss function by name
    
    Args:
        loss_name: Name of loss function ('mse', 'mae', 'huber', 'quantile', 'custom')
        **kwargs: Additional parameters for loss function
        
    Returns:
        PyTorch loss function
    """
    loss_name = loss_name.lower()
    
    if loss_name == 'mse' or loss_name == 'mean_squared_error':
        return nn.MSELoss()
    
    elif loss_name == 'mae' or loss_name == 'mean_absolute_error':
        return nn.L1Loss()
    
    elif loss_name == 'huber' or loss_name == 'huber_loss':
        delta = kwargs.get('delta', 1.0)
        return nn.HuberLoss(delta=delta)
    
    elif loss_name == 'smooth_l1' or loss_name == 'smooth_l1_loss':
        return nn.SmoothL1Loss()
    
    elif loss_name == 'quantile':
        quantile = kwargs.get('quantile', 0.5)
        return QuantileLoss(quantile)
    
    elif loss_name == 'custom':
        # Custom loss can be defined with additional parameters
        return CustomLoss(**kwargs)
    
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")


class QuantileLoss(nn.Module):
    """Quantile loss for probabilistic forecasting"""
    
    def __init__(self, quantile: float = 0.5):
        super().__init__()
        self.quantile = quantile
    
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        errors = y_true - y_pred
        loss = torch.where(
            errors >= 0,
            self.quantile * errors,
            (self.quantile - 1) * errors
        )
        return loss.mean()


class CustomLoss(nn.Module):
    """Custom loss function with configurable parameters"""
    
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.reduction = reduction
    
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Example: Weighted MSE with L1 regularization
        mse_loss = nn.functional.mse_loss(y_pred, y_true, reduction=self.reduction)
        
        if self.beta > 0:
            l1_loss = torch.abs(y_pred).sum() * self.beta
            return mse_loss + l1_loss
        
        return mse_loss


class RegimeAwareLoss(nn.Module):
    """Loss function that weights errors by regime"""
    
    def __init__(
        self,
        base_loss: nn.Module = None,
        regime_weights: Optional[dict] = None
    ):
        super().__init__()
        self.base_loss = base_loss or nn.MSELoss()
        self.regime_weights = regime_weights or {0: 1.0, 1: 1.0, 2: 1.0}
    
    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        regimes: torch.Tensor = None
    ) -> torch.Tensor:
        base_loss = self.base_loss(y_pred, y_true)
        
        if regimes is None:
            return base_loss
        
        # Apply regime-based weighting
        weights = torch.tensor(
            [self.regime_weights.get(r.item(), 1.0) for r in regimes],
            device=y_pred.device
        )
        
        weighted_loss = base_loss * weights.mean()
        return weighted_loss
