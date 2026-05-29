"""
Optimizers for training models
"""

import torch
import torch.optim as optim
from typing import Iterator, Optional


def get_optimizer(
    optimizer_name: str,
    parameters: Iterator[torch.nn.Parameter],
    lr: float = 0.001,
    weight_decay: float = 1e-5,
    **kwargs
) -> optim.Optimizer:
    """
    Get optimizer by name
    
    Args:
        optimizer_name: Name of optimizer ('adam', 'adamw', 'sgd', 'rmsprop')
        parameters: Model parameters
        lr: Learning rate
        weight_decay: Weight decay (L2 regularization)
        **kwargs: Additional optimizer-specific parameters
        
    Returns:
        PyTorch optimizer
    """
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        betas = kwargs.get('betas', (0.9, 0.999))
        eps = kwargs.get('eps', 1e-8)
        return optim.Adam(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adamw':
        betas = kwargs.get('betas', (0.9, 0.999))
        eps = kwargs.get('eps', 1e-8)
        return optim.AdamW(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'sgd':
        momentum = kwargs.get('momentum', 0.9)
        nesterov = kwargs.get('nesterov', True)
        return optim.SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
    
    elif optimizer_name == 'rmsprop':
        alpha = kwargs.get('alpha', 0.99)
        momentum = kwargs.get('momentum', 0)
        return optim.RMSprop(
            parameters,
            lr=lr,
            alpha=alpha,
            momentum=momentum,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adagrad':
        lr_decay = kwargs.get('lr_decay', 0)
        initial_accumulator_value = kwargs.get('initial_accumulator_value', 0.1)
        return optim.Adagrad(
            parameters,
            lr=lr,
            lr_decay=lr_decay,
            initial_accumulator_value=initial_accumulator_value,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adadelta':
        rho = kwargs.get('rho', 0.9)
        eps = kwargs.get('eps', 1e-6)
        return optim.Adadelta(
            parameters,
            lr=lr,
            rho=rho,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_name == 'adamax':
        betas = kwargs.get('betas', (0.9, 0.999))
        eps = kwargs.get('eps', 1e-8)
        return optim.Adamax(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def get_scheduler(
    scheduler_name: str,
    optimizer: optim.Optimizer,
    config: Optional[dict] = None
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """
    Get learning rate scheduler by name
    
    Args:
        scheduler_name: Name of scheduler
        optimizer: PyTorch optimizer
        config: Scheduler configuration
        
    Returns:
        PyTorch learning rate scheduler
    """
    if scheduler_name is None or scheduler_name == 'none':
        return None
    
    config = config or {}
    scheduler_name = scheduler_name.lower()
    
    if scheduler_name == 'reduce_on_plateau':
        mode = config.get('mode', 'min')
        factor = config.get('factor', 0.5)
        patience = config.get('patience', 5)
        threshold = config.get('threshold', 1e-4)
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            verbose=True
        )
    
    elif scheduler_name == 'step':
        step_size = config.get('step_size', 30)
        gamma = config.get('gamma', 0.1)
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    
    elif scheduler_name == 'exponential':
        gamma = config.get('gamma', 0.95)
        return optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=gamma
        )
    
    elif scheduler_name == 'cosine':
        T_max = config.get('T_max', 100)
        eta_min = config.get('eta_min', 0)
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=eta_min
        )
    
    elif scheduler_name == 'cosine_warm_restarts':
        T_0 = config.get('T_0', 10)
        T_mult = config.get('T_mult', 2)
        eta_min = config.get('eta_min', 0)
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min
        )
    
    elif scheduler_name == 'cyclic':
        base_lr = config.get('base_lr', lr / 10)
        max_lr = config.get('max_lr', lr * 10)
        step_size = config.get('step_size', 2000)
        mode = config.get('mode', 'triangular')
        return optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=base_lr,
            max_lr=max_lr,
            step_size_up=step_size,
            mode=mode
        )
    
    else:
        return None
