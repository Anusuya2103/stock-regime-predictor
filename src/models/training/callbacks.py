"""
Training callbacks for monitoring and logging
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any, Callable
from loguru import logger
import matplotlib.pyplot as plt
from pathlib import Path


class Callback:
    """Base callback class"""
    
    def on_train_start(self, trainer):
        pass
    
    def on_epoch_end(self, trainer, epoch, losses):
        pass
    
    def on_train_end(self, trainer):
        pass


class ModelCheckpoint(Callback):
    """Save model checkpoints"""
    
    def __init__(
        self,
        save_dir: str = "models/checkpoints",
        save_best_only: bool = True,
        monitor: str = "val_loss",
        mode: str = "min"
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        
        if mode == "min":
            self.best_value = float('inf')
            self.is_better = lambda new, best: new < best
        else:
            self.best_value = float('-inf')
            self.is_better = lambda new, best: new > best
    
    def on_epoch_end(self, trainer, epoch, losses):
        if self.monitor in losses:
            current_value = losses[self.monitor]
            
            if self.is_better(current_value, self.best_value):
                self.best_value = current_value
                
                if self.save_best_only:
                    path = self.save_dir / f"best_model_epoch_{epoch}.pt"
                    trainer.save_model(path)
                    logger.info(f"Saved best model checkpoint to {path}")
            
            # Save periodic checkpoint
            if epoch % 10 == 0 and not self.save_best_only:
                path = self.save_dir / f"checkpoint_epoch_{epoch}.pt"
                trainer.save_model(path)


class EarlyStopping(Callback):
    """Early stopping callback"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        monitor: str = "val_loss",
        mode: str = "min"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
        
        if mode == "min":
            self.is_improvement = lambda new, best: new < best - min_delta
        else:
            self.is_improvement = lambda new, best: new > best + min_delta
    
    def on_epoch_end(self, trainer, epoch, losses):
        if self.monitor not in losses:
            return
        
        current_loss = losses[self.monitor]
        
        if self.best_loss is None:
            self.best_loss = current_loss
        elif self.is_improvement(current_loss, self.best_loss):
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                logger.info(f"Early stopping triggered after {epoch} epochs")
                self.should_stop = True


class LearningRateMonitor(Callback):
    """Monitor learning rate changes"""
    
    def on_epoch_end(self, trainer, epoch, losses):
        lr = trainer.optimizer.param_groups[0]['lr']
        logger.debug(f"Epoch {epoch}: Learning Rate = {lr:.6f}")
        
        if hasattr(trainer, 'history') and 'learning_rate' in trainer.history:
            trainer.history['learning_rate'].append(lr)


class TensorBoardLogger(Callback):
    """Log metrics to TensorBoard"""
    
    def __init__(self, log_dir: str = "logs/tensorboard"):
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.log_dir = log_dir
        except ImportError:
            logger.warning("TensorBoard not available")
            self.writer = None
    
    def on_epoch_end(self, trainer, epoch, losses):
        if self.writer:
            for key, value in losses.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, epoch)
            
            # Log learning rate
            lr = trainer.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('learning_rate', lr, epoch)
    
    def on_train_end(self, trainer):
        if self.writer:
            self.writer.close()
            logger.info(f"TensorBoard logs saved to {self.log_dir}")


class WandBLogger(Callback):
    """Log metrics to Weights & Biases"""
    
    def __init__(
        self,
        project: str = "hmm-gated-bilstm",
        config: Optional[Dict] = None
    ):
        try:
            import wandb
            self.wandb = wandb
            self.wandb.init(project=project, config=config)
            self.initialized = True
        except ImportError:
            logger.warning("Weights & Biases not available")
            self.initialized = False
    
    def on_epoch_end(self, trainer, epoch, losses):
        if self.initialized:
            log_dict = {k: v for k, v in losses.items() if isinstance(v, (int, float))}
            log_dict['epoch'] = epoch
            log_dict['learning_rate'] = trainer.optimizer.param_groups[0]['lr']
            self.wandb.log(log_dict)
    
    def on_train_end(self, trainer):
        if self.initialized:
            self.wandb.finish()


class TrainingPlotter(Callback):
    """Plot training curves during training"""
    
    def __init__(self, save_dir: str = "reports/figures"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def on_train_end(self, trainer):
        if hasattr(trainer, 'history') and trainer.history:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot losses
            if 'train_loss' in trainer.history:
                axes[0].plot(trainer.history['train_loss'], label='Train Loss')
            if 'val_loss' in trainer.history:
                axes[0].plot(trainer.history['val_loss'], label='Val Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].set_title('Training and Validation Loss')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Plot learning rate
            if 'learning_rate' in trainer.history:
                axes[1].plot(trainer.history['learning_rate'])
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Learning Rate')
                axes[1].set_title('Learning Rate Schedule')
                axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.save_dir / 'training_curves.png', dpi=150)
            plt.close()


def get_callbacks(config: Dict[str, Any]) -> List[Callback]:
    """
    Get callbacks based on configuration
    
    Args:
        config: Training configuration dictionary
        
    Returns:
        List of callback instances
    """
    callbacks = []
    
    # Early stopping
    if config.get('early_stopping', True):
        patience = config.get('patience', 10)
        early_stopping = EarlyStopping(
            patience=patience,
            min_delta=config.get('min_delta', 1e-4),
            monitor=config.get('monitor', 'val_loss')
        )
        callbacks.append(early_stopping)
    
    # Model checkpoint
    if config.get('save_checkpoints', False):
        checkpoint = ModelCheckpoint(
            save_dir=config.get('checkpoint_dir', 'models/checkpoints'),
            save_best_only=config.get('save_best_only', True),
            monitor=config.get('monitor', 'val_loss')
        )
        callbacks.append(checkpoint)
    
    # Learning rate monitor
    if config.get('log_learning_rate', True):
        callbacks.append(LearningRateMonitor())
    
    # TensorBoard
    if config.get('use_tensorboard', False):
        log_dir = config.get('tensorboard_dir', 'logs/tensorboard')
        callbacks.append(TensorBoardLogger(log_dir))
    
    # Weights & Biases
    if config.get('use_wandb', False):
        wandb_config = config.get('wandb_config', {})
        callbacks.append(WandBLogger(
            project=wandb_config.get('project', 'hmm-gated-bilstm'),
            config=wandb_config.get('config', None)
        ))
    
    # Training plotter
    if config.get('plot_training', True):
        save_dir = config.get('plots_dir', 'reports/figures')
        callbacks.append(TrainingPlotter(save_dir))
    
    return callbacks
