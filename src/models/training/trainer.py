"""
Training module for HMM-Gated BiLSTM models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from tqdm import tqdm
from loguru import logger
from pathlib import Path

class ModelTrainer:
    """
    Trainer for HMM-Gated BiLSTM models
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: Optional[str] = None
    ):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model to train
            config: Training configuration
            device: Device to use ('cuda' or 'cpu')
        """
        self.model = model
        self.config = config
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = self.model.to(self.device)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
        logger.info(f"Trainer initialized on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration"""
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        learning_rate = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 1e-5)
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        else:
            return optim.Adam(self.model.parameters(), lr=learning_rate)
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler"""
        scheduler_type = self.config.get('scheduler', {}).get('type', 'none')
        
        if scheduler_type == 'reduce_on_plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config.get('scheduler', {}).get('factor', 0.5),
                patience=self.config.get('scheduler', {}).get('patience', 5)
                # verbose parameter removed in newer PyTorch versions
            )
        else:
            return None
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epoch: int = 0
    ) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary with losses
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Training loop
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            if len(batch) == 2:
                X, y = batch
                regime_probs = None
            else:
                X, y, regime_probs = batch
            
            X = X.to(self.device)
            y = y.to(self.device)
            
            if regime_probs is not None:
                regime_probs = regime_probs.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(X, regime_probs) if regime_probs is not None else self.model(X)
            
            # Handle ensemble output
            if isinstance(output, tuple):
                output = output[0]
            
            # Calculate loss
            loss = self.criterion(output, y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('gradient_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['gradient_clip']
                )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.6f}"})
        
        train_loss = total_loss / num_batches
        
        # Validation
        val_loss = 0.0
        if val_loader is not None:
            val_loss = self.validate(val_loader)
        
        return {'train_loss': train_loss, 'val_loss': val_loss}
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate the model
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move data to device
                if len(batch) == 2:
                    X, y = batch
                    regime_probs = None
                else:
                    X, y, regime_probs = batch
                
                X = X.to(self.device)
                y = y.to(self.device)
                
                if regime_probs is not None:
                    regime_probs = regime_probs.to(self.device)
                
                # Forward pass
                output = self.model(X, regime_probs) if regime_probs is not None else self.model(X)
                
                # Handle ensemble output
                if isinstance(output, tuple):
                    output = output[0]
                
                # Calculate loss
                loss = self.criterion(output, y)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: Optional[torch.Tensor] = None,
        y_val: Optional[torch.Tensor] = None,
        regime_train: Optional[torch.Tensor] = None,
        regime_val: Optional[torch.Tensor] = None,
        batch_size: int = 32,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        use_wandb: bool = False
    ) -> Dict[str, List[float]]:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            regime_train: Training regime probabilities
            regime_val: Validation regime probabilities
            batch_size: Batch size
            epochs: Number of epochs
            early_stopping_patience: Patience for early stopping
            use_wandb: Whether to use Weights & Biases logging
            
        Returns:
            Training history
        """
        # Create data loaders
        train_dataset = self._create_dataset(X_train, y_train, regime_train)
        val_dataset = self._create_dataset(X_val, y_val, regime_val) if X_val is not None else None
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_dataset else None
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(epochs):
            # Train epoch
            losses = self.train_epoch(train_loader, val_loader, epoch)
            
            # Update history
            self.history['train_loss'].append(losses['train_loss'])
            if val_loader:
                self.history['val_loss'].append(losses['val_loss'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # Log progress
            log_msg = f"Epoch {epoch}: Train Loss = {losses['train_loss']:.6f}"
            if val_loader:
                log_msg += f", Val Loss = {losses['val_loss']:.6f}"
            logger.info(log_msg)
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(losses['val_loss'] if val_loader else losses['train_loss'])
                else:
                    self.scheduler.step()
            
            # Check for improvement
            current_val_loss = losses['val_loss'] if val_loader else losses['train_loss']
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                logger.info(f"New best model! Val Loss: {best_val_loss:.6f}")
            else:
                patience_counter += 1
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Loaded best model state")
        
        return self.history
    
    def _create_dataset(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        regime: Optional[torch.Tensor] = None
    ) -> TensorDataset:
        """Create PyTorch dataset"""
        # Ensure all tensors have the same first dimension
        if regime is not None:
            # Debug logging
            logger.debug(f"X shape: {X.shape}, y shape: {y.shape}, regime shape: {regime.shape}")
            
            # Make sure they're all on the same device
            if X.device != y.device:
                y = y.to(X.device)
            if regime.device != X.device:
                regime = regime.to(X.device)
            
            # Verify dimensions match
            if X.size(0) != y.size(0):
                raise ValueError(f"X and y batch sizes don't match: {X.size(0)} vs {y.size(0)}")
            if X.size(0) != regime.size(0):
                raise ValueError(f"X and regime batch sizes don't match: {X.size(0)} vs {regime.size(0)}")
            
            return TensorDataset(X, y, regime)
        else:
            return TensorDataset(X, y)
    
    def save_model(self, path: str):
        """
        Save model to disk
        
        Args:
            path: Path to save model
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config,
            'best_val_loss': self.best_val_loss
        }, save_path)
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: str):
        """
        Load model from disk
        
        Args:
            path: Path to saved model
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        self.best_val_loss = checkpoint['best_val_loss']
        
        logger.info(f"Model loaded from {path}")


# Alias for backward compatibility
Trainer = ModelTrainer
