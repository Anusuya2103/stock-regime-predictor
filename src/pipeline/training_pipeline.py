"""
Complete training pipeline for HMM-Gated BiLSTM
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from pathlib import Path
import json

from src.models.neural.model_factory import ModelFactory
from src.models.training.trainer import ModelTrainer

class TrainingPipeline:
    """
    Complete training pipeline for the project
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize training pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None
        self.trainer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Training pipeline initialized on {self.device}")
    
    def prepare_data(
        self,
        data_splits: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        regime_splits: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """
        Prepare data for training
        
        Args:
            data_splits: Dictionary with train/val/test tensors
            regime_splits: Dictionary with regime probabilities
            
        Returns:
            Prepared data splits
        """
        prepared = {}
        
        for split_name in ['train', 'validation', 'test']:
            if split_name not in data_splits:
                continue
            
            X, y = data_splits[split_name]
            regime = regime_splits.get(split_name) if regime_splits else None
            
            # Move to device
            X = X.to(self.device)
            y = y.to(self.device)
            if regime is not None:
                regime = regime.to(self.device)
            
            prepared[split_name] = (X, y, regime)
        
        return prepared
    
    def create_model(self, input_dim: int, num_regimes: int) -> torch.nn.Module:
        """
        Create model based on configuration
        
        Args:
            input_dim: Input feature dimension
            num_regimes: Number of regimes
            
        Returns:
            PyTorch model
        """
        model_config = self.config.get('model', {})
        model_type = model_config.get('type', 'hmm_gated_bilstm')
        
        self.model = ModelFactory.create_model(
            model_type=model_type,
            input_dim=input_dim,
            config=model_config,
            num_regimes=num_regimes
        )
        
        logger.info(f"Created model: {model_type}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        return self.model
    
    def train(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        regime_train: Optional[torch.Tensor] = None,
        regime_val: Optional[torch.Tensor] = None,
        input_dim: Optional[int] = None,
        num_regimes: Optional[int] = None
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
            input_dim: Input dimension (if not provided, inferred from X_train)
            num_regimes: Number of regimes (if not provided, inferred from regime_train)
            
        Returns:
            Training history
        """
        # Infer dimensions
        if input_dim is None:
            input_dim = X_train.shape[2]
        
        if num_regimes is None and regime_train is not None:
            num_regimes = regime_train.shape[1]
        elif num_regimes is None:
            num_regimes = 3  # Default
        
        # Create model if not already created
        if self.model is None:
            self.create_model(input_dim, num_regimes)
        
        # Create trainer
        training_config = self.config.get('training', {})
        self.trainer = ModelTrainer(self.model, training_config, self.device)
        
        # Train
        history = self.trainer.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            regime_train=regime_train,
            regime_val=regime_val,
            batch_size=training_config.get('batch_size', 32),
            epochs=training_config.get('epochs', 100),
            early_stopping_patience=training_config.get('early_stopping_patience', 10),
            use_wandb=training_config.get('use_wandb', False)
        )
        
        return history
    
    def predict(
        self,
        X: torch.Tensor,
        regime: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
            regime: Regime probabilities
            
        Returns:
            Predictions as numpy array
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        self.model.eval()
        X = X.to(self.device)
        
        if regime is not None:
            regime = regime.to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X, regime)
            
            # Handle ensemble output
            if isinstance(predictions, tuple):
                predictions = predictions[0]
            
            predictions = predictions.cpu().numpy()
        
        return predictions
    
    def save_model(self, path: str):
        """
        Save trained model
        
        Args:
            path: Path to save model
        """
        if self.trainer:
            self.trainer.save_model(path)
        else:
            logger.warning("No trained model to save")
    
    def load_model(self, path: str, input_dim: int, num_regimes: int):
        """
        Load trained model
        
        Args:
            path: Path to saved model
            input_dim: Input feature dimension
            num_regimes: Number of regimes
        """
        self.create_model(input_dim, num_regimes)
        
        training_config = self.config.get('training', {})
        self.trainer = ModelTrainer(self.model, training_config, self.device)
        self.trainer.load_model(path)
        
        logger.info(f"Model loaded from {path}")
