#!/usr/bin/env python3
"""
Script to train the HMM-Gated BiLSTM model
"""

import sys
import argparse
import json
from pathlib import Path
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger
from src.pipeline.training_pipeline import TrainingPipeline
from src.models.regime.hmm_regime_detector import HMMRegimeDetector
from loguru import logger
from datetime import datetime

def load_sequences(sequences_path: Path, split: str):
    """Load sequences for a specific split"""
    X_path = sequences_path / f"X_{split}.pt"
    y_path = sequences_path / f"y_{split}.pt"
    
    if not X_path.exists() or not y_path.exists():
        logger.error(f"Sequence files not found for {split}")
        return None, None
    
    # Load with weights_only=False since these are data files, not model weights
    X = torch.load(X_path, weights_only=False)
    y = torch.load(y_path, weights_only=False)
    
    # Convert to torch tensors if they're numpy arrays
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X).float()
    elif hasattr(X, 'float'):
        X = X.float()
    
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y).float()
    elif hasattr(y, 'float'):
        y = y.float()
    
    return X, y

def load_regime_probabilities(regime_path: Path, n_samples: int):
    """Load regime probabilities"""
    if not regime_path.exists():
        return None
    
    # Load with weights_only=False
    regimes = np.load(regime_path)
    
    # Convert to tensor
    regimes_tensor = torch.FloatTensor(regimes[:n_samples])
    
    # Convert to one-hot encoding if needed
    if len(regimes_tensor.shape) == 1:
        # Create one-hot encoding for regime labels
        n_regimes = len(np.unique(regimes[:n_samples]))
        regimes_one_hot = torch.zeros(n_samples, n_regimes)
        regimes_one_hot.scatter_(1, regimes_tensor.long().unsqueeze(1), 1)
        return regimes_one_hot
    
    return regimes_tensor

def plot_training_history(history: dict, save_path: Path):
    """Plot training history curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Learning rate
    if 'learning_rates' in history:
        axes[1].plot(history['learning_rates'], linewidth=2, color='orange')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"  ✓ Training curves saved to {save_path}")
    plt.close()

def main():
    """Main function to train model"""
    parser = argparse.ArgumentParser(description="Train HMM-Gated BiLSTM model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--data-path", type=str, default="data/processed", help="Path to processed data")
    parser.add_argument("--ticker", type=str, help="Specific ticker to train on")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=None, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")
    parser.add_argument("--gate-type", type=str, default=None, 
                       choices=['multiplicative', 'additive', 'attention'], 
                       help="Type of regime gate")
    parser.add_argument("--save-model", action="store_true", default=True, help="Save trained model")
    parser.add_argument("--use-wandb", action="store_true", help="Use Weights & Biases logging")
    args = parser.parse_args()
    
    # Load configuration
    config = ConfigLoader(args.config)
    
    # Setup logger
    log_level = config.get('logging.level', 'INFO')
    setup_logger(log_level)
    
    # Override training config if specified
    if args.epochs:
        config.config['training']['epochs'] = args.epochs
    if args.batch_size:
        config.config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config.config['training']['learning_rate'] = args.learning_rate
    if args.hidden_dim:
        config.config['model']['hidden_dim'] = args.hidden_dim
    if args.num_layers:
        config.config['model']['num_layers'] = args.num_layers
    if args.dropout:
        config.config['model']['dropout'] = args.dropout
    if args.gate_type:
        config.config['model']['gate_type'] = args.gate_type
    if args.use_wandb:
        config.config['training']['use_wandb'] = True
    
    logger.info("=" * 60)
    logger.info("MODEL TRAINING EXECUTION")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  • Model type: {config.get('model.type')}")
    logger.info(f"  • Hidden dim: {config.get('model.hidden_dim')}")
    logger.info(f"  • Num layers: {config.get('model.num_layers')}")
    logger.info(f"  • Dropout: {config.get('model.dropout')}")
    logger.info(f"  • Gate type: {config.get('model.gate_type')}")
    logger.info(f"  • Learning rate: {config.get('training.learning_rate')}")
    logger.info(f"  • Epochs: {config.get('training.epochs')}")
    logger.info(f"  • Batch size: {config.get('training.batch_size')}")
    logger.info("=" * 60)
    
    # Load sequence info
    data_path = Path(args.data_path)
    sequence_info_path = data_path / "sequence_info.json"
    
    if not sequence_info_path.exists():
        logger.error(f"Sequence info not found at {sequence_info_path}")
        logger.info("Run data pipeline first: python scripts/download_data.py")
        return
    
    with open(sequence_info_path, 'r') as f:
        sequence_info = json.load(f)
    
    logger.info("\n[Step 1] Loading data...")
    
    # Load sequences
    X_train, y_train = load_sequences(data_path, "train")
    X_val, y_val = load_sequences(data_path, "validation")
    X_test, y_test = load_sequences(data_path, "test")
    
    if X_train is None:
        logger.error("Failed to load training sequences")
        return
    
    # After loading sequences, add shape checks
    logger.info(f"  ✓ X_train shape: {X_train.shape}, dtype: {X_train.dtype}")
    logger.info(f"  ✓ y_train shape: {y_train.shape}, dtype: {y_train.dtype}")
    logger.info(f"  ✓ X_val shape: {X_val.shape}, dtype: {X_val.dtype}")
    logger.info(f"  ✓ y_val shape: {y_val.shape}, dtype: {y_val.dtype}")
    logger.info(f"  ✓ X_test shape: {X_test.shape}, dtype: {X_test.dtype}")
    logger.info(f"  ✓ y_test shape: {y_test.shape}, dtype: {y_test.dtype}")
    
    # Load regime probabilities
    logger.info("\n[Step 2] Loading regime probabilities...")
    regime_path = Path("reports/regime_analysis/regime_labels.npy")
    
    if regime_path.exists():
        # Load regime labels
        regime_labels = np.load(regime_path)
        n_regimes = config.get('hmm.n_regimes', 3)
        
        logger.info(f"  ✓ Loaded {len(regime_labels)} regime labels")
        logger.info(f"  ✓ Need to align with {len(X_train) + len(X_val)} sequences")
        
        # Create tensors for regime probabilities
        regime_train = torch.zeros(len(X_train), n_regimes, dtype=torch.float32)
        regime_val = torch.zeros(len(X_val), n_regimes, dtype=torch.float32)
        
        # For training sequences
        for i in range(len(X_train)):
            # Use modulo to cycle through available regime labels
            regime_idx = int(regime_labels[i % len(regime_labels)])
            if regime_idx < n_regimes:
                regime_train[i, regime_idx] = 1.0
        
        # For validation sequences
        for i in range(len(X_val)):
            regime_idx = int(regime_labels[(len(X_train) + i) % len(regime_labels)])
            if regime_idx < n_regimes:
                regime_val[i, regime_idx] = 1.0
        
        logger.info(f"  ✓ Created regime probabilities: train {regime_train.shape}, val {regime_val.shape}")
        logger.info(f"  ✓ Regime distribution in training: {regime_train.sum(dim=0).numpy()}")
        
    else:
        logger.warning("  ⚠ No regime labels found. Training without regime gating.")
        regime_train = None
        regime_val = None
    
    # Initialize training pipeline
    logger.info("\n[Step 3] Initializing training pipeline...")
    pipeline = TrainingPipeline(config.config)
    
    # Train model
    logger.info("\n[Step 4] Starting training...")
    logger.info("-" * 40)
    
    try:
        history = pipeline.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            regime_train=regime_train,
            regime_val=regime_val,
            input_dim=sequence_info['feature_dim'],
            num_regimes=config.get('hmm.n_regimes', 3)
        )
        
        # Save model
        if args.save_model:
            logger.info("\n[Step 5] Saving model...")
            model_path = Path("models/hmm_gated_bilstm.pt")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save model with metadata
            model_state = {
                'model_state_dict': pipeline.trainer.model.state_dict(),
                'optimizer_state_dict': pipeline.trainer.optimizer.state_dict(),
                'history': history,
                'config': config.config,
                'input_dim': sequence_info['feature_dim'],
                'num_regimes': config.get('hmm.n_regimes', 3),
                'feature_columns': sequence_info['feature_columns'],
                'best_val_loss': pipeline.trainer.best_val_loss,
                'train_samples': len(X_train),
                'val_samples': len(X_val),
                'test_samples': len(X_test)
            }
            
            torch.save(model_state, model_path)
            logger.info(f"  ✓ Model saved to {model_path}")
        
        # Print training summary
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"\n📊 Training Results:")
        logger.info(f"  • Final Training Loss: {history['train_loss'][-1]:.6f}")
        logger.info(f"  • Final Validation Loss: {history['val_loss'][-1]:.6f}")
        logger.info(f"  • Best Validation Loss: {min(history['val_loss']):.6f}")
        logger.info(f"  • Total Epochs: {len(history['train_loss'])}")
        
        # Calculate improvement
        initial_val_loss = history['val_loss'][0]
        final_val_loss = history['val_loss'][-1]
        improvement = (initial_val_loss - final_val_loss) / initial_val_loss * 100
        
        logger.info(f"\n📈 Improvement:")
        logger.info(f"  • Validation loss reduction: {improvement:.2f}%")
        
        # Model size
        model_size = sum(p.numel() for p in pipeline.trainer.model.parameters())
        logger.info(f"\n🏗️ Model Architecture:")
        logger.info(f"  • Total parameters: {model_size:,}")
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
