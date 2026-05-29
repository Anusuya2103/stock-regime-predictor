"""
Configuration loader for the project
"""

import os
import yaml
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

class ConfigLoader:
    """Load and manage configuration"""
    
    def __init__(self, config_path: Union[str, Path] = "config.yaml"):
        """
        Initialize config loader
        
        Args:
            config_path: Path to main config file
        """
        # Load environment variables
        load_dotenv()
        
        # Load main config
        self.config_path = Path(config_path)
        
        # Create default config if file doesn't exist
        if not self.config_path.exists():
            logger.warning(f"Config file not found: {self.config_path}")
            logger.info("Creating default configuration...")
            self.config = self._create_default_config()
            self._save_default_config()
        else:
            self.config = self._load_yaml(self.config_path)
        
        # Load additional configs
        self._load_additional_configs()
        
        # Override with environment variables
        self._override_from_env()
        
        logger.info(f"Configuration loaded successfully from {self.config_path}")
    
    def _create_default_config(self) -> Dict[str, Any]:
        """Create default configuration"""
        return {
            'project': {
                'name': 'HMM-Gated BiLSTM for Financial Forecasting',
                'version': '1.0.0',
                'seed': 42,
                'debug': False
            },
            'data': {
                'stocks': ['AAPL', 'GOOGL', 'MSFT'],
                'date_range': {
                    'start': '2020-01-01',
                    'end': '2024-12-31'
                },
                'train_split': 0.7,
                'val_split': 0.15,
                'test_split': 0.15,
                'sequence_length': 60,
                'batch_size': 32,
                'cache_duration_hours': 24
            },
            'features': {
                'technical': ['RSI', 'MACD', 'ATR', 'BB_upper', 'BB_lower'],
                'sentiment': {
                    'source': 'news',
                    'aggregation': 'daily',
                    'methods': ['vader']
                },
                'market': ['sp500_return', 'vix']
            },
            'hmm': {
                'n_regimes': 3,
                'covariance_type': 'full',
                'n_iter': 100,
                'random_state': 42,
                'features': ['volatility', 'volume_ratio', 'atr', 'high_low_ratio']
            },
            'model': {
                'type': 'hmm_gated_bilstm',
                'input_dim': 15,
                'hidden_dim': 128,
                'num_layers': 2,
                'dropout': 0.3,
                'bidirectional': True,
                'learning_rate': 0.001,
                'weight_decay': 0.0001,
                'gate_type': 'multiplicative',
                'use_attention': False
            },
            'training': {
                'epochs': 100,
                'batch_size': 32,
                'learning_rate': 0.001,
                'weight_decay': 0.0001,
                'optimizer': 'adam',
                'early_stopping_patience': 10,
                'gradient_clip': 1.0,
                'scheduler': {
                    'type': 'reduce_on_plateau',
                    'patience': 5,
                    'factor': 0.5
                },
                'validation_frequency': 1,
                'save_best_only': True,
                'use_wandb': False
            },
            'evaluation': {
                'walk_forward_splits': 5,
                'include_benchmarks': True,
                'run_ablation': True,
                'metrics': {
                    'regression': ['rmse', 'mae', 'mape', 'r2'],
                    'trading': ['sharpe_ratio', 'max_drawdown', 'win_rate', 'profit_factor']
                },
                'benchmarks': ['garch', 'vanilla_lstm', 'arima'],
                'significance_level': 0.05
            },
            'dashboard': {
                'port': 8501,
                'theme': 'dark',
                'update_interval': 3600,
                'cache_duration': 300
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/project.log',
                'format': '{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}',
                'rotation': '1 day',
                'retention': '30 days'
            }
        }
    
    def _save_default_config(self):
        """Save default configuration to file"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
            logger.info(f"Default configuration saved to {self.config_path}")
        except Exception as e:
            logger.error(f"Failed to save default config: {e}")
    
    def _load_yaml(self, path: Path) -> Dict:
        """Load YAML configuration file"""
        try:
            if not path.exists():
                logger.warning(f"Config file not found: {path}")
                return {}
                
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"Failed to load config from {path}: {e}")
            raise
    
    def _load_additional_configs(self):
        """Load additional configuration files"""
        config_dir = Path("configs")
        
        if config_dir.exists():
            for config_file in config_dir.glob("*.yaml"):
                config_name = config_file.stem
                self.config[config_name] = self._load_yaml(config_file)
                logger.debug(f"Loaded additional config: {config_name}")
    
    def _override_from_env(self):
        """Override config with environment variables"""
        env_mappings = {
            'DATA_DIR': ('data', 'raw_dir'),
            'PROCESSED_DIR': ('data', 'processed_dir'),
            'MODEL_DIR': ('models', 'save_dir'),
            'LOG_LEVEL': ('logging', 'level'),
            'LOG_FILE': ('logging', 'file'),
            'WANDB_API_KEY': ('wandb', 'api_key'),
            'WANDB_PROJECT': ('wandb', 'project')
        }
        
        for env_var, (section, key) in env_mappings.items():
            if env_var in os.environ:
                if section not in self.config:
                    self.config[section] = {}
                self.config[section][key] = os.environ[env_var]
                logger.debug(f"Override config: {section}.{key} = {os.environ[env_var]}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key: Dot-separated key (e.g., 'data.stocks')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation
        
        Args:
            key: Dot-separated key (e.g., 'data.stocks')
            value: Value to set
        """
        keys = key.split('.')
        target = self.config
        
        for k in keys[:-1]:
            if k not in target:
                target[k] = {}
            target = target[k]
        
        target[keys[-1]] = value
        logger.debug(f"Set config: {key} = {value}")
    
    def update(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration recursively
        
        Args:
            updates: Dictionary of updates
        """
        def _update(d: Dict, u: Dict) -> Dict:
            for k, v in u.items():
                if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                    d[k] = _update(d[k], v)
                else:
                    d[k] = v
            return d
        
        self.config = _update(self.config, updates)
        logger.info("Configuration updated")
    
    def save(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Save configuration to file
        
        Args:
            path: Path to save config (defaults to original path)
        """
        save_path = Path(path) if path else self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Configuration saved to {save_path}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Return full configuration as dictionary"""
        return self.config.copy()
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access"""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dictionary-style assignment"""
        self.set(key, value)
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in config"""
        return self.get(key, None) is not None
