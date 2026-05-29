"""
Hidden Markov Model for market regime detection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from loguru import logger
import pickle
from pathlib import Path

class HMMRegimeDetector:
    """
    Hidden Markov Model for detecting market regimes based on 
    volatility, volume, and other market features
    """
    
    def __init__(
        self,
        n_regimes: int = 3,
        covariance_type: str = "full",
        n_iter: int = 100,
        random_state: int = 42,
        features: List[str] = None
    ):
        """
        Initialize HMM regime detector
        
        Args:
            n_regimes: Number of hidden states (regimes)
            covariance_type: Type of covariance matrix
            n_iter: Number of EM iterations
            random_state: Random seed for reproducibility
            features: List of feature names to use for regime detection
        """
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.features = features or ['volatility', 'volume_ratio', 'atr', 'high_low_ratio']
        
        # Initialize HMM
        self.model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=random_state,
            verbose=False
        )
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.regime_names = None
        
    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract features for regime detection
        
        Args:
            df: DataFrame with market data
            
        Returns:
            Feature matrix for HMM
        """
        # Ensure features exist
        available_features = [f for f in self.features if f in df.columns]
        
        if not available_features:
            logger.warning(f"None of the required features {self.features} found. Using default features.")
            # Use available numeric columns as fallback
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            available_features = numeric_cols[:min(len(numeric_cols), len(self.features))]
        
        # Extract features
        feature_matrix = df[available_features].values
        
        # Handle missing values
        feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        
        return feature_matrix
    
    def fit(self, df: pd.DataFrame, group_by_ticker: bool = True):
        """
        Fit HMM model to data
        
        Args:
            df: DataFrame with market data
            group_by_ticker: Whether to fit separate models per ticker
        """
        logger.info(f"Fitting HMM with {self.n_regimes} regimes...")
        
        if group_by_ticker and 'ticker' in df.columns:
            # Fit separate models for each ticker
            self.models = {}
            self.scalers = {}
            
            for ticker in df['ticker'].unique():
                ticker_df = df[df['ticker'] == ticker].copy()
                self._fit_single(ticker_df, ticker)
                
            self.is_fitted = True
        else:
            # Fit single model across all data
            self._fit_single(df)
            self.is_fitted = True
        
        logger.info("HMM fitting completed")
        
    def _fit_single(self, df: pd.DataFrame, ticker: str = None):
        """
        Fit HMM to a single dataset
        
        Args:
            df: DataFrame for a single ticker
            ticker: Ticker symbol (for storing separate models)
        """
        # Extract and scale features
        features = self._extract_features(df)
        scaled_features = self.scaler.fit_transform(features)
        
        # Fit HMM
        self.model.fit(scaled_features)
        
        # Store model info
        if ticker:
            if not hasattr(self, 'models'):
                self.models = {}
            self.models[ticker] = self.model
            self.scalers[ticker] = self.scaler
        
        # Compute log likelihood
        log_likelihood = self.model.score(scaled_features)
        logger.info(f"Model log likelihood: {log_likelihood:.2f}")
        
        # Store transition matrix
        logger.info(f"Transition matrix:\n{self.model.transmat_}")
        
        # Store means for interpretation
        means = self.model.means_
        logger.info(f"Regime means:\n{means}")
    
    def predict(self, df: pd.DataFrame, group_by_ticker: bool = True) -> np.ndarray:
        """
        Predict regimes for data
        
        Args:
            df: DataFrame with market data
            group_by_ticker: Whether to predict per ticker
            
        Returns:
            Array of regime labels (0, 1, 2, ...)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if group_by_ticker and 'ticker' in df.columns:
            # Predict for each ticker
            all_labels = []
            
            for ticker in df['ticker'].unique():
                ticker_df = df[df['ticker'] == ticker].copy()
                labels = self._predict_single(ticker_df, ticker)
                all_labels.extend(labels)
            
            return np.array(all_labels)
        else:
            return self._predict_single(df)
    
    def _predict_single(self, df: pd.DataFrame, ticker: str = None) -> np.ndarray:
        """
        Predict regimes for a single dataset
        
        Args:
            df: DataFrame for a single ticker
            ticker: Ticker symbol
            
        Returns:
            Array of regime labels
        """
        # Use ticker-specific model if available
        if ticker and hasattr(self, 'models') and ticker in self.models:
            model = self.models[ticker]
            scaler = self.scalers[ticker]
        else:
            model = self.model
            scaler = self.scaler
        
        # Extract and scale features
        features = self._extract_features(df)
        scaled_features = scaler.transform(features)
        
        # Predict regimes
        labels = model.predict(scaled_features)
        
        return labels
    
    def predict_proba(self, df: pd.DataFrame, group_by_ticker: bool = True) -> np.ndarray:
        """
        Predict regime probabilities for data
        
        Args:
            df: DataFrame with market data
            group_by_ticker: Whether to predict per ticker
            
        Returns:
            Array of regime probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if group_by_ticker and 'ticker' in df.columns:
            all_probs = []
            
            for ticker in df['ticker'].unique():
                ticker_df = df[df['ticker'] == ticker].copy()
                probs = self._predict_proba_single(ticker_df, ticker)
                all_probs.append(probs)
            
            return np.vstack(all_probs)
        else:
            return self._predict_proba_single(df)
    
    def _predict_proba_single(self, df: pd.DataFrame, ticker: str = None) -> np.ndarray:
        """
        Predict regime probabilities for a single dataset
        
        Args:
            df: DataFrame for a single ticker
            ticker: Ticker symbol
            
        Returns:
            Array of regime probabilities
        """
        if ticker and hasattr(self, 'models') and ticker in self.models:
            model = self.models[ticker]
            scaler = self.scalers[ticker]
        else:
            model = self.model
            scaler = self.scaler
        
        features = self._extract_features(df)
        scaled_features = scaler.transform(features)
        
        probs = model.predict_proba(scaled_features)
        
        return probs
    
    def get_regime_characteristics(
        self,
        df: pd.DataFrame,
        labels: np.ndarray
    ) -> Dict[int, Dict[str, float]]:
        """
        Calculate characteristics of each regime
        
        Args:
            df: Original DataFrame with market data
            labels: Regime labels from predict()
            
        Returns:
            Dictionary with regime characteristics
        """
        characteristics = {}
        
        for regime in range(self.n_regimes):
            regime_mask = labels == regime
            regime_data = df[regime_mask]
            
            # Calculate statistics for each feature
            regime_stats = {
                'count': int(regime_mask.sum()),
                'percentage': float((regime_mask.sum() / len(labels)) * 100),
            }
            
            # Add available metrics
            if 'volatility' in regime_data.columns:
                regime_stats['avg_volatility'] = float(regime_data['volatility'].mean())
                regime_stats['volatility_std'] = float(regime_data['volatility'].std())
            
            if 'volume_ratio' in regime_data.columns:
                regime_stats['avg_volume_ratio'] = float(regime_data['volume_ratio'].mean())
            
            if 'return' in regime_data.columns:
                regime_stats['avg_return'] = float(regime_data['return'].mean() * 100)
                regime_stats['std_return'] = float(regime_data['return'].std() * 100)
            
            if 'atr' in regime_data.columns:
                regime_stats['avg_atr'] = float(regime_data['atr'].mean())
            
            characteristics[regime] = regime_stats
        
        # Add regime names based on volatility levels
        self.regime_names = self._assign_regime_names(characteristics)
        
        return characteristics
    
    def _assign_regime_names(self, characteristics: Dict) -> Dict[int, str]:
        """
        Assign human-readable names to regimes based on characteristics
        
        Args:
            characteristics: Regime characteristics dictionary
            
        Returns:
            Dictionary mapping regime numbers to names
        """
        # Sort regimes by volatility if available
        regimes_with_vol = [(r, c.get('avg_volatility', 0)) for r, c in characteristics.items()]
        regimes_by_volatility = sorted(regimes_with_vol, key=lambda x: x[1])
        
        names = {}
        for idx, (regime, _) in enumerate(regimes_by_volatility):
            if idx == 0:
                names[regime] = 'Low_Volatility'
            elif idx == len(regimes_by_volatility) - 1:
                names[regime] = 'High_Volatility'
            else:
                names[regime] = 'Medium_Volatility'
        
        return names
    
    def save_model(self, path: str):
        """
        Save HMM model to disk
        
        Args:
            path: Path to save model
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_state = {
            'model': self.model,
            'scaler': self.scaler,
            'n_regimes': self.n_regimes,
            'covariance_type': self.covariance_type,
            'features': self.features,
            'regime_names': self.regime_names,
            'is_fitted': self.is_fitted
        }
        
        # Also save per-ticker models if they exist
        if hasattr(self, 'models'):
            model_state['models'] = self.models
            model_state['scalers'] = self.scalers
        
        with open(save_path, 'wb') as f:
            pickle.dump(model_state, f)
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: str):
        """
        Load HMM model from disk
        
        Args:
            path: Path to saved model
        """
        with open(path, 'rb') as f:
            model_state = pickle.load(f)
        
        self.model = model_state['model']
        self.scaler = model_state['scaler']
        self.n_regimes = model_state['n_regimes']
        self.covariance_type = model_state['covariance_type']
        self.features = model_state['features']
        self.regime_names = model_state['regime_names']
        self.is_fitted = model_state['is_fitted']
        
        if 'models' in model_state:
            self.models = model_state['models']
            self.scalers = model_state['scalers']
        
        logger.info(f"Model loaded from {path}")
