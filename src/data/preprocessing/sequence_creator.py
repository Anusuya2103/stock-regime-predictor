"""
Create sequences for time series models
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.preprocessing import StandardScaler
from loguru import logger

class SequenceCreator:
    """Create sequences for LSTM models"""
    
    def __init__(
        self,
        sequence_length: int = 60,
        feature_columns: List[str] = None,
        target_column: str = 'close',
        scaler_type: str = 'standard'
    ):
        """
        Initialize sequence creator
        
        Args:
            sequence_length: Number of timesteps in each sequence
            feature_columns: List of feature column names
            target_column: Target column name
            scaler_type: Type of scaler ('standard' or 'minmax')
        """
        self.sequence_length = sequence_length
        self.feature_columns = feature_columns or []
        self.target_column = target_column
        self.scaler_type = scaler_type
        
        self.feature_scaler = None
        self.target_scaler = None
        
    def fit_scalers(self, train_data: pd.DataFrame):
        """Fit scalers on training data"""
        # Feature scaler
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        
        # Fit feature scaler
        if self.feature_columns:
            feature_data = train_data[self.feature_columns].values
            self.feature_scaler.fit(feature_data)
        
        # Fit target scaler
        target_data = train_data[[self.target_column]].values
        self.target_scaler.fit(target_data)
        
        logger.info(f"Scalers fitted on {len(train_data)} samples")
    
    def scale_features(self, data: pd.DataFrame) -> np.ndarray:
        """Scale features"""
        if self.feature_scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scalers first.")
        
        if not self.feature_columns:
            return np.array([])
        
        features = data[self.feature_columns].values
        return self.feature_scaler.transform(features)
    
    def scale_target(self, data: pd.DataFrame) -> np.ndarray:
        """Scale target"""
        if self.target_scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scalers first.")
        
        target = data[[self.target_column]].values
        return self.target_scaler.transform(target)
    
    def inverse_scale_target(self, scaled_target: np.ndarray) -> np.ndarray:
        """Inverse transform scaled target"""
        if self.target_scaler is None:
            raise ValueError("Scaler not fitted.")
        
        return self.target_scaler.inverse_transform(scaled_target)
    
    def create_sequences(
        self,
        data: pd.DataFrame,
        include_target: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create sequences from data
        
        Args:
            data: DataFrame with features and target
            include_target: Whether to include target values
            
        Returns:
            Tuple of (features_sequences, target_sequences)
        """
        if self.feature_scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scalers first.")
        
        # Scale features
        if self.feature_columns:
            features_scaled = self.scale_features(data)
        else:
            features_scaled = np.zeros((len(data), 1))
        
        # Create sequences
        X = []
        y = [] if include_target else None
        
        for i in range(len(data) - self.sequence_length):
            X.append(features_scaled[i:i + self.sequence_length])
            
            if include_target:
                target_scaled = self.scale_target(data.iloc[i + self.sequence_length:i + self.sequence_length + 1])
                y.append(target_scaled[0])
        
        X = np.array(X)
        if include_target:
            y = np.array(y)
        
        logger.info(f"Created {len(X)} sequences of length {self.sequence_length}")
        
        return X, y
