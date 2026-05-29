"""
Data scaling utilities for preprocessing
"""

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Optional, Union, Dict, Any
from loguru import logger

def get_scaler(scaler_type: str = 'standard', **kwargs) -> Union[StandardScaler, MinMaxScaler, RobustScaler]:
    """
    Get a scaler instance based on type
    
    Args:
        scaler_type: Type of scaler ('standard', 'minmax', 'robust')
        **kwargs: Additional arguments for the scaler
        
    Returns:
        Scaler instance
    """
    scaler_type = scaler_type.lower()
    
    if scaler_type == 'standard':
        return StandardScaler(**kwargs)
    elif scaler_type == 'minmax':
        return MinMaxScaler(**kwargs)
    elif scaler_type == 'robust':
        return RobustScaler(**kwargs)
    else:
        logger.warning(f"Unknown scaler type '{scaler_type}', using StandardScaler")
        return StandardScaler(**kwargs)


class DataScaler:
    """
    Comprehensive data scaler for financial time series
    """
    
    def __init__(self, scaler_type: str = 'standard', feature_range: tuple = (0, 1)):
        """
        Initialize data scaler
        
        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
            feature_range: Feature range for MinMaxScaler (min, max)
        """
        self.scaler_type = scaler_type
        self.feature_range = feature_range
        self.feature_scaler = None
        self.target_scaler = None
        self.is_fitted = False
        
    def fit(self, data: np.ndarray, feature_indices: Optional[np.ndarray] = None):
        """
        Fit scaler to data
        
        Args:
            data: Input data array
            feature_indices: Indices of features to scale (if None, scale all)
        """
        if feature_indices is not None:
            data_to_fit = data[:, feature_indices]
        else:
            data_to_fit = data
            
        self.feature_scaler = get_scaler(self.scaler_type)
        self.feature_scaler.fit(data_to_fit)
        self.is_fitted = True
        
        logger.info(f"Scaler fitted on data with shape {data_to_fit.shape}")
        
    def transform(self, data: np.ndarray, feature_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform data using fitted scaler
        
        Args:
            data: Input data array
            feature_indices: Indices of features to scale
            
        Returns:
            Scaled data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        if feature_indices is not None:
            data_to_transform = data[:, feature_indices]
            scaled_features = self.feature_scaler.transform(data_to_transform)
            
            # Create output array with original shape
            result = data.copy()
            result[:, feature_indices] = scaled_features
            return result
        else:
            return self.feature_scaler.transform(data)
    
    def inverse_transform(self, data: np.ndarray, feature_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Inverse transform scaled data
        
        Args:
            data: Scaled data
            feature_indices: Indices of features to inverse scale
            
        Returns:
            Original scale data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        if feature_indices is not None:
            data_to_inverse = data[:, feature_indices]
            inverse_features = self.feature_scaler.inverse_transform(data_to_inverse)
            
            # Create output array with original shape
            result = data.copy()
            result[:, feature_indices] = inverse_features
            return result
        else:
            return self.feature_scaler.inverse_transform(data)
    
    def fit_target(self, target: np.ndarray):
        """
        Fit scaler for target variable
        
        Args:
            target: Target array
        """
        self.target_scaler = get_scaler(self.scaler_type)
        self.target_scaler.fit(target.reshape(-1, 1))
        logger.info("Target scaler fitted")
    
    def transform_target(self, target: np.ndarray) -> np.ndarray:
        """
        Transform target variable
        
        Args:
            target: Target array
            
        Returns:
            Scaled target
        """
        if self.target_scaler is None:
            raise ValueError("Target scaler not fitted. Call fit_target() first.")
        
        return self.target_scaler.transform(target.reshape(-1, 1)).flatten()
    
    def inverse_transform_target(self, target: np.ndarray) -> np.ndarray:
        """
        Inverse transform target variable
        
        Args:
            target: Scaled target array
            
        Returns:
            Original scale target
        """
        if self.target_scaler is None:
            raise ValueError("Target scaler not fitted. Call fit_target() first.")
        
        return self.target_scaler.inverse_transform(target.reshape(-1, 1)).flatten()


class TimeSeriesScaler:
    """
    Specialized scaler for time series data that handles lookback windows
    """
    
    def __init__(self, scaler_type: str = 'standard'):
        """
        Initialize time series scaler
        
        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.is_fitted = False
        
    def fit(self, data: np.ndarray, axis: int = 0):
        """
        Fit scaler to time series data
        
        Args:
            data: Input data of shape (samples, features) or (samples, timesteps, features)
            axis: Axis to fit along (0 = samples, 1 = timesteps)
        """
        # Reshape if 3D
        original_shape = data.shape
        if len(original_shape) == 3:
            data_reshaped = data.reshape(-1, original_shape[-1])
        else:
            data_reshaped = data
        
        self.scaler = get_scaler(self.scaler_type)
        self.scaler.fit(data_reshaped)
        self.is_fitted = True
        
        logger.info(f"Time series scaler fitted on data with shape {data_reshaped.shape}")
        
    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Transform time series data
        
        Args:
            data: Input data
            
        Returns:
            Scaled data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        original_shape = data.shape
        
        if len(original_shape) == 3:
            data_reshaped = data.reshape(-1, original_shape[-1])
            scaled = self.scaler.transform(data_reshaped)
            return scaled.reshape(original_shape)
        else:
            return self.scaler.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled data
        
        Args:
            data: Scaled data
            
        Returns:
            Original scale data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        original_shape = data.shape
        
        if len(original_shape) == 3:
            data_reshaped = data.reshape(-1, original_shape[-1])
            inverse = self.scaler.inverse_transform(data_reshaped)
            return inverse.reshape(original_shape)
        else:
            return self.scaler.inverse_transform(data)


def scale_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    scaler_type: str = 'standard'
) -> Dict[str, np.ndarray]:
    """
    Scale training and test data consistently
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training targets
        y_test: Test targets
        scaler_type: Type of scaler
        
    Returns:
        Dictionary with scaled data
    """
    # Scale features
    feature_scaler = get_scaler(scaler_type)
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)
    
    # Scale targets
    target_scaler = get_scaler(scaler_type)
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train_scaled,
        'y_test': y_test_scaled,
        'feature_scaler': feature_scaler,
        'target_scaler': target_scaler
    }
