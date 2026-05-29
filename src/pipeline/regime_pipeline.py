"""
Pipeline for regime detection and analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger
from pathlib import Path

from src.models.regime.hmm_regime_detector import HMMRegimeDetector
from src.models.regime.regime_analyzer import RegimeAnalyzer
from src.models.regime.regime_visualizer import RegimeVisualizer

class RegimePipeline:
    """
    Complete pipeline for regime detection and analysis
    """
    
    def __init__(self, config: Dict):
        """
        Initialize regime pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.detector = None
        self.analyzer = None
        self.visualizer = None
        
        # Get HMM configuration
        hmm_config = config.get('hmm', {})
        self.n_regimes = hmm_config.get('n_regimes', 3)
        self.covariance_type = hmm_config.get('covariance_type', 'full')
        self.n_iter = hmm_config.get('n_iter', 100)
        
        # Features for regime detection
        self.regime_features = hmm_config.get('features', [
            'volatility', 'volume_ratio', 'atr', 'high_low_ratio'
        ])
        
    def detect_regimes(
        self,
        df: pd.DataFrame,
        fit: bool = True,
        save_model: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect regimes in data
        
        Args:
            df: DataFrame with market data
            fit: Whether to fit new model or use existing
            save_model: Whether to save fitted model
            
        Returns:
            Tuple of (regime_labels, regime_probabilities)
        """
        logger.info("Starting regime detection...")
        
        # Prepare features
        df = self._prepare_features(df)
        
        # Initialize or load detector
        if fit or self.detector is None:
            self.detector = HMMRegimeDetector(
                n_regimes=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                features=self.regime_features
            )
            
            # Fit model
            logger.info(f"Fitting HMM with {self.n_regimes} regimes...")
            self.detector.fit(df)
            
            # Save model
            if save_model:
                model_path = Path("models/hmm_model.pkl")
                model_path.parent.mkdir(parents=True, exist_ok=True)
                self.detector.save_model(model_path)
                logger.info(f"Model saved to {model_path}")
        else:
            logger.info("Using existing regime detector")
        
        # Predict regimes
        labels = self.detector.predict(df)
        probabilities = self.detector.predict_proba(df)
        
        # Get regime characteristics
        characteristics = self.detector.get_regime_characteristics(df, labels)
        logger.info(f"Regime characteristics: {characteristics}")
        
        # Initialize analyzer and visualizer
        self.analyzer = RegimeAnalyzer(self.detector)
        self.visualizer = RegimeVisualizer(self.detector)
        
        logger.info("Regime detection completed")
        
        return labels, probabilities
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for regime detection
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional features
        """
        df = df.copy()
        
        # Remove any categorical columns that might cause issues
        categorical_cols = df.select_dtypes(include=['category', 'object']).columns.tolist()
        if categorical_cols:
            logger.info(f"Dropping categorical columns: {categorical_cols}")
            df = df.drop(columns=categorical_cols)
        
        # Add absolute returns if return exists
        if 'return' in df.columns:
            df['return_abs'] = df['return'].abs()
        
        # Calculate high_low_ratio if not present
        if 'high_low_ratio' not in df.columns and 'high' in df.columns and 'low' in df.columns and 'close' in df.columns:
            df['high_low_ratio'] = (df['high'] - df['low']) / df['close']
        
        # Calculate volume_ratio if volume_ma exists
        if 'volume_ratio' not in df.columns and 'volume' in df.columns:
            df['volume_ma'] = df['volume'].rolling(20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_ma']
        
        # Ensure all required features exist
        for feature in self.regime_features:
            if feature not in df.columns:
                logger.warning(f"Feature {feature} not found. Creating with zeros.")
                df[feature] = 0.0
        
        # Handle any missing values - use ffill and bfill instead of deprecated method
        df = df.ffill().bfill().fillna(0)
        
        # Ensure all numeric columns are float
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].astype(float)
        
        return df
    
    def analyze_regimes(
        self,
        df: pd.DataFrame,
        labels: np.ndarray
    ) -> Dict[str, pd.DataFrame]:
        """
        Perform comprehensive regime analysis
        
        Args:
            df: DataFrame with market data
            labels: Regime labels
            
        Returns:
            Dictionary with analysis results
        """
        if self.analyzer is None:
            raise ValueError("Run detect_regimes() first")
        
        logger.info("Starting regime analysis...")
        
        results = {}
        
        # 1. Basic regime statistics
        results['statistics'] = self.analyzer.calculate_regime_statistics(df, labels)
        
        # 2. Transition analysis
        results['transitions'] = self.analyzer.analyze_regime_transitions(labels, df.index)
        
        # 3. Regime-conditional returns
        results['regime_returns'] = self.analyzer.calculate_regime_returns(df, labels)
        
        # 4. Statistical tests
        results['statistical_tests'] = self.analyzer.test_regime_differences(df, labels)
        
        logger.info("Regime analysis completed")
        
        return results
    
    def create_visualizations(
        self,
        df: pd.DataFrame,
        labels: np.ndarray,
        save_dir: str = "reports/figures"
    ) -> Dict[str, str]:
        """
        Create regime visualizations
        
        Args:
            df: DataFrame with market data
            labels: Regime labels
            save_dir: Directory to save figures
            
        Returns:
            Dictionary with paths to saved figures
        """
        if self.visualizer is None:
            raise ValueError("Run detect_regimes() first")
        
        logger.info("Creating visualizations...")
        
        # Import matplotlib here to avoid issues
        import matplotlib.pyplot as plt
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        try:
            # 1. Regime timeline
            fig = self.visualizer.plot_regime_timeline(df, labels)
            path = save_path / "regime_timeline.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            saved_files['timeline'] = str(path)
            plt.close(fig)
            logger.info(f"  ✓ Saved regime timeline to {path}")
        except Exception as e:
            logger.warning(f"Could not create timeline plot: {e}")
        
        try:
            # 2. Transition matrix
            fig = self.visualizer.plot_regime_transition_matrix(labels)
            path = save_path / "transition_matrix.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            saved_files['transition_matrix'] = str(path)
            plt.close(fig)
            logger.info(f"  ✓ Saved transition matrix to {path}")
        except Exception as e:
            logger.warning(f"Could not create transition matrix plot: {e}")
        
        try:
            # 3. Regime heatmap
            fig = self.visualizer.plot_regime_heatmap(labels)
            path = save_path / "regime_heatmap.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            saved_files['heatmap'] = str(path)
            plt.close(fig)
            logger.info(f"  ✓ Saved regime heatmap to {path}")
        except Exception as e:
            logger.warning(f"Could not create heatmap plot: {e}")
        
        logger.info(f"Visualizations saved to {save_dir}")
        
        return saved_files
    
    def generate_trading_signals(
        self,
        probabilities: np.ndarray,
        threshold: float = 0.6
    ) -> pd.DataFrame:
        """
        Generate trading signals based on regime probabilities
        
        Args:
            probabilities: Regime probabilities from HMM
            threshold: Confidence threshold for signals
            
        Returns:
            DataFrame with trading signals
        """
        if self.analyzer is None:
            raise ValueError("Run detect_regimes() first")
        
        signals = self.analyzer.get_regime_forecast_signals(probabilities, threshold)
        
        return signals
    
    def run_full_analysis(
        self,
        df: pd.DataFrame,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete regime analysis pipeline
        
        Args:
            df: DataFrame with market data
            save_results: Whether to save results
            
        Returns:
            Dictionary with all results
        """
        logger.info("Running complete regime analysis pipeline...")
        
        # Step 1: Detect regimes
        labels, probabilities = self.detect_regimes(df)
        
        # Step 2: Analyze regimes
        analysis_results = self.analyze_regimes(df, labels)
        
        # Step 3: Create visualizations
        viz_paths = self.create_visualizations(df, labels)
        
        # Step 4: Generate signals
        signals = self.generate_trading_signals(probabilities)
        
        # Compile results
        results = {
            'labels': labels,
            'probabilities': probabilities,
            'analysis': analysis_results,
            'visualizations': viz_paths,
            'signals': signals,
            'detector': self.detector
        }
        
        # Save results
        if save_results:
            self._save_results(results)
        
        logger.info("Complete regime analysis finished")
        
        return results
    
    def _save_results(self, results: Dict):
        """
        Save analysis results
        
        Args:
            results: Results dictionary
        """
        save_dir = Path("reports/regime_analysis")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save labels and probabilities
        if 'labels' in results:
            np.save(save_dir / "regime_labels.npy", results['labels'])
        
        if 'probabilities' in results:
            np.save(save_dir / "regime_probabilities.npy", results['probabilities'])
        
        # Save analysis results
        if 'analysis' in results:
            for name, data in results['analysis'].items():
                if isinstance(data, pd.DataFrame):
                    data.to_csv(save_dir / f"{name}.csv", index=True)
        
        # Save signals
        if 'signals' in results:
            results['signals'].to_csv(save_dir / "trading_signals.csv", index=False)
        
        logger.info(f"Results saved to {save_dir}")
