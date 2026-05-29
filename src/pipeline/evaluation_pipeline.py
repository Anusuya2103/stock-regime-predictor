"""
Complete evaluation pipeline for model assessment
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Any, Tuple, Callable
from loguru import logger
from pathlib import Path

from src.evaluation.metrics.regression_metrics import RegressionMetrics
from src.evaluation.metrics.trading_metrics import TradingMetrics
from src.evaluation.metrics.statistical_tests import StatisticalTests
from src.evaluation.benchmarks.benchmark_models import BenchmarkModels
from src.evaluation.reporters.results_reporter import ResultsReporter

class EvaluationPipeline:
    """
    Complete evaluation pipeline for HMM-Gated BiLSTM
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize evaluation pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.results_reporter = ResultsReporter()
        self.benchmark_models = BenchmarkModels()
        
        # Get evaluation config
        eval_config = config.get('evaluation', {})
        self.include_benchmarks = eval_config.get('include_benchmarks', True)
        
        # Storage
        self.model_results = {}
        self.benchmark_results = {}
    
    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        regime_test: Optional[np.ndarray] = None,
        model_name: str = "hmm_gated_bilstm"
    ) -> Dict[str, Any]:
        """
        Evaluate a single model on test data
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            regime_test: Test regime probabilities
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating model: {model_name}")
        
        # Convert to tensor if needed
        if isinstance(X_test, np.ndarray):
            X_test_tensor = torch.FloatTensor(X_test)
        else:
            X_test_tensor = X_test
        
        if regime_test is not None:
            if isinstance(regime_test, np.ndarray):
                regime_tensor = torch.FloatTensor(regime_test)
            else:
                regime_tensor = regime_test
        else:
            regime_tensor = None
        
        # Make predictions using the model's forward method
        model.eval()
        with torch.no_grad():
            if regime_tensor is not None:
                predictions_tensor = model(X_test_tensor, regime_tensor)
            else:
                predictions_tensor = model(X_test_tensor)
            
            # Handle if model returns tuple (like ensemble)
            if isinstance(predictions_tensor, tuple):
                predictions_tensor = predictions_tensor[0]
            
            predictions = predictions_tensor.numpy().flatten()
        
        # Calculate metrics
        regression_metrics = RegressionMetrics.all_metrics(y_test, predictions)
        
        # Trading metrics
        returns = TradingMetrics.calculate_returns(predictions, y_test)
        trading_metrics = TradingMetrics.all_metrics(returns)
        
        results = {
            'model_name': model_name,
            'predictions': predictions,
            'targets': y_test,
            'errors': y_test - predictions,
            'regression_metrics': regression_metrics,
            'trading_metrics': trading_metrics
        }
        
        self.model_results[model_name] = results
        
        return results
    
    def evaluate_benchmarks(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        regime_train: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Evaluate benchmark models
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            regime_train: Training regime probabilities
            
        Returns:
            Dictionary with benchmark results
        """
        logger.info("Evaluating benchmark models...")
        
        # List of benchmarks to evaluate
        benchmarks = [
            ('arima', lambda: self.benchmark_models.arima_model(y_train, y_test)),
            ('garch', lambda: self.benchmark_models.garch_model(y_train, y_test)),
            ('naive', lambda: self.benchmark_models.naive_forecast(y_train, y_test)),
            ('historical_mean', lambda: self.benchmark_models.historical_mean(y_train, y_test)),
            ('random_forest', lambda: self.benchmark_models.random_forest(X_train, y_train, X_test)),
            ('gradient_boosting', lambda: self.benchmark_models.gradient_boosting(X_train, y_train, X_test))
        ]
        
        for name, model_fn in benchmarks:
            try:
                logger.info(f"  Running {name}...")
                predictions = model_fn()
                
                # Calculate metrics
                regression_metrics = RegressionMetrics.all_metrics(y_test, predictions)
                returns = TradingMetrics.calculate_returns(predictions, y_test)
                trading_metrics = TradingMetrics.all_metrics(returns)
                
                self.benchmark_results[name] = {
                    'model_name': name,
                    'predictions': predictions,
                    'targets': y_test,
                    'errors': y_test - predictions,
                    'regression_metrics': regression_metrics,
                    'trading_metrics': trading_metrics
                }
                logger.info(f"    ✓ {name} completed")
            except Exception as e:
                logger.warning(f"  Failed to run {name}: {e}")
        
        return self.benchmark_results
    
    def generate_full_report(
        self,
        save: bool = True
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report
        
        Args:
            save: Whether to save report files
            
        Returns:
            Dictionary with all results
        """
        logger.info("Generating evaluation report...")
        
        report = {
            'model_results': self.model_results,
            'benchmark_results': self.benchmark_results
        }
        
        if save:
            # Generate comparison report
            if self.model_results and self.benchmark_results:
                # Combine all results
                all_results = {**self.model_results, **self.benchmark_results}
                comparison_df = self.results_reporter.generate_comparison_report(all_results)
                report['comparison_df'] = comparison_df
                
                # Plot forecast comparison
                # Get targets from first model
                first_model = list(self.model_results.values())[0]
                y_true = first_model.get('targets', None)
                
                if y_true is not None:
                    # Combine predictions
                    all_predictions = {}
                    for name, res in all_results.items():
                        if 'predictions' in res:
                            all_predictions[name] = res['predictions']
                    
                    self.results_reporter.plot_forecast_comparison(
                        y_true, all_predictions, save=save
                    )
                
                # Generate LaTeX table
                if comparison_df is not None:
                    self.results_reporter.generate_latex_table(
                        comparison_df.head(10),
                        save=save
                    )
                
                # Generate summary report
                summary = self.results_reporter.generate_summary_report(report)
                report['summary'] = summary
        
        logger.info("Evaluation report generated successfully")
        
        return report
