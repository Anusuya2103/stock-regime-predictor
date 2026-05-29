#!/usr/bin/env python3
"""
Script to evaluate trained models
"""

import sys
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger
from src.pipeline.evaluation_pipeline import EvaluationPipeline
from src.models.neural.model_factory import ModelFactory
from src.models.regime.hmm_regime_detector import HMMRegimeDetector
from src.evaluation.metrics.regression_metrics import RegressionMetrics
from src.evaluation.metrics.trading_metrics import TradingMetrics
from src.evaluation.metrics.statistical_tests import StatisticalTests
from loguru import logger

def to_numpy(arr):
    """Convert torch tensor to numpy if needed"""
    if hasattr(arr, 'numpy'):
        return arr.numpy()
    return arr

def load_model(model_path: str, input_dim: int, num_regimes: int, device: str = 'cpu'):
    """Load trained model"""
    logger.info(f"Loading model from {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Get config from checkpoint or use defaults
    config = checkpoint.get('config', {})
    model_config = config.get('model', {})
    
    model = ModelFactory.create_model(
        model_type=model_config.get('type', 'hmm_gated_bilstm'),
        input_dim=input_dim,
        config=model_config,
        num_regimes=num_regimes
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    logger.info(f"  ✓ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    return model, checkpoint

def load_regime_detector(hmm_path: str):
    """Load trained regime detector"""
    if not Path(hmm_path).exists():
        logger.warning(f"HMM model not found at {hmm_path}")
        return None
    
    detector = HMMRegimeDetector()
    detector.load_model(hmm_path)
    logger.info(f"  ✓ HMM detector loaded")
    return detector

def load_sequences(sequences_path: Path):
    """Load all sequences"""
    X_test = torch.load(sequences_path / "X_test.pt", weights_only=False)
    y_test = torch.load(sequences_path / "y_test.pt", weights_only=False)
    
    # Try to load train sequences for benchmark training
    X_train = None
    y_train = None
    if (sequences_path / "X_train.pt").exists():
        X_train = torch.load(sequences_path / "X_train.pt", weights_only=False)
        y_train = torch.load(sequences_path / "y_train.pt", weights_only=False)
    
    # Convert to numpy for sklearn compatibility
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.numpy()
        y_train = y_train.numpy()
    if isinstance(X_test, torch.Tensor):
        X_test = X_test.numpy()
        y_test = y_test.numpy()
    
    return X_train, y_train, X_test, y_test

def plot_evaluation_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path
):
    """Plot evaluation results"""
    # Ensure 1D arrays and same length
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Take first 500 points for visualization if too many
    n_points = min(500, len(y_true))
    y_true = y_true[:n_points]
    y_pred = y_pred[:n_points]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Actual vs Predicted scatter
    axes[0, 0].scatter(y_true, y_pred, alpha=0.5, s=10)
    
    # Add diagonal line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    axes[0, 0].set_xlabel('Actual Price')
    axes[0, 0].set_ylabel('Predicted Price')
    axes[0, 0].set_title('Actual vs Predicted')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Residuals over time
    residuals = y_true - y_pred
    axes[0, 1].plot(residuals, alpha=0.7, linewidth=1)
    axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=1)
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Residual')
    axes[0, 1].set_title('Residuals Over Time')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Residual distribution
    axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=1)
    axes[1, 0].set_xlabel('Residual')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Residual Distribution')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"  ✓ Evaluation plots saved to {save_path}")
    plt.close()

def plot_model_comparison(
    model_results: dict,
    benchmark_results: dict,
    save_path: Path
):
    """Plot model comparison bar chart"""
    metrics = ['RMSE', 'MAE', 'R2', 'MDA']
    
    # Prepare data
    models = list(model_results.keys()) + list(benchmark_results.keys())
    data = {}
    
    for metric in metrics:
        data[metric] = []
        for name, results in model_results.items():
            if 'regression_metrics' in results:
                # Handle case-insensitive metric names
                if metric == 'R2':
                    metric_key = 'r2'
                elif metric == 'MDA':
                    metric_key = 'mda'
                else:
                    metric_key = metric.lower()
                
                data[metric].append(results['regression_metrics'].get(metric_key, 0))
            else:
                data[metric].append(results.get(metric.lower(), 0))
        
        for name, results in benchmark_results.items():
            if 'regression_metrics' in results:
                if metric == 'R2':
                    metric_key = 'r2'
                elif metric == 'MDA':
                    metric_key = 'mda'
                else:
                    metric_key = metric.lower()
                
                data[metric].append(results['regression_metrics'].get(metric_key, 0))
            else:
                data[metric].append(results.get(metric.lower(), 0))
    
    # Create plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        values = data[metric]
        # Use different colors for our model vs benchmarks
        colors = ['#2ecc71' if i == 0 else '#e74c3c' for i in range(len(models))]
        
        bars = axes[idx].barh(models, values, color=colors)
        axes[idx].set_xlabel(metric)
        axes[idx].set_title(f'{metric} Comparison')
        axes[idx].grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, v) in enumerate(zip(bars, values)):
            axes[idx].text(v, bar.get_y() + bar.get_height()/2, 
                          f' {v:.4f}', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"  ✓ Model comparison plot saved to {save_path}")
    plt.close()

def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="Evaluate HMM-Gated BiLSTM model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--model-path", type=str, default="models/hmm_gated_bilstm.pt", help="Path to model")
    parser.add_argument("--hmm-path", type=str, default="models/hmm_model.pkl", help="Path to HMM model")
    parser.add_argument("--data-path", type=str, default="data/processed", help="Data path")
    parser.add_argument("--run-benchmarks", action="store_true", help="Run benchmark comparisons")
    parser.add_argument("--run-ablation", action="store_true", help="Run ablation study")
    parser.add_argument("--run-statistical-tests", action="store_true", help="Run statistical tests")
    parser.add_argument("--save-results", action="store_true", default=True, help="Save evaluation results")
    args = parser.parse_args()
    
    # Load configuration
    config = ConfigLoader(args.config)
    
    # Setup logger
    log_level = config.get('logging.level', 'INFO')
    setup_logger(log_level)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION EXECUTION")
    logger.info("=" * 60)
    
    # Load data
    logger.info("\n[Step 1] Loading data...")
    data_path = Path(args.data_path)
    
    # Load sequence info
    with open(data_path / "sequence_info.json", 'r') as f:
        sequence_info = json.load(f)
    
    # Load sequences
    X_train, y_train, X_test, y_test = load_sequences(data_path)
    
    if X_test is None:
        logger.error("Failed to load test sequences")
        return
    
    logger.info(f"  ✓ Test data: X {X_test.shape}, y {y_test.shape}")
    if X_train is not None:
        logger.info(f"  ✓ Train data: X {X_train.shape}, y {y_train.shape}")
    
    # Load regime detector
    logger.info("\n[Step 2] Loading regime detector...")
    hmm_detector = load_regime_detector(args.hmm_path)
    
    # Get regime probabilities for test data if available
    regime_test = None
    if hmm_detector is not None:
        # For demonstration, create dummy regime probabilities
        # In production, you would compute these properly
        regime_test = torch.FloatTensor(np.random.rand(len(X_test), 3))
        regime_test = regime_test / regime_test.sum(dim=1, keepdim=True)
        logger.info(f"  ✓ Regime probabilities: {regime_test.shape}")
    
    # Load model
    logger.info("\n[Step 3] Loading model...")
    input_dim = sequence_info['feature_dim']
    num_regimes = config.get('hmm.n_regimes', 3)
    model, checkpoint = load_model(args.model_path, input_dim, num_regimes, device)
    
    # Initialize evaluation pipeline
    pipeline = EvaluationPipeline(config.config)
    
    # Convert tensors to numpy if they are tensors
    if isinstance(X_test, torch.Tensor):
        X_test_np = X_test.numpy()
        y_test_np = y_test.numpy()
    else:
        X_test_np = X_test
        y_test_np = y_test
    
    if isinstance(regime_test, torch.Tensor):
        regime_test_np = regime_test.numpy()
    else:
        regime_test_np = regime_test
    
    # Evaluate model
    logger.info("\n[Step 4] Evaluating model...")
    results = pipeline.evaluate_model(
        model,
        X_test_np,
        y_test_np,
        regime_test_np,
        model_name="hmm_gated_bilstm"
    )
    
    # Print results
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    
    logger.info("\n📊 Regression Metrics:")
    for metric, value in results['regression_metrics'].items():
        logger.info(f"  • {metric.upper()}: {value:.4f}")
    
    logger.info("\n📈 Trading Metrics:")
    for metric, value in results['trading_metrics'].items():
        if 'sharpe' in metric or 'ratio' in metric:
            logger.info(f"  • {metric}: {value:.4f}")
        else:
            logger.info(f"  • {metric}: {value:.2f}")
    
    # Run benchmark comparisons
    if args.run_benchmarks and X_train is not None:
        logger.info("\n[Step 5] Running benchmark comparisons...")
        logger.info("-" * 40)
        
        # Convert to numpy if they are tensors
        if isinstance(X_train, torch.Tensor):
            X_train_np = X_train.numpy()
            y_train_np = y_train.numpy()
        else:
            X_train_np = X_train
            y_train_np = y_train
        
        if isinstance(X_test, torch.Tensor):
            X_test_np = X_test.numpy()
            y_test_np = y_test.numpy()
        else:
            X_test_np = X_test
            y_test_np = y_test
        
        benchmark_results = pipeline.evaluate_benchmarks(
            X_train_np, y_train_np,
            X_test_np, y_test_np
        )
        
        logger.info("\n🏆 Benchmark Results:")
        for name, bench_results in benchmark_results.items():
            logger.info(f"\n  {name.upper()}:")
            logger.info(f"    RMSE: {bench_results['regression_metrics']['rmse']:.4f}")
            logger.info(f"    MAE: {bench_results['regression_metrics']['mae']:.4f}")
            logger.info(f"    R²: {bench_results['regression_metrics']['r2']:.4f}")
            logger.info(f"    Sharpe: {bench_results['trading_metrics']['sharpe_ratio']:.4f}")
    
    # Run statistical tests
    if args.run_statistical_tests and args.run_benchmarks:
        logger.info("\n[Step 6] Running statistical tests...")
        logger.info("-" * 40)
        
        model_errors = results['errors']
        
        for name, bench_results in benchmark_results.items():
            bench_errors = bench_results['errors']
            
            # Diebold-Mariano test
            dm_test = StatisticalTests.diebold_mariano_test(model_errors, bench_errors)
            
            logger.info(f"\n  vs {name.upper()}:")
            logger.info(f"    DM Statistic: {dm_test['dm_statistic']:.4f}")
            logger.info(f"    P-value: {dm_test['p_value']:.4f}")
            logger.info(f"    Model better: {dm_test['model1_better']}")
    
    # Create visualizations
    if args.save_results:
        logger.info("\n[Step 7] Creating visualizations...")
        
        figs_dir = Path("reports/figures")
        figs_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to numpy if they are tensors
        y_test_np = y_test.numpy() if hasattr(y_test, 'numpy') else y_test
        predictions_np = results['predictions'] if isinstance(results['predictions'], np.ndarray) else results['predictions']
        
        # Plot evaluation results
        plot_evaluation_results(
            y_test_np,
            predictions_np,
            figs_dir / "evaluation_results.png"
        )
        
        # Plot model comparison if benchmarks were run
        if args.run_benchmarks:
            all_results = {'hmm_gated_bilstm': results}
            all_results.update(benchmark_results)
            
            # Create comparison plot
            plot_model_comparison(
                {'hmm_gated_bilstm': results},
                benchmark_results,
                figs_dir / "model_comparison.png"
            )
    
    # Save detailed results
    if args.save_results:
        logger.info("\n[Step 8] Saving results...")
        
        results_dir = Path("reports/evaluation")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metrics
        metrics_df = pd.DataFrame([
            results['regression_metrics'],
            results['trading_metrics']
        ]).T
        metrics_df.to_csv(results_dir / "model_metrics.csv")
        logger.info(f"  ✓ Saved metrics to {results_dir / 'model_metrics.csv'}")
        
        # Save predictions - ensure all arrays have same length
        y_test_np = y_test if isinstance(y_test, np.ndarray) else y_test.numpy()
        predictions_np = results['predictions'] if isinstance(results['predictions'], np.ndarray) else results['predictions']
        errors_np = results['errors'] if isinstance(results['errors'], np.ndarray) else results['errors']
        
        # Flatten all to 1D and ensure same length
        y_flat = y_test_np.flatten()
        pred_flat = predictions_np.flatten()
        error_flat = errors_np.flatten()
        
        # Check lengths
        min_len = min(len(y_flat), len(pred_flat), len(error_flat))
        
        predictions_df = pd.DataFrame({
            'actual': y_flat[:min_len],
            'predicted': pred_flat[:min_len],
            'error': error_flat[:min_len]
        })
        predictions_df.to_csv(results_dir / "predictions.csv", index=False)
        logger.info(f"  ✓ Saved predictions to {results_dir / 'predictions.csv'}")
        
        # Save summary report
        summary = {
            'model': 'hmm_gated_bilstm',
            'regression_metrics': results['regression_metrics'],
            'trading_metrics': results['trading_metrics'],
            'test_samples': int(len(y_test)),
            'feature_dim': int(input_dim),
            'num_regimes': int(num_regimes)
        }
        
        # Add best performing benchmark
        if args.run_benchmarks and benchmark_results:
            # Find best benchmark by RMSE
            best_benchmark = min(benchmark_results.keys(), 
                                key=lambda x: benchmark_results[x]['regression_metrics'].get('rmse', float('inf')))
            summary['best_benchmark'] = best_benchmark
            summary['best_benchmark_rmse'] = benchmark_results[best_benchmark]['regression_metrics']['rmse']
        
        with open(results_dir / "evaluation_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"  ✓ Saved summary to {results_dir / 'evaluation_summary.json'}")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ EVALUATION COMPLETED SUCCESSFULLY!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
