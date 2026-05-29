"""
Results reporting and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from loguru import logger


class ResultsReporter:
    """
    Generate comprehensive reports and visualizations for model evaluation
    """
    
    def __init__(self, save_dir: str = "reports/evaluation"):
        """
        Initialize results reporter
        
        Args:
            save_dir: Directory to save reports
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_comparison_report(
        self,
        results: Dict[str, Dict],
        benchmark_models: List[str] = None
    ) -> pd.DataFrame:
        """
        Generate model comparison report
        
        Args:
            results: Dictionary of model results
            benchmark_models: List of benchmark model names
            
        Returns:
            DataFrame with comparison results
        """
        rows = []
        
        for model_name, model_results in results.items():
            metrics = model_results.get('regression_metrics', {})
            trading = model_results.get('trading_metrics', {})
            
            row = {'model': model_name}
            
            # Add regression metrics
            for metric, value in metrics.items():
                row[f'reg_{metric}'] = value
            
            # Add trading metrics
            for metric, value in trading.items():
                row[f'trd_{metric}'] = value
            
            rows.append(row)
        
        if not rows:
            return pd.DataFrame()
        
        df = pd.DataFrame(rows)
        
        # Add ranking for key metrics
        if 'reg_rmse' in df.columns:
            df['rmse_rank'] = df['reg_rmse'].rank()
        if 'reg_r2' in df.columns:
            df['r2_rank'] = df['reg_r2'].rank(ascending=False)
        if 'trd_sharpe_ratio' in df.columns:
            df['sharpe_rank'] = df['trd_sharpe_ratio'].rank(ascending=False)
        
        # Add overall rank
        rank_cols = [c for c in df.columns if c.endswith('_rank')]
        if rank_cols:
            df['overall_rank'] = df[rank_cols].mean(axis=1)
            df = df.sort_values('overall_rank')
        
        # Save report
        df.to_csv(self.save_dir / "model_comparison.csv", index=False)
        logger.info(f"Saved comparison report to {self.save_dir / 'model_comparison.csv'}")
        
        return df
    
    def plot_forecast_comparison(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        title: str = "Forecast Comparison",
        save: bool = True
    ) -> plt.Figure:
        """
        Plot forecast comparison across models
        
        Args:
            y_true: True values
            predictions: Dictionary of model predictions
            title: Plot title
            save: Whether to save figure
            
        Returns:
            Matplotlib figure
        """
        # Limit to first 100 points for clarity
        n_points = min(100, len(y_true))
        y_true_plot = y_true[:n_points]
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # Time series plot
        ax1 = axes[0]
        ax1.plot(y_true_plot, label='Actual', color='black', linewidth=2, alpha=0.8)
        
        # Use a colormap for different models
        colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
        for (model_name, pred), color in zip(predictions.items(), colors):
            pred_plot = pred[:n_points]
            ax1.plot(pred_plot, label=model_name, color=color, linewidth=1.5, alpha=0.7)
        
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Value')
        ax1.set_title(title)
        ax1.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax1.grid(True, alpha=0.3)
        
        # Error plot
        ax2 = axes[1]
        for (model_name, pred), color in zip(predictions.items(), colors):
            pred_plot = pred[:n_points]
            errors = y_true_plot - pred_plot
            ax2.plot(errors, label=f'{model_name} Error', color=color, alpha=0.7, linewidth=1)
        
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Error')
        ax2.set_title('Forecast Errors')
        ax2.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(self.save_dir / "forecast_comparison.png", dpi=150, bbox_inches='tight')
            logger.info(f"Saved forecast plot to {self.save_dir / 'forecast_comparison.png'}")
        
        return fig
    
    def generate_latex_table(
        self,
        df: pd.DataFrame,
        title: str = "Model Comparison Results",
        label: str = "tab:model_comparison",
        save: bool = True
    ) -> str:
        """
        Generate LaTeX table from results dataframe
        
        Args:
            df: Results dataframe
            title: Table title
            label: Table label
            save: Whether to save to file
            
        Returns:
            LaTeX table string
        """
        # Format numbers
        formatted_df = df.copy()
        
        for col in formatted_df.columns:
            if formatted_df[col].dtype in ['float64', 'float32']:
                if 'p_value' in col:
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}")
                elif any(m in col for m in ['rmse', 'mae', 'mse']):
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}")
                elif any(m in col for m in ['r2', 'mda', 'win_rate']):
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.2%}")
                else:
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.3f}")
        
        # Generate LaTeX table
        latex = "\\begin{table}[htbp]\n"
        latex += "\\centering\n"
        latex += "\\caption{" + title + "}\n"
        latex += "\\label{" + label + "}\n"
        latex += "\\begin{tabular}{l" + "c" * (len(formatted_df.columns) - 1) + "}\n"
        latex += "\\toprule\n"
        
        # Column headers
        latex += " & ".join(formatted_df.columns) + " \\\\\n"
        latex += "\\midrule\n"
        
        # Rows
        for _, row in formatted_df.iterrows():
            row_str = " & ".join(str(v) for v in row.values)
            latex += row_str + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        if save:
            with open(self.save_dir / "results_table.tex", 'w') as f:
                f.write(latex)
            logger.info(f"Saved LaTeX table to {self.save_dir / 'results_table.tex'}")
        
        return latex
    
    def generate_summary_report(
        self,
        results: Dict[str, Any]
    ) -> str:
        """
        Generate a comprehensive summary report
        
        Args:
            results: Model evaluation results
            
        Returns:
            Summary report string
        """
        report = []
        report.append("=" * 80)
        report.append("MODEL EVALUATION SUMMARY REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Model results
        if 'model_results' in results:
            for model_name, model_result in results['model_results'].items():
                report.append(f"\n{model_name.upper()}")
                report.append("-" * 40)
                
                if 'regression_metrics' in model_result:
                    report.append("Regression Metrics:")
                    metrics = model_result['regression_metrics']
                    for metric, value in metrics.items():
                        report.append(f"  {metric.upper()}: {value:.4f}")
                
                if 'trading_metrics' in model_result:
                    report.append("\nTrading Metrics:")
                    metrics = model_result['trading_metrics']
                    for metric, value in metrics.items():
                        if 'sharpe' in metric or 'ratio' in metric:
                            report.append(f"  {metric}: {value:.4f}")
                        else:
                            report.append(f"  {metric}: {value:.2f}")
        
        # Benchmark comparison
        if 'benchmark_results' in results and results['benchmark_results']:
            report.append("\n" + "=" * 80)
            report.append("BENCHMARK COMPARISON")
            report.append("=" * 80)
            
            for bench_name, bench_result in results['benchmark_results'].items():
                report.append(f"\n{bench_name.upper()}:")
                if 'regression_metrics' in bench_result:
                    report.append(f"  RMSE: {bench_result['regression_metrics'].get('rmse', 0):.4f}")
                    report.append(f"  MAE: {bench_result['regression_metrics'].get('mae', 0):.4f}")
                    report.append(f"  R²: {bench_result['regression_metrics'].get('r2', 0):.4f}")
        
        report.append("")
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        report_str = "\n".join(report)
        
        # Save report
        with open(self.save_dir / "summary_report.txt", 'w') as f:
            f.write(report_str)
        logger.info(f"Saved summary report to {self.save_dir / 'summary_report.txt'}")
        
        return report_str