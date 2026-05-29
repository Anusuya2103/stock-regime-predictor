#!/usr/bin/env python3
"""
Script to run regime analysis on financial data
"""

import sys
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger
from src.pipeline.regime_pipeline import RegimePipeline
from loguru import logger

def main():
    """Main function to run regime analysis"""
    parser = argparse.ArgumentParser(description="Run market regime analysis")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--data-path", type=str, default="data/processed/train_data.parquet", help="Path to processed data")
    parser.add_argument("--ticker", type=str, help="Specific ticker to analyze")
    parser.add_argument("--n-regimes", type=int, default=3, help="Number of regimes to detect")
    parser.add_argument("--save", action="store_true", help="Save results")
    parser.add_argument("--visualize", action="store_true", default=True, help="Create visualizations")
    args = parser.parse_args()
    
    # Load configuration
    config = ConfigLoader(args.config)
    
    # Setup logger
    log_level = config.get('logging.level', 'INFO')
    setup_logger(log_level)
    
    logger.info("=" * 60)
    logger.info("REGIME ANALYSIS EXECUTION")
    logger.info("=" * 60)
    
    # Load data
    data_path = Path(args.data_path)
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        logger.info("Run data pipeline first: python scripts/download_data.py")
        return
    
    logger.info(f"\n[Step 1] Loading data from {data_path}")
    df = pd.read_parquet(data_path)
    logger.info(f"  ✓ Loaded {len(df)} rows with {len(df.columns)} columns")
    
    # Filter by ticker if specified
    if args.ticker:
        df = df[df['ticker'] == args.ticker]
        logger.info(f"  ✓ Filtered to ticker: {args.ticker} ({len(df)} rows)")
    
    # Display available columns
    logger.info(f"\n[Step 2] Available columns for regime detection:")
    key_columns = ['volatility', 'volume_ratio', 'atr', 'return', 'close', 'high_low_ratio']
    for col in key_columns:
        if col in df.columns:
            logger.info(f"  ✓ {col}")
        else:
            logger.info(f"  ✗ {col} (not available)")
    
    # Override n_regimes if specified
    if args.n_regimes != 3:
        config.config['hmm']['n_regimes'] = args.n_regimes
    
    # Initialize regime pipeline
    logger.info(f"\n[Step 3] Initializing regime pipeline with {args.n_regimes} regimes...")
    pipeline = RegimePipeline(config.config)
    
    # Run full analysis
    try:
        logger.info(f"\n[Step 4] Running regime detection...")
        results = pipeline.run_full_analysis(df, save_results=args.save)
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("REGIME ANALYSIS SUMMARY")
        logger.info("=" * 60)
        
        # Print regime statistics
        if 'analysis' in results and 'statistics' in results['analysis']:
            stats_df = results['analysis']['statistics']
            logger.info("\n📊 Regime Statistics:")
            logger.info(stats_df.to_string())
        
        # Print regime returns
        if 'analysis' in results and 'regime_returns' in results['analysis']:
            returns_df = results['analysis']['regime_returns']
            logger.info("\n📈 Regime-Conditional Returns:")
            logger.info(returns_df.to_string())
        
        # Print statistical test results
        if 'analysis' in results and 'statistical_tests' in results['analysis']:
            test_results = results['analysis']['statistical_tests']
            logger.info(f"\n🔬 Statistical Tests:")
            logger.info(f"  ANOVA F-statistic: {test_results['anova_f_statistic']:.4f}")
            logger.info(f"  ANOVA p-value: {test_results['anova_p_value']:.4f}")
            logger.info(f"  Regimes significantly different: {test_results['regimes_significantly_different']}")
        
        # Print signal summary
        if 'signals' in results:
            signals = results['signals']
            logger.info(f"\n📊 Trading Signals:")
            logger.info(f"  Total signals generated: {len(signals)}")
            if 'signal' in signals.columns:
                signal_counts = signals['signal'].value_counts()
                for signal_type, count in signal_counts.items():
                    logger.info(f"  • {signal_type}: {count}")
        
        # Print regime distribution
        if 'labels' in results:
            labels = results['labels']
            unique, counts = np.unique(labels, return_counts=True)
            logger.info(f"\n🏷️ Regime Distribution:")
            regime_names = {0: 'Low Volatility', 1: 'Medium Volatility', 2: 'High Volatility'}
            for regime, count in zip(unique, counts):
                percentage = (count / len(labels)) * 100
                name = regime_names.get(regime, f'Regime {regime}')
                logger.info(f"  • {name}: {count} ({percentage:.1f}%)")
        
        # Print transition probabilities
        if 'analysis' in results and 'transitions' in results['analysis']:
            transitions = results['analysis']['transitions']
            if not transitions.empty:
                logger.info(f"\n🔄 Regime Transitions:")
                logger.info(f"  Total transitions: {len(transitions)}")
                
                # Calculate transition frequencies
                trans_counts = transitions.groupby(['from_name', 'to_name']).size().sort_values(ascending=False)
                logger.info("  Most common transitions:")
                for (from_name, to_name), count in trans_counts.head(5).items():
                    logger.info(f"    • {from_name} → {to_name}: {count} times")
        
        # Save results
        if args.save:
            logger.info(f"\n[Step 5] Saving results...")
            save_dir = Path("reports/regime_analysis")
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Save regime labels
            if 'labels' in results:
                np.save(save_dir / "regime_labels.npy", results['labels'])
                logger.info(f"  ✓ Saved regime labels to {save_dir / 'regime_labels.npy'}")
            
            # Save regime probabilities
            if 'probabilities' in results:
                np.save(save_dir / "regime_probabilities.npy", results['probabilities'])
                logger.info(f"  ✓ Saved regime probabilities to {save_dir / 'regime_probabilities.npy'}")
            
            # Save analysis results
            if 'analysis' in results:
                for name, data in results['analysis'].items():
                    if isinstance(data, pd.DataFrame):
                        data.to_csv(save_dir / f"{name}.csv", index=True)
                        logger.info(f"  ✓ Saved {name} to {save_dir / f'{name}.csv'}")
            
            # Save signals
            if 'signals' in results:
                results['signals'].to_csv(save_dir / "trading_signals.csv", index=False)
                logger.info(f"  ✓ Saved trading signals to {save_dir / 'trading_signals.csv'}")
            
            # Save summary report
            summary = {
                'n_regimes': args.n_regimes,
                'ticker': args.ticker if args.ticker else 'all',
                'total_samples': len(df),
                'regime_distribution': {int(r): int(c) for r, c in zip(unique, counts)},
                'regime_percentages': {int(r): float(c/len(labels)*100) for r, c in zip(unique, counts)}
            }
            
            with open(save_dir / "summary.json", 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            logger.info(f"  ✓ Saved summary to {save_dir / 'summary.json'}")
        
        # Display visualization paths
        if 'visualizations' in results:
            logger.info(f"\n📊 Visualizations saved to:")
            for viz_type, path in results['visualizations'].items():
                logger.info(f"  • {viz_type}: {path}")
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ REGIME ANALYSIS COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ Regime analysis failed: {e}")
        raise

if __name__ == "__main__":
    main()
