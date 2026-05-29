#!/usr/bin/env python3
"""
Script to download and process data for the project
"""

import sys
import argparse
import json
import torch
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger
from src.pipeline.data_pipeline import DataPipeline
from loguru import logger


def main():
    parser = argparse.ArgumentParser(description="Download and process financial data")
    parser.add_argument("--config",           type=str, default="config.yaml")
    parser.add_argument("--tickers",          nargs="+")
    parser.add_argument("--start-date",       type=str)
    parser.add_argument("--end-date",         type=str)
    parser.add_argument("--sequence-length",  type=int, default=60)
    parser.add_argument("--batch-size",       type=int, default=32)
    parser.add_argument("--force-refresh",    action="store_true")
    args = parser.parse_args()

    config = ConfigLoader(args.config)
    setup_logger(config.get('logging.level', 'INFO'))

    tickers         = args.tickers       or config.get('data.stocks')
    start_date      = args.start_date    or config.get('data.date_range.start')
    end_date        = args.end_date      or config.get('data.date_range.end')
    sequence_length = args.sequence_length or config.get('data.sequence_length', 60)
    batch_size      = args.batch_size    or config.get('data.batch_size', 32)

    # FIX: read target_column from config (defaults to 'return')
    target_column = config.get('data.target_column', 'return')

    logger.info("=" * 60)
    logger.info("DATA PIPELINE EXECUTION")
    logger.info("=" * 60)
    logger.info(f"Tickers:         {tickers}")
    logger.info(f"Date range:      {start_date} to {end_date}")
    logger.info(f"Sequence length: {sequence_length}")
    logger.info(f"Target column:   {target_column}")
    logger.info("=" * 60)

    pipeline = DataPipeline(config.config)

    try:
        # Step 1: collect + process
        logger.info("\n[Step 1] Running data collection and processing...")
        data_splits = pipeline.run(tickers, start_date, end_date)

        # Step 2: save parquet splits
        logger.info("\n[Step 2] Saving processed data...")
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)

        for split_name, split_data in data_splits.items():
            out = output_dir / f"{split_name}_data.parquet"
            split_data.to_parquet(out)
            logger.info(f"  ✓ {split_name}: {len(split_data)} rows → {out}")

        # Step 3: create sequences (per-ticker, correct target)
        logger.info("\n[Step 3] Creating sequences for model training...")
        sequences = pipeline.prepare_sequences(
            data_splits,
            sequence_length=sequence_length,
            batch_size=batch_size,
        )

        # Step 4: save .pt files
        logger.info("\n[Step 4] Saving sequences...")
        for split_name, (X, y) in sequences.items():
            torch.save(X, output_dir / f"X_{split_name}.pt")
            torch.save(y, output_dir / f"y_{split_name}.pt")
            logger.info(f"  ✓ {split_name}: X={X.shape}, y={y.shape}")

        # Step 5: save sequence_info.json — FIX: use actual target_column
        sequence_info = {
            'sequence_length':  sequence_length,
            'feature_columns':  pipeline.feature_columns,
            'train_samples':    int(sequences['train'][0].shape[0]),
            'val_samples':      int(sequences['validation'][0].shape[0]),
            'test_samples':     int(sequences['test'][0].shape[0]),
            'feature_dim':      int(sequences['train'][0].shape[2]),
            'target_column':    target_column,          # was hardcoded 'close'
            'date_range':       {'start': start_date, 'end': end_date},
            'tickers':          tickers,
        }

        info_path = output_dir / "sequence_info.json"
        with open(info_path, 'w') as f:
            json.dump(sequence_info, f, indent=2, default=str)
        logger.info(f"  ✓ sequence_info.json saved (target='{target_column}')")

        # Step 6: summary statistics
        logger.info("\n[Step 6] Generating summary statistics...")
        all_data = pd.concat(data_splits.values(), ignore_index=True)
        date_min = all_data['date'].min()
        date_max = all_data['date'].max()

        stats = {
            'total_rows': int(len(all_data)),
            'date_range': {
                'min': date_min.strftime('%Y-%m-%d') if hasattr(date_min, 'strftime') else str(date_min),
                'max': date_max.strftime('%Y-%m-%d') if hasattr(date_max, 'strftime') else str(date_max),
            },
            'tickers':        int(all_data['ticker'].nunique()),
            'features':       len(pipeline.feature_columns),
            'missing_values': {k: int(v) for k, v in all_data.isnull().sum().items() if v > 0},
            'price_stats': {
                'mean': float(all_data['close'].mean()),
                'std':  float(all_data['close'].std()),
                'min':  float(all_data['close'].min()),
                'max':  float(all_data['close'].max()),
            },
        }

        if 'return' in all_data.columns:
            stats['return_stats'] = {
                'mean': float(all_data['return'].mean() * 100),
                'std':  float(all_data['return'].std()  * 100),
                'min':  float(all_data['return'].min()  * 100),
                'max':  float(all_data['return'].max()  * 100),
            }

        with open(output_dir / "data_statistics.json", 'w') as f:
            json.dump(stats, f, indent=2, default=str)
        logger.info("  ✓ data_statistics.json saved")

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("DATA PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info(f"\n📊 Data Summary:")
        logger.info(f"  • Total rows:        {stats['total_rows']:,}")
        logger.info(f"  • Date range:        {stats['date_range']['min']} → {stats['date_range']['max']}")
        logger.info(f"  • Tickers:           {stats['tickers']}")
        logger.info(f"  • Feature dim:       {stats['features']}")
        logger.info(f"  • Target column:     {target_column}")
        logger.info(f"  • Train samples:     {sequence_info['train_samples']:,}")
        logger.info(f"  • Val samples:       {sequence_info['val_samples']:,}")
        logger.info(f"  • Test samples:      {sequence_info['test_samples']:,}")

        if 'return_stats' in stats:
            logger.info(f"\n📉 Return Statistics:")
            logger.info(f"  • Mean daily return: {stats['return_stats']['mean']:.3f}%")
            logger.info(f"  • Daily volatility:  {stats['return_stats']['std']:.3f}%")
            logger.info(f"  • Return range:      {stats['return_stats']['min']:.3f}% → {stats['return_stats']['max']:.3f}%")

        logger.info("\n✅ Ready to train — run: python scripts/train_model.py --config config.yaml")

    except Exception as e:
        logger.error(f"❌ Data pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()