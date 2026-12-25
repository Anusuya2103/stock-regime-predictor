#!/usr/bin/env python3
"""Run original, corrected-offline, causal, and causal-CVaR comparisons.

This is intentionally separate from the legacy training scripts. The original
variant uses the existing data/trainer path; all corrected variants exclude the
repository's synthetic news and use timestamp-aligned price-only samples.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error

sys.path.append(str(Path(__file__).parent.parent))

from src.data.collectors.stock_collector import StockCollector
from src.evaluation.metrics.trading_metrics import TradingMetrics
from src.models.neural.hmm_gated_bilstm import HMMGatedBiLSTM
from src.models.training.trainer import ModelTrainer
from src.pipeline.ablation_pipeline import (
    PRICE_FEATURE_COLUMNS,
    RiskAwareHMMGatedBiLSTM,
    SequenceSet,
    _validation_objective,
    build_sequences,
    calendar_cutoffs,
    offline_scaled_features,
    offline_smoothed_regimes,
    prepare_price_features,
    train_time_ordered,
    walk_forward_regimes,
    walk_forward_scaled_features,
)
from src.pipeline.data_pipeline import DataPipeline
from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(input_dim: int, config: Dict[str, Any], risk_aware: bool = False):
    model_config = config.get("model", {})
    model_type = RiskAwareHMMGatedBiLSTM if risk_aware else HMMGatedBiLSTM
    return model_type(
        input_dim=input_dim,
        hidden_dim=int(model_config.get("hidden_dim", 128)),
        num_layers=int(model_config.get("num_layers", 2)),
        num_regimes=int(config.get("hmm", {}).get("n_regimes", 3)),
        dropout=float(model_config.get("dropout", 0.3)),
        bidirectional=bool(model_config.get("bidirectional", True)),
        gate_type=model_config.get("gate_type", "multiplicative"),
        use_attention=bool(model_config.get("use_attention", False)),
    )


def add_next_targets(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["ticker", "date"]).copy()
    grouped = frame.groupby("ticker", sort=False)
    frame["next_return"] = grouped["return"].shift(-1)
    frame["target_date"] = grouped["date"].shift(-1)
    return frame.dropna(subset=["next_return", "target_date"]).reset_index(drop=True)


def load_original_frame(config: Dict[str, Any], raw: pd.DataFrame) -> Tuple[pd.DataFrame, Sequence[str]]:
    """Recreate the legacy input path for the untouched comparison arm."""
    legacy = DataPipeline(config)
    stocks = legacy._add_technical_indicators(raw)
    sentiment = legacy._process_sentiment(
        config["data"]["stocks"],
        config["data"]["date_range"]["start"],
        config["data"]["date_range"]["end"],
    )
    frame = legacy._handle_missing_values(legacy._merge_data(stocks, sentiment))
    frame = add_next_targets(frame)
    return frame, legacy.feature_columns


def load_prices(config: Dict[str, Any]) -> pd.DataFrame:
    collector = StockCollector()
    parts = []
    for ticker in config["data"]["stocks"]:
        part = collector.get_data(
            ticker=ticker,
            start_date=config["data"]["date_range"]["start"],
            end_date=config["data"]["date_range"]["end"],
            use_cache=True,
        )
        if not part.empty:
            parts.append(part)
    if not parts:
        raise ValueError("No stock data was collected.")
    return pd.concat(parts, ignore_index=True)


def restrict_to_keys(samples: SequenceSet, keys: set) -> SequenceSet:
    mask = np.array([
        (str(row.ticker), pd.Timestamp(row.date)) in keys
        for row in samples.metadata.itertuples(index=False)
    ])
    return SequenceSet(
        X=samples.X[mask],
        y=samples.y[mask],
        regimes=samples.regimes[mask],
        metadata=samples.metadata.loc[mask].reset_index(drop=True),
    )


def common_test_keys(sets: Sequence[SequenceSet]) -> set:
    key_sets = [
        set(zip(item.metadata["ticker"].astype(str), pd.to_datetime(item.metadata["date"])))
        for item in sets
    ]
    keys = set.intersection(*key_sets)
    if not keys:
        raise ValueError("Variants have no common test (ticker, date) samples.")
    return keys


def predict(model, samples: SequenceSet, device: torch.device, risk_aware: bool):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(samples.X, device=device)
        regimes = torch.as_tensor(samples.regimes, device=device)
        output = model(x, regimes)
        if risk_aware:
            returns, position_logits = output
            positions = torch.tanh(position_logits).reshape(-1).cpu().numpy()
        else:
            returns = output[0] if isinstance(output, tuple) else output
            positions = torch.tanh(returns).reshape(-1).cpu().numpy()
    return returns.reshape(-1).cpu().numpy(), positions


def evaluate(model, samples: SequenceSet, config: Dict[str, Any], device: torch.device, risk_aware: bool):
    predictions, positions = predict(model, samples, device, risk_aware)
    actuals = samples.y.reshape(-1)
    cost = float(config.get("experiments", {}).get("cost_per_turnover", 0.001))
    turnover = np.zeros(len(positions), dtype=float)
    previous: Dict[str, float] = {}
    for index, row in enumerate(samples.metadata.itertuples(index=False)):
        ticker = str(row.ticker)
        old_position = previous.get(ticker, 0.0)
        turnover[index] = abs(positions[index] - old_position)
        previous[ticker] = float(positions[index])
    pnl = positions * actuals - cost * turnover
    daily_pnl = pd.DataFrame({"date": samples.metadata["date"], "pnl": pnl}).groupby("date")["pnl"].mean().to_numpy()
    tail_count = max(1, int(np.ceil(0.05 * len(daily_pnl))))
    loss_tail = np.sort(-daily_pnl)[-tail_count:]
    return {
        "directional_accuracy": float(np.mean(np.sign(predictions) == np.sign(actuals)) * 100.0),
        "rmse": float(np.sqrt(mean_squared_error(actuals, predictions))),
        "sharpe": TradingMetrics.sharpe_ratio(daily_pnl),
        "sortino": TradingMetrics.sortino_ratio(daily_pnl),
        "max_drawdown": TradingMetrics.max_drawdown(daily_pnl),
        "cvar_95": float(np.mean(loss_tail)),
    }


def aggregate_seed_results(results: Dict[str, list]) -> Dict[str, Dict[str, Dict[str, float]]]:
    aggregate = {}
    for variant, seed_results in results.items():
        aggregate[variant] = {}
        for metric in seed_results[0]:
            values = np.asarray([result[metric] for result in seed_results], dtype=float)
            aggregate[variant][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
    return aggregate


def build_offline_sets(frame, feature_columns, train_end, validation_end, config, seed):
    scaled = offline_scaled_features(frame, feature_columns, train_end)
    regimes = offline_smoothed_regimes(frame, train_end, config, seed)
    return build_sequences(
        frame, scaled, regimes, feature_columns,
        int(config["data"]["sequence_length"]), train_end, validation_end,
    )


def build_causal_sets(frame, train_end, validation_end, config, seed, refit_days):
    experiment_config = config.get("experiments", {})
    scaled = walk_forward_scaled_features(frame, PRICE_FEATURE_COLUMNS, refit_days)
    regimes = walk_forward_regimes(
        frame,
        config,
        seed,
        refit_days,
        int(experiment_config.get("minimum_hmm_history", 126)),
    )
    return build_sequences(
        frame, scaled, regimes, PRICE_FEATURE_COLUMNS,
        int(config["data"]["sequence_length"]), train_end, validation_end,
    )


def train_legacy_baseline(samples, config, seed, device):
    set_seed(seed)
    model = make_model(samples["train"].X.shape[-1], config)
    trainer = ModelTrainer(model, config.get("training", {}), device)
    trainer.train(
        torch.as_tensor(samples["train"].X),
        torch.as_tensor(samples["train"].y),
        torch.as_tensor(samples["validation"].X),
        torch.as_tensor(samples["validation"].y),
        torch.as_tensor(samples["train"].regimes),
        torch.as_tensor(samples["validation"].regimes),
        batch_size=int(config.get("training", {}).get("batch_size", 32)),
        epochs=int(config.get("training", {}).get("epochs", 100)),
        early_stopping_patience=int(config.get("training", {}).get("early_stopping_patience", 10)),
    )
    return model


def tune_causal(
    frame: pd.DataFrame,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    config: Dict[str, Any],
    seed: int,
    risk_aware: bool,
    device: torch.device,
) -> Tuple[int, Optional[Dict[str, float]], Dict[str, Any]]:
    """Choose refit interval and, for CVaR, l1/l2 solely on validation loss."""
    experiment_config = config.get("experiments", {})
    refit_candidates = experiment_config.get("refit_days_candidates", [20])
    l1_candidates = experiment_config.get("l1_candidates", [0.05]) if risk_aware else [0.0]
    l2_candidates = experiment_config.get("l2_candidates", [0.1]) if risk_aware else [0.0]
    best = None

    for refit_days in refit_candidates:
        datasets = build_causal_sets(frame, train_end, validation_end, config, seed, int(refit_days))
        for l1 in l1_candidates:
            for l2 in l2_candidates:
                set_seed(seed)
                candidate_risk = {"l1": float(l1), "l2": float(l2)} if risk_aware else None
                model = make_model(datasets["train"].X.shape[-1], config, risk_aware)
                train_time_ordered(
                    model, datasets["train"], datasets["validation"], config,
                    risk_config=candidate_risk, device=device,
                )
                score = _validation_objective(
                    model,
                    datasets["validation"],
                    candidate_risk,
                    float(experiment_config.get("cost_per_turnover", 0.001)),
                    config,
                    device,
                )
                candidate = (score, int(refit_days), candidate_risk, datasets)
                if best is None or score < best[0]:
                    best = candidate
    if best is None:
        raise ValueError("No causal validation candidates were configured.")
    return best[1], best[2], best[3]


def run(config: Dict[str, Any], output_path: Optional[Path] = None) -> Dict[str, Any]:
    raw = load_prices(config)
    corrected_frame = prepare_price_features(raw)
    original_frame, original_features = load_original_frame(config, raw)
    train_end, validation_end = calendar_cutoffs(
        corrected_frame,
        float(config["data"]["train_split"]),
        float(config["data"]["val_split"]),
    )
    seed_config = config.get("experiments", {}).get("seeds", [42, 43, 44, 45, 46])
    if len(seed_config) != 5:
        raise ValueError("experiments.seeds must contain exactly five seeds.")
    seeds = [int(seed) for seed in seed_config]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, list] = {
        "original": [],
        "corrected offline HMM": [],
        "causal": [],
        "causal + CVaR": [],
    }

    tuned_n, _, _ = tune_causal(
        corrected_frame, train_end, validation_end, config, seeds[0], False, device
    )
    tuned_cvar_n, tuned_risk, _ = tune_causal(
        corrected_frame, train_end, validation_end, config, seeds[0], True, device
    )

    datasets_by_seed = {}
    all_test_sets = []
    for seed in seeds:
        original_sets = build_offline_sets(
            original_frame, original_features, train_end, validation_end, config, seed
        )
        corrected_sets = build_offline_sets(
            corrected_frame, PRICE_FEATURE_COLUMNS, train_end, validation_end, config, seed
        )
        causal_sets = build_causal_sets(
            corrected_frame, train_end, validation_end, config, seed, tuned_n
        )
        cvar_sets = build_causal_sets(
            corrected_frame, train_end, validation_end, config, seed, tuned_cvar_n
        )
        datasets_by_seed[seed] = {
            "original": original_sets,
            "corrected offline HMM": corrected_sets,
            "causal": causal_sets,
            "causal + CVaR": cvar_sets,
        }
        all_test_sets.extend([
            original_sets["test"], corrected_sets["test"],
            causal_sets["test"], cvar_sets["test"],
        ])

    common_keys = common_test_keys(all_test_sets)
    for datasets in datasets_by_seed.values():
        for sets in datasets.values():
            sets["test"] = restrict_to_keys(sets["test"], common_keys)

    run_specs = [
        ("original", False, None, True),
        ("corrected offline HMM", False, None, False),
        ("causal", False, None, False),
        ("causal + CVaR", True, tuned_risk, False),
    ]
    for variant, risk_aware, risk_config, legacy_trainer in run_specs:
        for seed in seeds:
            datasets = datasets_by_seed[seed][variant]
            if legacy_trainer:
                model = train_legacy_baseline(datasets, config, seed, device)
            else:
                set_seed(seed)
                model = make_model(datasets["train"].X.shape[-1], config, risk_aware)
                model = train_time_ordered(
                    model, datasets["train"], datasets["validation"], config,
                    risk_config=risk_config, device=device,
                )
            results[variant].append(evaluate(model, datasets["test"], config, device, risk_aware))

    aggregate = aggregate_seed_results(results)
    leakage_gap = {
        metric: {
            "offline_minus_causal": aggregate["corrected offline HMM"][metric]["mean"]
            - aggregate["causal"][metric]["mean"]
        }
        for metric in aggregate["corrected offline HMM"]
    }
    report = {
        "test_period": {
            "first_target_date": str(min(key[1] for key in common_keys).date()),
            "last_target_date": str(max(key[1] for key in common_keys).date()),
            "ticker_date_samples": len(common_keys),
        },
        "selected_on_validation": {
            "causal_refit_days": tuned_n,
            "causal_plus_cvar_refit_days": tuned_cvar_n,
            "causal_plus_cvar_l1": tuned_risk["l1"],
            "causal_plus_cvar_l2": tuned_risk["l2"],
        },
        "metrics_mean_std": aggregate,
        "leakage_effect_corrected_offline_minus_causal": leakage_gap,
        "seed_results": results,
    }
    output_path = output_path or Path(
        config.get("experiments", {}).get("report_path", "reports/ablation_results.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = ConfigLoader(args.config).config
    setup_logger(config.get("logging", {}).get("level", "INFO"))
    report = run(config, Path(args.output) if args.output else None)
    print(json.dumps(report["metrics_mean_std"], indent=2))
    print(json.dumps(report["leakage_effect_corrected_offline_minus_causal"], indent=2))


if __name__ == "__main__":
    main()
