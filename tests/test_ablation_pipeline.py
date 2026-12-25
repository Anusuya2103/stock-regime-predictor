import numpy as np
import pandas as pd
import torch

from src.data.processors.technical_indicators import TechnicalIndicators
from src.models.neural.hmm_gated_bilstm import HMMGatedBiLSTM
from src.models.regime.hmm_regime_detector import HMMRegimeDetector
from src.pipeline.ablation_pipeline import (
    PRICE_FEATURE_COLUMNS,
    _prior_positions,
    build_sequences,
    calendar_cutoffs,
    prepare_price_features,
    strategy_returns,
    walk_forward_regimes,
    walk_forward_scaled_features,
)


def test_future_mutation_does_not_change_features_regimes_or_prediction(sample_stock_data, sample_regime_data):
    cutoff_index = 150
    cutoff_date = sample_stock_data.loc[cutoff_index, "date"]
    mutated_prices = sample_stock_data.copy()
    future_mask = mutated_prices["date"] > cutoff_date
    mutated_prices.loc[future_mask, ["open", "high", "low", "close", "volume"]] *= 3.0

    base_features = prepare_price_features(sample_stock_data)
    changed_features = prepare_price_features(mutated_prices)
    base_cutoff = base_features.loc[base_features["date"] == cutoff_date].iloc[0]
    changed_cutoff = changed_features.loc[changed_features["date"] == cutoff_date].iloc[0]
    np.testing.assert_allclose(
        base_cutoff[PRICE_FEATURE_COLUMNS].to_numpy(dtype=float),
        changed_cutoff[PRICE_FEATURE_COLUMNS].to_numpy(dtype=float),
        rtol=0,
        atol=0,
    )
    assert not any("sentiment" in column for column in PRICE_FEATURE_COLUMNS)

    scaler_columns = PRICE_FEATURE_COLUMNS
    base_scaled = walk_forward_scaled_features(base_features, scaler_columns, refit_every=20)
    changed_scaled = walk_forward_scaled_features(changed_features, scaler_columns, refit_every=20)
    base_position = int(base_features.index[base_features["date"] == cutoff_date][0])
    changed_position = int(changed_features.index[changed_features["date"] == cutoff_date][0])
    np.testing.assert_allclose(
        base_scaled[:base_position + 1],
        changed_scaled[:changed_position + 1],
        rtol=0,
        atol=0,
        equal_nan=True,
    )

    detector = HMMRegimeDetector(n_regimes=3, random_state=7)
    detector.fit(sample_regime_data.iloc[:90].copy())
    changed_regimes = sample_regime_data.copy()
    changed_regimes.loc[cutoff_index + 1:, ["volatility", "volume_ratio", "atr", "high_low_ratio"]] *= 4.0
    _, base_filtered = detector.predict_filtered(sample_regime_data)
    _, changed_filtered = detector.predict_filtered(changed_regimes)
    np.testing.assert_allclose(
        base_filtered[:cutoff_index + 1],
        changed_filtered[:cutoff_index + 1],
        rtol=1e-10,
        atol=1e-10,
    )

    hmm_config = {
        "hmm": {
            "n_regimes": 2,
            "n_iter": 10,
            "features": ["volatility", "volume_ratio", "atr", "high_low_ratio"],
        }
    }
    base_walk_forward = walk_forward_regimes(
        base_features, hmm_config, seed=7, refit_every=20, minimum_history=50
    )
    changed_walk_forward = walk_forward_regimes(
        changed_features, hmm_config, seed=7, refit_every=20, minimum_history=50
    )
    np.testing.assert_allclose(
        base_walk_forward[:base_position + 1],
        changed_walk_forward[:changed_position + 1],
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )

    sequence_length = 20
    base_window = torch.tensor(
        base_scaled[base_position - sequence_length + 1:base_position + 1],
        dtype=torch.float32,
    ).unsqueeze(0)
    changed_window = torch.tensor(
        changed_scaled[changed_position - sequence_length + 1:changed_position + 1],
        dtype=torch.float32,
    ).unsqueeze(0)
    base_regime = torch.tensor(base_walk_forward[base_position], dtype=torch.float32).unsqueeze(0)
    changed_regime = torch.tensor(
        changed_walk_forward[changed_position], dtype=torch.float32
    ).unsqueeze(0)
    model = HMMGatedBiLSTM(
        input_dim=len(PRICE_FEATURE_COLUMNS),
        hidden_dim=8,
        num_layers=1,
        num_regimes=2,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        base_prediction = model(base_window, base_regime)
        changed_prediction = model(changed_window, changed_regime)
    torch.testing.assert_close(base_prediction, changed_prediction, rtol=0, atol=0)


def test_turnover_uses_previous_position_for_same_ticker_only():
    positions = torch.tensor([0.4, -0.3, 0.8])
    prior, _ = _prior_positions(positions, ["A", "B", "A"], {})
    torch.testing.assert_close(prior, torch.tensor([0.0, 0.0, 0.4]))

    pnl, turnover = strategy_returns(
        positions,
        torch.tensor([0.01, 0.02, -0.01]),
        prior,
        cost=0.001,
    )
    torch.testing.assert_close(turnover, torch.tensor([0.4, 0.3, 0.4]))
    torch.testing.assert_close(
        pnl,
        positions * torch.tensor([0.01, 0.02, -0.01]) - 0.001 * turnover,
    )


def test_technical_features_are_price_only(sample_stock_data):
    frame = prepare_price_features(sample_stock_data)
    assert set(PRICE_FEATURE_COLUMNS).issubset(frame.columns)
    assert not any("sentiment" in column for column in frame.columns)
    assert frame["ticker"].nunique() == 1
    assert frame["date"].is_monotonic_increasing


def test_sequences_align_regimes_by_ticker_and_feature_date():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    frame = pd.DataFrame([
        {
            "ticker": ticker,
            "date": date,
            "target_date": dates[day_index + 1],
            "next_return": 0.01 * (day_index + 1),
            "feature": float(row_index),
        }
        for day_index, date in enumerate(dates[:-1])
        for ticker, row_index in (("A", day_index * 2), ("B", day_index * 2 + 1))
    ]).reset_index(drop=True)
    regimes = np.column_stack((np.arange(len(frame)), np.arange(len(frame)) + 100.0))
    features = frame[["feature"]].to_numpy()
    train_end, validation_end = calendar_cutoffs(frame, 0.4, 0.2)

    samples = build_sequences(
        frame,
        features,
        regimes,
        ["feature"],
        sequence_length=1,
        train_end=dates[1],
        validation_end=dates[2],
    )

    assert samples["train"].metadata[["ticker", "date"]].values.tolist() == [
        ["A", dates[1]], ["B", dates[1]],
    ]
    np.testing.assert_array_equal(samples["train"].regimes, regimes[[0, 1]])
    assert samples["test"].metadata[["ticker", "date"]].values.tolist() == [
        ["A", dates[3]], ["B", dates[3]], ["A", dates[4]], ["B", dates[4]],
    ]
    assert train_end == dates[1]
    assert validation_end == dates[2]
