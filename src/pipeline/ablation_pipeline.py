"""Leakage-controlled data and training utilities for ablation experiments.

The legacy pipeline remains the reference baseline. New variants use price and
technical data only; the repository's mock daily news is intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data.processors.technical_indicators import TechnicalIndicators
from src.models.neural.hmm_gated_bilstm import HMMGatedBiLSTM
from src.models.regime.hmm_regime_detector import HMMRegimeDetector


PRICE_FEATURE_COLUMNS = [
    "rsi", "macd", "macd_signal", "macd_histogram", "bb_upper", "bb_lower",
    "bb_width", "bb_position", "atr", "volume_ratio", "volatility",
    "high_low_ratio", "close_open_ratio", "price_to_sma_20",
]


@dataclass
class SequenceSet:
    """Sequences and their date/ticker keys, kept in chronological order."""

    X: np.ndarray
    y: np.ndarray
    regimes: np.ndarray
    metadata: pd.DataFrame


def prepare_price_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create causal price features and next-row return targets, without news."""
    required = {"date", "ticker", "open", "high", "low", "close", "volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw price data is missing columns: {sorted(missing)}")

    parts = []
    for _, ticker_data in raw.groupby("ticker", sort=False):
        ticker_data = ticker_data.sort_values("date").copy()
        ticker_data["date"] = pd.to_datetime(ticker_data["date"])
        ticker_data = ticker_data.ffill()
        featured = TechnicalIndicators.add_all_indicators(ticker_data)
        featured["next_return"] = featured["return"].shift(-1)
        featured["target_date"] = featured["date"].shift(-1)
        parts.append(featured)

    result = pd.concat(parts, ignore_index=True)
    result = result.dropna(subset=PRICE_FEATURE_COLUMNS + ["next_return", "target_date"])
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


def calendar_cutoffs(
    frame: pd.DataFrame,
    train_ratio: float,
    validation_ratio: float,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Return shared date cutoffs based on unique calendar dates."""
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]).drop_duplicates().sort_values())
    if len(dates) < 3:
        raise ValueError("At least three unique dates are needed for chronological splits.")
    train_end_idx = min(max(int(len(dates) * train_ratio), 1), len(dates) - 2)
    validation_end_idx = min(
        max(train_end_idx + int(len(dates) * validation_ratio), train_end_idx + 1),
        len(dates) - 1,
    )
    return dates[train_end_idx - 1], dates[validation_end_idx - 1]


def _ticker_lengths(frame: pd.DataFrame) -> List[int]:
    return [int(size) for size in frame.groupby("ticker", sort=False).size().tolist()]


def _detector_from_config(config: Dict[str, Any], seed: int) -> HMMRegimeDetector:
    hmm_config = config.get("hmm", {})
    return HMMRegimeDetector(
        n_regimes=int(hmm_config.get("n_regimes", 3)),
        covariance_type=hmm_config.get("covariance_type", "full"),
        n_iter=int(hmm_config.get("n_iter", 100)),
        random_state=seed,
        features=hmm_config.get("features", ["volatility", "volume_ratio", "atr", "high_low_ratio"]),
    )


def _state_order_by_volatility(detector: HMMRegimeDetector) -> np.ndarray:
    """Map HMM states to stable low-to-high volatility column order."""
    feature_index = detector.features.index("volatility") if "volatility" in detector.features else 0
    means_scaled = detector.model.means_[:, feature_index]
    means_raw = means_scaled * detector.scaler.scale_[feature_index] + detector.scaler.mean_[feature_index]
    return np.argsort(means_raw, kind="stable")


def _usable_regime_frame(frame: pd.DataFrame, end_date: pd.Timestamp) -> pd.DataFrame:
    return frame.loc[frame["date"] <= end_date].sort_values(["ticker", "date"]).reset_index(drop=True)


def offline_smoothed_regimes(
    frame: pd.DataFrame,
    train_end: pd.Timestamp,
    config: Dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Fit HMM on training rows and return per-ticker smoothed probabilities."""
    training = _usable_regime_frame(frame, train_end)
    detector = _detector_from_config(config, seed)
    detector.fit(training, lengths=_ticker_lengths(training))
    order = _state_order_by_volatility(detector)

    probabilities = np.full((len(frame), detector.n_regimes), np.nan, dtype=float)
    for ticker, group in frame.groupby("ticker", sort=False):
        positions = group.index.to_numpy()
        probabilities[positions] = detector.predict_proba(group)[:, order]
    return probabilities


def walk_forward_regimes(
    frame: pd.DataFrame,
    config: Dict[str, Any],
    seed: int,
    refit_every: int,
    minimum_history: int,
) -> np.ndarray:
    """Expanding-window HMM fit and forward filtering, with stable state order."""
    if refit_every < 1:
        raise ValueError("refit_every must be at least one date.")

    frame = frame.reset_index(drop=True)
    probabilities = np.full(
        (len(frame), int(config.get("hmm", {}).get("n_regimes", 3))), np.nan, dtype=float
    )
    unique_dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]).drop_duplicates().sort_values())
    previous_state: Dict[str, np.ndarray] = {}
    detector = None
    state_order = None
    last_refit_index = -refit_every

    for date_index, date in enumerate(unique_dates):
        date_rows = frame.loc[frame["date"] == date]
        if date_index - last_refit_index >= refit_every:
            past = frame.loc[frame["date"] < date].sort_values(["ticker", "date"]).reset_index(drop=True)
            if len(past) >= minimum_history:
                detector = _detector_from_config(config, seed)
                detector.fit(past, lengths=_ticker_lengths(past))
                state_order = _state_order_by_volatility(detector)
                last_refit_index = date_index

        if detector is None or state_order is None:
            continue

        for row_index, row in date_rows.iterrows():
            ticker = str(row["ticker"])
            initial = previous_state.get(ticker)
            if initial is not None:
                initial_raw = np.empty_like(initial)
                initial_raw[state_order] = initial
            else:
                initial_raw = None
            _, filtered = detector.predict_filtered(
                row.to_frame().T,
                initial_probabilities=initial_raw,
            )
            current = filtered[0, state_order]
            probabilities[row_index] = current
            previous_state[ticker] = current

    return probabilities


def offline_scaled_features(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    train_end: pd.Timestamp,
) -> np.ndarray:
    """Fit one scaler on training rows only and transform all rows."""
    training_mask = frame["date"] <= train_end
    scaler = StandardScaler().fit(frame.loc[training_mask, feature_columns].to_numpy(dtype=float))
    return scaler.transform(frame[list(feature_columns)].to_numpy(dtype=float))


def walk_forward_scaled_features(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    refit_every: int,
) -> np.ndarray:
    """Scale each date using a scaler fit strictly on earlier dates."""
    if refit_every < 1:
        raise ValueError("refit_every must be at least one date.")
    frame = frame.reset_index(drop=True)
    values = frame[list(feature_columns)].to_numpy(dtype=float)
    scaled = np.full_like(values, np.nan, dtype=float)
    unique_dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]).drop_duplicates().sort_values())
    scaler = None

    for date_index, date in enumerate(unique_dates):
        if date_index % refit_every == 0:
            past_mask = frame["date"] < date
            if past_mask.any():
                scaler = StandardScaler().fit(values[past_mask.to_numpy()])
        rows = np.flatnonzero(frame["date"].to_numpy() == date.to_datetime64())
        if scaler is not None:
            scaled[rows] = scaler.transform(values[rows])
    return scaled


def build_sequences(
    frame: pd.DataFrame,
    scaled_features: np.ndarray,
    regimes: np.ndarray,
    feature_columns: Sequence[str],
    sequence_length: int,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> Dict[str, SequenceSet]:
    """Build next-return samples keyed by ticker and feature/target dates."""
    frame = frame.reset_index(drop=True)
    samples: Dict[str, List[Tuple[np.ndarray, float, np.ndarray, Dict[str, Any]]]] = {
        "train": [], "validation": [], "test": []
    }

    for ticker, group in frame.groupby("ticker", sort=False):
        positions = group.index.to_numpy()
        for local_index in range(sequence_length - 1, len(positions) - 1):
            row_index = positions[local_index]
            row = frame.iloc[row_index]
            target_date = pd.Timestamp(row["target_date"])
            if target_date <= train_end:
                split = "train"
            elif target_date <= validation_end:
                split = "validation"
            else:
                split = "test"

            window_positions = positions[local_index - sequence_length + 1:local_index + 1]
            window = scaled_features[window_positions]
            regime = regimes[row_index]
            if not np.isfinite(window).all() or not np.isfinite(regime).all():
                continue
            metadata = {
                "ticker": str(ticker),
                "date": target_date,
                "feature_date": pd.Timestamp(row["date"]),
            }
            samples[split].append((window, float(row["next_return"]), regime, metadata))

    result = {}
    for split, rows in samples.items():
        rows.sort(key=lambda item: (item[3]["date"], item[3]["ticker"]))
        if not rows:
            raise ValueError(f"No {split} sequences; check cutoffs and warm-up lengths.")
        result[split] = SequenceSet(
            X=np.asarray([item[0] for item in rows], dtype=np.float32),
            y=np.asarray([item[1] for item in rows], dtype=np.float32).reshape(-1, 1),
            regimes=np.asarray([item[2] for item in rows], dtype=np.float32),
            metadata=pd.DataFrame([item[3] for item in rows]),
        )
    return result


class RiskAwareHMMGatedBiLSTM(HMMGatedBiLSTM):
    """Shared HMM-gated representation with separate return and position heads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        import copy
        self.position_head = copy.deepcopy(self.output_head)

    def forward(
        self,
        x: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        hidden = self.feature_extractor(x)
        lstm_out, _ = self.lstm(hidden)
        last = lstm_out[:, -1, :]
        if regime_probs is None:
            gate = torch.ones(batch_size, self.lstm_out_dim, device=x.device)
        else:
            gate = self.regime_gate(regime_probs)
        combined = last * gate if self.gate_type == "multiplicative" else last + gate
        if self.use_attention:
            projected = torch.tanh(self.attention_proj(lstm_out))
            weights = torch.softmax(self.attention_score(projected), dim=1)
            combined = combined + (lstm_out * weights).sum(dim=1)
        return self.output_head(combined), self.position_head(combined)


def strategy_returns(
    positions: torch.Tensor,
    next_returns: torch.Tensor,
    previous_positions: torch.Tensor,
    cost: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample strategy pnl and absolute turnover."""
    positions = positions.reshape(-1)
    previous_positions = previous_positions.reshape(-1)
    next_returns = next_returns.reshape(-1)
    turnover = torch.abs(positions - previous_positions)
    return positions * next_returns - cost * turnover, turnover


def tail_risk_loss(
    return_predictions: torch.Tensor,
    position_logits: torch.Tensor,
    targets: torch.Tensor,
    previous_positions: torch.Tensor,
    cost: float,
    l1: float,
    l2: float,
    confidence: float = 0.95,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """MSE return loss plus mean strategy-return and empirical CVaR penalties."""
    positions = torch.tanh(position_logits)
    pnl, turnover = strategy_returns(positions, targets, previous_positions, cost)
    losses = -pnl.reshape(-1)
    tail_count = max(1, int(np.ceil((1.0 - confidence) * len(losses))))
    cvar = torch.topk(losses, tail_count, largest=True).values.mean()
    mse = torch.mean((return_predictions - targets) ** 2)
    objective = mse + l1 * (-pnl.mean()) + l2 * cvar
    return objective, {
        "mse": mse,
        "mean_strategy_return": pnl.mean(),
        "cvar": cvar,
        "turnover": turnover.mean(),
    }


def _prior_positions(
    positions: torch.Tensor,
    tickers: Sequence[str],
    previous_by_ticker: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    previous = []
    current_by_ticker = dict(previous_by_ticker)
    for index, ticker in enumerate(tickers):
        prior = current_by_ticker.get(ticker)
        previous.append(torch.zeros_like(positions[index]) if prior is None else prior)
        current_by_ticker[ticker] = positions[index]
    return torch.stack(previous), current_by_ticker


def train_time_ordered(
    model: nn.Module,
    training: SequenceSet,
    validation: SequenceSet,
    config: Dict[str, Any],
    risk_config: Optional[Dict[str, float]] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Train sequential mini-batches; turnover carries independently per ticker."""
    training_config = config.get("training", {})
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config.get("learning_rate", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    batch_size = int(training_config.get("batch_size", 32))
    epochs = int(training_config.get("epochs", 100))
    patience = int(training_config.get("early_stopping_patience", 10))
    cost = float(config.get("experiments", {}).get("cost_per_turnover", 0.001))
    best_state = None
    best_validation = float("inf")
    stale_epochs = 0

    train_x = torch.as_tensor(training.X, device=device)
    train_y = torch.as_tensor(training.y, device=device)
    train_regime = torch.as_tensor(training.regimes, device=device)

    for _ in range(epochs):
        model.train()
        previous_by_ticker: Dict[str, torch.Tensor] = {}
        for start in range(0, len(training.X), batch_size):
            end = min(start + batch_size, len(training.X))
            batch_x = train_x[start:end]
            batch_y = train_y[start:end]
            batch_regime = train_regime[start:end]
            tickers = training.metadata.iloc[start:end]["ticker"].astype(str).tolist()
            optimizer.zero_grad()

            output = model(batch_x, batch_regime)
            if risk_config is None:
                predictions = output[0] if isinstance(output, tuple) else output
                loss = torch.mean((predictions - batch_y) ** 2)
                positions = None
            else:
                predictions, position_logits = output
                positions = torch.tanh(position_logits).reshape(-1)
                prior, current_by_ticker = _prior_positions(
                    positions, tickers, previous_by_ticker
                )
                loss, _ = tail_risk_loss(
                    predictions,
                    position_logits,
                    batch_y,
                    prior.reshape(-1, 1),
                    cost,
                    float(risk_config["l1"]),
                    float(risk_config["l2"]),
                    float(config.get("experiments", {}).get("cvar_confidence", 0.95)),
                )
            loss.backward()
            clip = float(training_config.get("gradient_clip", 0.0))
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if risk_config is not None:
                previous_by_ticker = {
                    ticker: value.detach() for ticker, value in current_by_ticker.items()
                }

        validation_loss = _validation_objective(
            model, validation, risk_config, cost, config, device
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _validation_objective(
    model: nn.Module,
    validation: SequenceSet,
    risk_config: Optional[Dict[str, float]],
    cost: float,
    config: Dict[str, Any],
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(validation.X, device=device)
        y = torch.as_tensor(validation.y, device=device)
        regimes = torch.as_tensor(validation.regimes, device=device)
        output = model(x, regimes)
        if risk_config is None:
            prediction = output[0] if isinstance(output, tuple) else output
            return float(torch.mean((prediction - y) ** 2).item())

        prediction, position_logits = output
        positions = torch.tanh(position_logits).reshape(-1)
        prior, _ = _prior_positions(
            positions,
            validation.metadata["ticker"].astype(str).tolist(),
            {},
        )
        objective, _ = tail_risk_loss(
            prediction,
            position_logits,
            y,
            prior.reshape(-1, 1),
            cost,
            float(risk_config["l1"]),
            float(risk_config["l2"]),
            float(config.get("experiments", {}).get("cvar_confidence", 0.95)),
        )
        return float(objective.item())
