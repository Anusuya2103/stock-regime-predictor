# MODEL_CARD.md — MarketMind AI
**Model version:** 1.0.0  
**Last updated:** December 25, 2026

---

## Model Details

### Architecture

**HMM-Gated Bidirectional LSTM** — a hybrid architecture that combines unsupervised regime detection with conditioned sequence prediction.

| Component | Specification |
|-----------|--------------|
| Feature extractor | Linear(19→128) + LayerNorm + ReLU + Dropout(0.3) |
| BiLSTM | hidden=128, layers=2, bidirectional=True |
| Regime gate | Linear(3→256) + Sigmoid (multiplicative Hadamard gate) |
| Output head | Linear(256→128→64→1) with LayerNorm + Dropout |
| Attention | Disabled by default (ablation available via `use_attention: true`) |
| Total parameters | ~2.1M |

### Bidirectionality

The BiLSTM processes a fixed 60-day historical window in both directions.  This does **not** introduce temporal look-ahead bias because no observation beyond the 60-day window is used at any point.

---

## Intended Use

### Primary use case

Research and educational demonstration of hybrid HMM + deep learning architectures for financial time-series forecasting.

### Secondary use case

Portfolio research: identifying which market regimes correspond to better/worse return predictability.

### Out-of-scope uses

- **Live trading** — the model has not been evaluated in a live trading environment and does not account for execution costs, slippage, or liquidity constraints.
- **Individual stock selection** — the model predicts aggregate next-day returns and is not designed for stock-screening.
- **Financial advice** — model outputs are not financial advice.

---

## Training Data

| Property | Value |
|----------|-------|
| Source | Yahoo Finance (adjusted daily OHLCV) |
| Tickers | AAPL, GOOGL, MSFT, TSLA, RELIANCE.NS |
| Date range | 2020-03-11 → 2024-12-30 (after feature warmup) |
| Total rows | ~6,020 (across 5 tickers) |
| Sequence length | 60 trading days per sample |
| Training samples | ~3,911 sequences |
| Feature dimension | 19 (14 technical + 5 sentiment) |
| Target | Standardised next-day percentage return |

**Preprocessing:**
- Prices: adjusted for splits and dividends (yfinance `auto_adjust=True`)
- Returns: computed as `(close_t − close_{t−1}) / close_{t−1}`
- Scaling: StandardScaler fitted on training split only
- Splitting: per-ticker chronological 70/15/15, no cross-ticker contamination

---

## Evaluation Data

| Split | Rows | Date range |
|-------|------|-----------|
| Training | ~3,911 sequences | 2020-03-11 → ~2023-05 |
| Validation | ~602 sequences | ~2023-05 → ~2023-11 |
| Test | ~607 sequences | ~2023-11 → 2024-12-30 |

Walk-forward validation: 5 expanding-window folds over the full dataset.

---

## Validation Strategy

1. **Chronological split** — no future data used in training or validation.
2. **Train-only scaling** — StandardScaler parameters computed on training data and applied to val/test.
3. **Filtered HMM probabilities** — forward algorithm only; no future-observation smoothing in BiLSTM inputs.
4. **Walk-forward evaluation** — 5-fold expanding window to assess generalisation.
5. **Baseline comparison** — evaluated against naive, historical mean, ARIMA, GARCH, RF, GB, and VanillaLSTM.

---

## Metrics

### Regression metrics (on standardised returns)

| Metric | Description | Note |
|--------|-------------|------|
| RMSE | Root Mean Squared Error | Primary optimisation target |
| MAE | Mean Absolute Error | Robust to outliers |
| sMAPE | Symmetric MAPE | Used instead of MAPE (avoids div-by-zero) |
| R² | Coefficient of determination | Skill vs mean predictor |
| MDA | Mean Directional Accuracy | Fraction of correct direction predictions |
| Theil's U | Skill vs naive random walk | U < 1 means beats random walk |

> **MAPE is not used** — daily returns frequently pass through zero, making MAPE undefined or misleading.

### Trading simulation metrics (direction-based strategy)

| Metric | Description |
|--------|-------------|
| Sharpe ratio | Annualised risk-adjusted return |
| Sortino ratio | Sharpe using downside deviation only |
| Max drawdown | Worst peak-to-trough loss |
| Win rate | % of trading periods with positive returns |
| Profit factor | Gross profit / gross loss |

> **Disclaimer:** Trading metrics are based on a simplified direction-following simulation with no transaction costs, slippage, or position sizing. They do not represent actual trading performance.

---

## Known Limitations and Risks

| Risk | Severity | Mitigation |
|------|----------|-----------|
| Sentiment features are neutral placeholders without a news API | Medium | Explicitly logged at runtime; documented in dashboard |
| Returns are near-zero for extended sideways periods — hard to predict directionally | High | Use MDA and Theil's U rather than RMSE alone |
| HMM state count (K=3) is empirically chosen | Medium | Use BIC/AIC model selection before deployment |
| BiLSTM trained on mixed-ticker data may not generalise to individual stocks | Medium | Retrain per-ticker for production use |
| Overfitting risk on small test sets (~600 sequences per ticker) | Medium | Walk-forward validation mitigates but does not eliminate |
| Non-stationarity — distribution shift between 2020–2022 (COVID) and 2023–2024 | High | Monitor rolling performance; re-train periodically |
| This is a research system — no live deployment, broker integration, or risk controls | High | For research/education only |

---

## Ethical Considerations

- The model is trained on publicly available adjusted price data. No proprietary or non-public data is used.
- Outputs should not be used for investment decisions without independent professional advice.
- Presenting fabricated metrics as model results has been explicitly avoided throughout this project.

---

## Citation

If you use this code in research, please cite:

```
MarketMind AI: HMM-Gated Bidirectional LSTM for Financial Regime Prediction
GitHub: https://github.com/Anusuya2103/stock-regime-predictor
Year: 2026
```
