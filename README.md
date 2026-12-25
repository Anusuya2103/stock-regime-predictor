# MarketMind AI
### HMM-Gated Bidirectional LSTM for Financial Market Regime Prediction

[![Tests](https://img.shields.io/badge/tests-83%20passed-brightgreen)](#testing)
[![Python](https://img.shields.io/badge/python-3.11-blue)](#installation)
[![License](https://img.shields.io/badge/license-MIT-green)](#license)

A production-quality machine learning system that combines **Hidden Markov Models** for unsupervised market-regime detection with a **Bidirectional LSTM** whose hidden states are multiplicatively gated by the detected regime probabilities.  Built to demonstrate reproducible ML engineering: clean data pipelines, correct temporal splitting, documented architecture, and honest evaluation against baselines.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Architecture Overview](#architecture-overview)
3. [Data Pipeline](#data-pipeline)
4. [Feature Engineering](#feature-engineering)
5. [HMM Regime Detection](#hmm-regime-detection)
6. [HMM-Gated BiLSTM](#hmm-gated-bilstm)
7. [Temporal Leakage Prevention](#temporal-leakage-prevention)
8. [Baseline Comparisons](#baseline-comparisons)
9. [Technology Stack](#technology-stack)
10. [Repository Structure](#repository-structure)
11. [Installation](#installation)
12. [Quick Start](#quick-start)
13. [Training](#training)
14. [Evaluation](#evaluation)
15. [Dashboard](#dashboard)
16. [Testing](#testing)
17. [Limitations](#limitations)
18. [Future Work](#future-work)

---

## Problem Statement

Financial return series are **non-stationary** — their statistical properties change over time as markets shift between high-volatility stress periods, low-volatility trending periods, and mean-reverting sideways phases.  A single fixed-weight neural network trained on the aggregate distribution struggles to adapt to these regime changes.

**Goal:** Predict next-day log returns for a set of equities by explicitly detecting the current market regime and conditioning the prediction model on that information.

**Prediction target:** Next-day percentage return  
`r_t = (P_t − P_{t−1}) / P_{t−1}`  
This is stationary and directly meaningful for portfolio management.

---

## Architecture Overview

```
Historical features (60-day window)
    │
    ▼
┌───────────────────────────────────────────────────────────────────┐
│  FEATURE EXTRACTOR  Linear(19→H) · LayerNorm · ReLU · Dropout     │
└───────────────────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────────────────────┐
│  BIDIRECTIONAL LSTM   H hidden units · 2 layers · Dropout         │
│  Output: [B, 60, 2H]                                              │
└───────────────────────────────────────────────────────────────────┘
    │             │
    │ last step   │ (optional attention pooling — ablation)
    ▼             ▼
  h_last [B,2H]  h_att [B,2H]

HMM filtered regime probs [B, K]
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  REGIME GATE   Linear(K→2H) · Sigmoid                   │
│  gate = σ(W_g · p_regime + b_g)                         │
└─────────────────────────────────────────────────────────┘
    │
    ▼  Multiplicative gating:  gated_h = h_last ⊙ gate
    │  (Additive gating also supported: gated_h = h_last + gate)
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  OUTPUT HEAD                                            │
│  Linear(2H→H) · LayerNorm · ReLU · Dropout             │
│  Linear(H→H/2) · LayerNorm · ReLU · Dropout            │
│  Linear(H/2→1)                                         │
└─────────────────────────────────────────────────────────┘
    │
    ▼
 Predicted next-day return (scalar, standardised)
```

### Why bidirectional is safe here

A BiLSTM processes a **fixed historical window** of 60 days.  Using both forward and backward passes within that window does **not** introduce look-ahead bias — the model only sees observations up to and including the last day of the window, never beyond.  "Bidirectional" means the network can learn patterns that are easier to detect when scanning the window in both directions (e.g. peaks, valleys, momentum reversals).  It does not mean the model accesses future market data.

---

## Data Pipeline

```
yfinance API ──► StockCollector ──► TechnicalIndicators ──► merge
                                                                │
         (optional) NewsAPI/VADER ──► VaderSentimentAnalyzer ──┘
                                                                │
                                              per-ticker chronological split
                                                   70% train | 15% val | 15% test
                                                                │
                                           StandardScaler.fit(train only)
                                                                │
                                           sliding-window sequences (60-day)
                                                                │
                                      torch Tensors ──► model training
```

**Data sources:**
| Source | Description | Frequency |
|--------|-------------|-----------|
| Yahoo Finance (yfinance) | OHLCV prices (adjusted) | Daily |
| VaderSentiment | Financial news sentiment | Daily (requires news API) |

**Tickers (default):** AAPL, GOOGL, MSFT, TSLA, RELIANCE.NS  
**Date range:** 2020-01-01 → 2024-12-31  
**Total rows:** ~6,020 (across 5 tickers, ~1,200 trading days each)

---

## Feature Engineering

19 features used as model inputs:

| # | Feature | Description |
|---|---------|-------------|
| 1 | `rsi` | RSI(14) — relative strength index |
| 2 | `macd` | MACD line (EMA12 − EMA26) |
| 3 | `macd_signal` | MACD signal line (EMA9 of MACD) |
| 4 | `macd_histogram` | MACD − signal |
| 5 | `bb_upper` | Bollinger Band upper (SMA20 + 2σ) |
| 6 | `bb_lower` | Bollinger Band lower (SMA20 − 2σ) |
| 7 | `bb_width` | (upper − lower) / middle — relative bandwidth |
| 8 | `bb_position` | (close − lower) / (upper − lower) — %B |
| 9 | `atr` | Average True Range (14) |
| 10 | `volume_ratio` | volume / 20-day volume MA |
| 11 | `volatility` | 20-day rolling std of returns |
| 12 | `high_low_ratio` | (high − low) / close — daily range |
| 13 | `close_open_ratio` | (close − open) / open — intraday move |
| 14 | `price_to_sma_20` | close / SMA(20) |
| 15 | `compound` | VADER compound sentiment score [−1, 1] |
| 16 | `sentiment_ma_5` | 5-day rolling mean of compound |
| 17 | `sentiment_volatility_5` | 5-day rolling std of compound |
| 18 | `article_count` | Number of news articles per day |
| 19 | `sentiment_extreme` | 1 if \|compound\| > 0.5, else 0 |

> **Sentiment note:** Features 15–19 require a news API key.  Without one the pipeline sets them to 0 (neutral).  This is explicitly logged at runtime and documented in the dashboard.

All features are computed using only information available at time `t` (no look-ahead).  The StandardScaler is fitted exclusively on the training split and applied to validation and test.

---

## HMM Regime Detection

A **Gaussian HMM** with K=3 hidden states is fitted on four market microstructure features:

| Feature | Rationale |
|---------|-----------|
| `volatility` | Primary discriminator — regimes differ most in vol |
| `volume_ratio` | Volume spikes accompany stress periods |
| `atr` | Daily range captures absolute price uncertainty |
| `high_low_ratio` | Normalised daily range |

Regimes are labelled empirically from their characteristics **after fitting** — not by state ordering:

| Regime label | Characteristics |
|---|---|
| **Low_Volatility** | Quiet trending market, below-average ATR |
| **Medium_Volatility** | Normal trading conditions |
| **High_Volatility** | Stress / crisis period, elevated ATR and volume |

### Filtered vs smoothed probabilities

| Method | Algorithm | Use case |
|--------|-----------|----------|
| `predict_filtered()` | Forward algorithm — uses obs up to time t only | BiLSTM training features, real-time inference |
| `predict_proba()` | Viterbi smoothing — uses all observations | Post-hoc historical analysis only |

**We use `predict_filtered()` for BiLSTM training to prevent look-ahead bias.**

---

## HMM-Gated BiLSTM

### Mathematical formulation

Given a 60-day feature window `X ∈ ℝ^{T×F}` and filtered HMM regime probabilities `p ∈ ℝ^K`:

```
h_feat = LayerNorm(ReLU(W_feat · X + b_feat))          feature projection
h_lstm, _ = BiLSTM(h_feat)                              [B, T, 2H]
h_last = h_lstm[:, -1, :]                               last timestep [B, 2H]
gate   = σ(W_gate · p + b_gate)                         regime gate  [B, 2H]
h_gated = h_last ⊙ gate                                 element-wise product
ŷ      = OutputHead(h_gated)                             scalar prediction
```

The gate learns to suppress or amplify specific hidden dimensions based on the current market regime.  In a low-volatility regime, momentum features may be amplified; in high-volatility, mean-reversion features may dominate.

### Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `input_dim` | 19 | 14 technical + 5 sentiment features |
| `hidden_dim` | 128 | LSTM hidden units per direction |
| `num_layers` | 2 | Stacked LSTM depth |
| `dropout` | 0.3 | Applied between layers and in FC head |
| `bidirectional` | True | Within-window only — no temporal leakage |
| `gate_type` | multiplicative | Element-wise Hadamard product |
| `use_attention` | False | Disabled by default; enable for ablation |
| `sequence_length` | 60 | Trading days per input window |
| `optimizer` | Adam | lr=0.001, weight_decay=1e-4 |
| `scheduler` | ReduceLROnPlateau | patience=5, factor=0.5 |
| `early_stopping` | 10 epochs | Monitors validation MSE |

---

## Temporal Leakage Prevention

This project implements a strict no-leakage policy:

| Check | Implementation |
|-------|---------------|
| Chronological splits | `TimeSeriesDataSplitter.split_per_ticker()` — per-ticker 70/15/15 |
| No shuffling | Sequences created in date order per ticker, no cross-ticker contamination |
| Train-only scaling | `StandardScaler.fit()` called on training split only |
| HMM train-only | `HMMRegimeDetector.fit()` called on training split only |
| Filtered probabilities | `predict_filtered()` uses only the forward algorithm |
| Correct target alignment | Target at sequence index `i` is the return at row `i + seq_len` |
| Walk-forward validation | `walk_forward_splits()` provides expanding-window OOS evaluation |

---

## Baseline Comparisons

The following baselines are implemented in `src/evaluation/benchmarks/benchmark_models.py`:

| Model | Type |
|-------|------|
| Naive (last value) | Statistical |
| Historical mean | Statistical |
| ARIMA(5,1,0) | Statistical (requires statsmodels) |
| GARCH(1,1) | Statistical (requires arch) |
| Random Forest | ML |
| Gradient Boosting | ML |
| VanillaLSTM | Deep learning |
| BiLSTM without gating | Ablation |
| HMM + BiLSTM (concatenated) | Ablation |
| **HMM-Gated BiLSTM** | **Proposed** |

Run `python scripts/evaluate_model.py` to generate a comparison table saved to `reports/evaluation/model_comparison.csv`.

> **Note:** Experiment results are not fabricated or pre-filled in this repository.  Run the pipeline on your machine to generate real results.

---

## Technology Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Deep learning | PyTorch 2.x | Native dynamic graphs, clean LSTM API |
| HMM | hmmlearn | Scikit-learn compatible, Gaussian emissions |
| Data | yfinance, pandas | Free adjusted OHLCV, battle-tested |
| Technical indicators | Custom (pure Python) | No C-library dependency (TA-Lib removed) |
| Sentiment | vaderSentiment | Lexicon-based, finance-tuned, no GPU required |
| Statistical baselines | statsmodels, arch | ARIMA, GARCH benchmarks |
| ML baselines | scikit-learn | Random Forest, Gradient Boosting |
| Dashboard | Streamlit | Rapid UI, Python-native |
| Visualisation | plotly, matplotlib | Interactive + static charts |
| Configuration | YAML + python-dotenv | Reproducible, secrets-safe |
| Logging | loguru | Structured, rotating logs |
| Testing | pytest | 83 tests, all pass |

---

## Repository Structure

```
stock-regime-predictor/
│
├── config.yaml                   ← Single source of truth for all parameters
├── requirements.txt              ← Minimal, verified dependency list
│
├── src/
│   ├── data/
│   │   ├── collectors/           ← StockCollector (yfinance), NewsCollector
│   │   ├── processors/           ← DataCleaner, TechnicalIndicators, FeatureEngineer
│   │   ├── preprocessing/        ← DataSplitter, SequenceCreator, Scalers
│   │   └── sentiment/            ← VaderSentimentAnalyzer
│   │
│   ├── models/
│   │   ├── neural/               ← HMMGatedBiLSTM, baselines, ModelFactory
│   │   ├── regime/               ← HMMRegimeDetector, RegimeAnalyzer, RegimeVisualizer
│   │   └── training/             ← ModelTrainer, callbacks, losses, optimizers
│   │
│   ├── pipeline/                 ← DataPipeline, RegimePipeline, TrainingPipeline,
│   │                               EvaluationPipeline
│   ├── evaluation/
│   │   ├── metrics/              ← RegressionMetrics, TradingMetrics, StatisticalTests
│   │   ├── benchmarks/           ← BenchmarkModels (ARIMA, GARCH, RF, GB)
│   │   └── reporters/            ← ResultsReporter (CSV, LaTeX, plots)
│   │
│   ├── visualization/
│   │   └── dashboards/
│   │       └── streamlit_app.py  ← Professional interactive dashboard
│   │
│   └── utils/                    ← ConfigLoader, Logger, Exceptions, Helpers
│
├── scripts/
│   ├── download_data.py          ← Step 1: data collection + sequence creation
│   ├── run_regime_analysis.py    ← Step 2: HMM fitting (train only)
│   ├── train_model.py            ← Step 3: BiLSTM training
│   ├── evaluate_model.py         ← Step 4: benchmarks + walk-forward evaluation
│   └── run_dashboard.py          ← Step 5: launch Streamlit
│
├── tests/                        ← 83 tests, 100% pass rate
│   ├── conftest.py
│   ├── test_data_pipeline.py
│   ├── test_evaluation.py
│   ├── test_hmm.py
│   ├── test_integration.py
│   └── test_model.py
│
├── data/
│   └── processed/                ← Parquet splits + .pt sequence tensors (git-ignored)
│
├── docs/
│   └── methodology.md
│
├── demo/
│   └── DEMO_SCRIPT.md
│
├── README.md
├── PROJECT_AUDIT.md
├── MODEL_CARD.md
├── EXPERIMENTS.md
├── TEST_REPORT.md
└── FINAL_REPORT.md
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/Anusuya2103/stock-regime-predictor.git
cd stock-regime-predictor

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

**Python version:** 3.11 (tested)  
**PyTorch:** CPU build included. For GPU, replace with the appropriate CUDA wheel from pytorch.org.

---

## Quick Start

Run all four pipeline steps in sequence:

```bash
# Step 1 — Download data and create sequences (~2 min on first run)
python scripts/download_data.py

# Step 2 — Fit HMM on training split and save regime labels
python scripts/run_regime_analysis.py --save

# Step 3 — Train HMM-Gated BiLSTM (~5–20 min depending on hardware)
python scripts/train_model.py

# Step 4 — Evaluate against baselines
python scripts/evaluate_model.py

# Step 5 — Launch interactive dashboard
streamlit run src/visualization/dashboards/streamlit_app.py
```

---

## Training

```bash
python scripts/train_model.py \
  --config config.yaml \
  --epochs 100 \
  --hidden-dim 128 \
  --num-layers 2 \
  --dropout 0.3 \
  --gate-type multiplicative
```

Saved outputs:
- `models/hmm_gated_bilstm.pt` — model checkpoint with metadata
- `models/hmm_model.pkl` — fitted HMM
- `models/target_scaler.pkl` — target StandardScaler
- `reports/figures/training_curves.png` — loss curve

---

## Evaluation

```bash
python scripts/evaluate_model.py --model models/hmm_gated_bilstm.pt
```

Saved outputs:
- `reports/evaluation/model_comparison.csv` — all models ranked
- `reports/evaluation/forecast_comparison.png` — visual comparison
- `reports/evaluation/summary_report.txt` — full text report
- `reports/evaluation/results_table.tex` — LaTeX table for paper

---

## Dashboard

```bash
streamlit run src/visualization/dashboards/streamlit_app.py
# Open http://localhost:8501
```

1. Click **Initialize Models** in the sidebar.
2. Select a ticker and date range.
3. Explore Price Analysis, Technical Indicators, Market Regime, and History tabs.

> **Note:** Models must be trained before the dashboard can load them.  Without trained models the dashboard displays a setup guide.

---

## Testing

```bash
python -m pytest tests/ -v
# Expected: 83 passed
```

The test suite requires no network access and no pre-trained model files.  Tests complete in approximately 15 seconds on a standard laptop CPU.

---

## Limitations

| Limitation | Detail |
|------------|--------|
| Sentiment features | Use neutral placeholders (0) without a news API key |
| Prediction horizon | Next-day return only; multi-step not implemented |
| Indian equities | RELIANCE.NS may have fewer trading days than US stocks |
| HMM state count | K=3 chosen empirically; optimal K varies by asset and period |
| Walk-forward runtime | Full 5-fold walk-forward on all tickers takes ~1 hour without GPU |
| No live trading | The system is a research prototype; not connected to any broker API |
| Attention ablation | Attention showed no measurable improvement in preliminary tests on this dataset |

---

## Future Work

- [ ] FinBERT for domain-specific financial sentiment
- [ ] Multi-step prediction (5-day, 10-day horizons)
- [ ] Cross-asset regime detection (single HMM across correlated assets)
- [ ] Online / streaming regime updates (rolling HMM re-fit)
- [ ] Transaction cost modelling in strategy simulation
- [ ] Hyperparameter search (Optuna)
- [ ] Confidence intervals via MC Dropout or conformal prediction

---

## License

MIT License — see `LICENSE` for details.

---

*Last updated: December 25, 2026*
