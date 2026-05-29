# MarketMind AI - Intelligent Market Forecasting

A hybrid deep learning model combining Hidden Markov Models (HMM) for regime detection with Gated BiLSTM for financial time series prediction.

## Project Overview

This project implements a novel HMM-Gated BiLSTM architecture that:
1. Uses HMM to detect market regimes (bull, bear, sideways)
2. Applies regime-specific gating to BiLSTM layers
3. Incorporates sentiment analysis from financial news
4. Provides comprehensive evaluation and visualization

## Architecture

```
Input Features → HMM Regime Detection → Gated BiLSTM → Attention → Output
     ↑                                              ↓
     └────────────── Regime Embedding ←─────────────┘
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Project Structure

```
hmm-gated-bilstm-finance/
├── data/              # Data storage and processing
├── notebooks/         # Jupyter notebooks for exploration
├── src/               # Source code
│   ├── data/          # Data engineering
│   ├── models/        # ML models
│   ├── evaluation/    # Model evaluation
│   ├── visualization/ # Visualization and dashboards
│   ├── utils/         # Utility functions
│   └── pipeline/      # Pipeline orchestration
├── tests/             # Unit and integration tests
├── scripts/           # Utility scripts
├── configs/           # Configuration files
├── models/            # Saved models
├── reports/           # Generated reports
└── docs/              # Documentation
```

## Usage

### Data Collection
```bash
python scripts/download_data.py --tickers AAPL,MSFT,GOOGL
```

### Training
```bash
python scripts/train_model.py --config configs/training_config.yaml
```

### Evaluation
```bash
python scripts/evaluate_model.py --model models/hmm_gated_bilstm.pt
```

### Running Dashboard
```bash
streamlit run src/visualization/dashboards/streamlit_app.py
```

## Configuration

Edit `config.yaml` or files in `configs/` directory to customize:
- Data sources and parameters
- Model architecture
- Training hyperparameters
- Evaluation metrics

## Requirements

See `requirements.txt` for a complete list of dependencies.

## License

MIT License
# stock-regime-predictor
