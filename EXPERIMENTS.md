# EXPERIMENTS.md — MarketMind AI
**Purpose:** Record of all training runs, ablations, and baseline comparisons.

---

## How to Add an Experiment

Run the full pipeline and copy results here from `reports/evaluation/summary_report.txt`.

```bash
python scripts/download_data.py
python scripts/run_regime_analysis.py --save
python scripts/train_model.py --config config.yaml
python scripts/evaluate_model.py
```

---

## Experiment Template

```
### EXP-NNN — <Short description>
| Property | Value |
|----------|-------|
| ID | EXP-NNN |
| Date | YYYY-MM-DD |
| Tickers | |
| Train range | |
| Val range | |
| Test range | |
| Sequence length | |
| Hidden dim | |
| Layers | |
| Dropout | |
| Gate type | |
| Attention | |
| Epochs trained | |
| Best val epoch | |
| Test RMSE | |
| Test MAE | |
| Test R² | |
| Test MDA | |
| Sharpe ratio | |
| Max drawdown | |
| Notes | |
```

---

## Recorded Experiments

> **Status:** No experiments have been run yet in this repository.
> Run the pipeline on your machine, record results below, and commit.
>
> Pre-filling results without running experiments would be academic dishonesty.

---

## Ablation Study Design

The following ablation axes are implemented and can be run:

| Ablation | Config change | Purpose |
|----------|--------------|---------|
| No regime gating | Use `VanillaLSTM` from ModelFactory | Does gating add value? |
| No attention | `use_attention: false` (default) | Does temporal attention add value? |
| Additive gate | `gate_type: additive` | Multiplicative vs additive gating |
| Unidirectional | `bidirectional: false` | Does within-window bidirectionality help? |
| No sentiment | Remove columns 15–19 from feature list | Do sentiment features add value? |
| K=2 regimes | `n_regimes: 2` in hmm config | How many regimes are optimal? |
| K=4 regimes | `n_regimes: 4` in hmm config | How many regimes are optimal? |
| Filtered vs smoothed | `predict_filtered()` vs `predict_proba()` | Does causal regime detection matter? |

---

## Baseline Comparison Template

| Model | RMSE | MAE | R² | MDA (%) | Sharpe |
|-------|------|-----|----|---------|--------|
| Naive (last value) | — | — | — | — | — |
| Historical mean | — | — | — | — | — |
| ARIMA(5,1,0) | — | — | — | — | — |
| GARCH(1,1) | — | — | — | — | — |
| Random Forest | — | — | — | — | — |
| Gradient Boosting | — | — | — | — | — |
| VanillaLSTM | — | — | — | — | — |
| **HMM-Gated BiLSTM** | — | — | — | — | — |

*Fill in after running `python scripts/evaluate_model.py`.*

---

## Model Selection Criteria

Models are ranked by **overall rank** computed as the mean of:
1. RMSE rank (lower is better)
2. R² rank (higher is better)
3. MDA rank (higher is better)
4. Sharpe ratio rank (higher is better)

Statistical significance of differences is assessed using the **Diebold-Mariano test** (implemented in `src/evaluation/metrics/statistical_tests.py`).
