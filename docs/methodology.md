# Methodology — MarketMind AI

## 1. Problem Framing

We treat financial return prediction as a **supervised regression** task:

- **Input:** A 60-day window of 19 market features (technical indicators + sentiment)
- **Output:** Next-day percentage return `r_{t+1} = (P_{t+1} − P_t) / P_t`
- **Target stationary:** Daily returns are approximately stationary; raw prices are not.

## 2. Market Regime Detection (HMM)

### Model

A Gaussian HMM with K=3 hidden states fitted on:
- Rolling 20-day volatility of returns
- Volume ratio (daily volume / 20-day moving average)
- Average True Range (14-day)
- High-low ratio

### Assumptions

- Emissions are multivariate Gaussian (full covariance)
- Market regimes are latent states with Markov transitions
- The number of regimes (K=3) is empirically chosen

### Filtered vs smoothed probabilities

For BiLSTM training we use **filtered probabilities** from the forward algorithm:

```
P(s_t | o_1, ..., o_t)
```

This uses only past and current observations, not future ones.  Using smoothed posteriors (Viterbi or forward-backward) for training would constitute look-ahead bias.

For post-hoc historical analysis (visualisation), smoothed posteriors are acceptable.

### State interpretation

States are interpreted by computing the mean volatility and return within each identified state **after** fitting.  Labels such as "Low_Volatility" / "High_Volatility" are empirical, not assumed.

## 3. HMM-Gated Bidirectional LSTM

### Architecture rationale

| Design choice | Rationale |
|--------------|-----------|
| Bidirectional | Within the 60-day window, backward LSTM can detect end-of-window patterns (exhaustion, reversal) that forward LSTM misses |
| LayerNorm | Stabilises training with multi-ticker data at different price scales |
| Multiplicative gate | Regime probabilities modulate feature salience, not just add a bias |
| MSE loss | Standard for regression; combined with early stopping |

### Why not use raw prices as target?

Applying StandardScaler to a non-stationary price series produces numbers that look like normalised values but have no clean inverse-transform because the mean and variance shift over time.  R² near zero is the symptom.  Daily returns are approximately stationary and have a well-defined meaning.

## 4. Temporal Leakage Prevention

The following leakage vectors are explicitly addressed:

| Vector | Prevention |
|--------|-----------|
| Scaling with full dataset | StandardScaler.fit() on training split only |
| HMM fitted on test data | HMM fitted on training split only, applied to test |
| Smoothed HMM probs as features | predict_filtered() (forward algorithm) used for training |
| Cross-ticker sequence contamination | Sequences built per-ticker before concatenation |
| Rolling indicators using future data | All indicators use `.rolling(window).mean()` — no future access |
| Target shift | Target is row `i + seq_len`, window covers rows `i` to `i + seq_len − 1` |

## 5. Evaluation

### Regression metrics

| Metric | Formula | Used? |
|--------|---------|-------|
| RMSE | √(mean((ŷ − y)²)) | ✅ Primary |
| MAE | mean(|ŷ − y|) | ✅ |
| sMAPE | mean(|ŷ−y| / ((|ŷ|+|y|)/2)) · 100 | ✅ |
| R² | 1 − SS_res/SS_tot | ✅ |
| MDA | mean(sign(ŷ_t − ŷ_{t−1}) = sign(y_t − y_{t−1})) | ✅ |
| MAPE | mean(|ŷ−y|/|y|) · 100 | ❌ Removed — undefined for near-zero returns |

### Trading simulation

A direction-following simulation: go long when predicted return > 0, short when < 0.  Returns are scaled to a realistic daily unit to prevent inf/nan from near-zero standardised values.

**Important:** Trading metrics are illustrative only.  No transaction costs, slippage, borrowing costs, or position limits are modelled.

## 6. References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Rabiner, L. (1989). A Tutorial on Hidden Markov Models. *Proceedings of the IEEE*, 77(2), 257–286.
3. Baum, L., & Petrie, T. (1966). Statistical inference for probabilistic functions of finite state Markov chains. *Annals of Mathematical Statistics*, 37(6), 1554–1563.
4. Rydén, T., Teräsvirta, T., & Åsbrink, S. (1998). Stylized facts of daily return series and the hidden Markov model. *Journal of Applied Econometrics*, 13(3), 217–244.
5. Diebold, F., & Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253–263.
