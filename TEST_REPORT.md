# TEST_REPORT.md — MarketMind AI
**Run Date:** December 25, 2026  
**Environment:** Python 3.11.9 · pytest 9.2.0 · Windows  
**Command:** `python -m pytest tests/ -v --tb=short -q`

---

## Summary

| Metric | Value |
|--------|-------|
| **Total tests** | 83 |
| **Passed** | 83 |
| **Failed** | 0 |
| **Errors** | 0 |
| **Duration** | ~13 s |

All 83 tests pass on a cold run with no pre-trained model files.

---

## Test Modules

### `tests/test_data_pipeline.py` — 25 tests ✅

Covers `DataCleaner`, `TechnicalIndicators`, `TimeSeriesDataSplitter`, and `SequenceCreator`.

| Test | Purpose |
|------|---------|
| `test_forward_fill_removes_nans` | ffill strategy eliminates NaN gaps |
| `test_backward_fill` | bfill can fix first-row NaN |
| `test_drop_strategy` | drop reduces row count correctly |
| `test_remove_duplicates` | deduplicated by date+ticker |
| `test_cap_outliers_preserves_length` | Winsorising does not drop rows |
| `test_clean_price_data_fixes_high_lt_low` | high ≥ low enforced |
| `test_clean_price_data_removes_negative_prices` | zero/negative prices removed |
| `test_unknown_strategy_raises` | ValueError on bad strategy name |
| `test_rsi_range` | RSI stays in [0, 100] |
| `test_macd_columns_created` | macd, macd_signal, macd_histogram present |
| `test_bollinger_bands_upper_gt_lower` | bb_upper ≥ bb_lower |
| `test_atr_non_negative` | ATR ≥ 0 |
| `test_returns_calculated` | 'return' and 'log_return' columns created |
| `test_add_all_indicators_no_crash` | full indicator pipeline survives |
| `test_add_all_indicators_no_inf` | no Inf values in indicator output |
| `test_ratios_sum_to_one` | invalid ratios raise ValueError |
| `test_split_by_date_sizes` | total rows preserved |
| `test_split_by_date_chronological` | train < val < test date order |
| `test_no_overlap_between_splits` | zero date overlap between splits |
| `test_walk_forward_splits_count` | correct number of folds |
| `test_walk_forward_test_after_train` | test always after train in every fold |
| `test_split_per_ticker_no_overlap` | multi-ticker split sums to original |
| `test_sequence_shapes` | (n, seq_len, n_features) output verified |
| `test_no_future_leakage` | target is strictly post-window row |
| `test_scaler_fitted_on_train_only` | test sequences finite with train scaler |

---

### `tests/test_evaluation.py` — 18 tests ✅

Covers `RegressionMetrics` and `TradingMetrics`.

| Test | Purpose |
|------|---------|
| `test_rmse_perfect` | RMSE = 0 for perfect predictions |
| `test_mae_perfect` | MAE = 0 for perfect predictions |
| `test_r2_perfect` | R² = 1.0 for perfect predictions |
| `test_r2_range_noisy` | R² stays in [-1, 1] |
| `test_mda_all_correct` | directional accuracy = 100% |
| `test_all_metrics_returns_dict` | required keys present |
| `test_all_metrics_finite` | no NaN in output |
| `test_rmse_vs_mae_ordering` | RMSE ≥ MAE (Jensen) |
| `test_theils_u_lt_one_beats_naive` | perfect predictor < 1 |
| `test_sharpe_positive_for_good_strategy` | positive Sharpe for strong returns |
| `test_max_drawdown_non_positive` | drawdown ≤ 0 |
| `test_win_rate_range` | win rate in [0, 100] |
| `test_all_metrics_dict_complete` | all 11 metrics present |
| `test_all_metrics_finite` | all values finite |
| `test_calculate_returns_length` | output same length as inputs |
| `test_calculate_returns_finite` | no Inf/NaN in strategy returns |
| `test_empty_returns` | empty input returns all zeros |
| `test_sortino_lte_sharpe_for_negative_skew` | both metrics finite |

---

### `tests/test_hmm.py` — 15 tests ✅

Covers `HMMRegimeDetector` including the new `predict_filtered()` method.

| Test | Purpose |
|------|---------|
| `test_fit_sets_is_fitted` | is_fitted flag set after fit |
| `test_fit_assigns_regime_names` | empirical names assigned |
| `test_predict_requires_fit` | RuntimeError without fit |
| `test_predict_length` | output aligned with input |
| `test_predict_valid_labels` | labels in {0, 1, 2} |
| `test_predict_proba_shape` | (n, 3) output |
| `test_predict_proba_sums_to_one` | rows sum to 1.0 ± 1e-5 |
| `test_predict_filtered_shape` | (n, 3) filtered output |
| `test_predict_filtered_sums_to_one` | rows sum to 1.0 ± 1e-4 |
| `test_filtered_labels_valid` | labels in {0, 1, 2} |
| `test_filtered_differs_from_smoothed` | both run without error |
| `test_regime_characteristics_keys` | count/percentage in every regime |
| `test_regime_percentages_sum_to_100` | total ≈ 100% |
| `test_save_load_roundtrip` | loaded model predicts identically |
| `test_missing_feature_fallback` | warning emitted, no crash |

---

### `tests/test_integration.py` — 6 tests ✅

End-to-end pipeline tests exercising feature engineering → splitting → scaling → HMM → BiLSTM.

| Test | Purpose |
|------|---------|
| `test_train_sequences_shape` | shape (n, 30, 5) |
| `test_no_train_test_temporal_overlap` | zero date overlap |
| `test_scaler_fitted_on_train_only` | test features finite with train scaler |
| `test_hmm_fitted_on_train_only` | HMM predict on test set succeeds |
| `test_filtered_probs_causal` | filtered shapes match input lengths |
| `test_bilstm_forward_with_regime` | model(X, regime) → (8, 1), finite |

---

### `tests/test_model.py` — 19 tests ✅

Covers `HMMGatedBiLSTM`, baseline models, and `ModelFactory`.

| Test | Purpose |
|------|---------|
| `test_output_shape_no_regime` | (B, 1) output without regime |
| `test_output_shape_with_regime` | (B, 1) output with regime |
| `test_output_is_finite` | no Inf/NaN in predictions |
| `test_return_internals` | gate and gated tensors returned |
| `test_additive_gate` | additive gating works |
| `test_attention_enabled` | attention weights returned |
| `test_invalid_gate_type` | ValueError for bad gate type |
| `test_unidirectional` | unidirectional BiLSTM works |
| `test_gradient_flows` | gradients propagate to input |
| `test_regime_modulation_changes_output` | regime affects output |
| `test_vanilla_lstm_shape` | (B, 1) output |
| `test_vanilla_lstm_ignores_regime` | accepts and ignores regime |
| `test_lstm_multimodal_shape` | (B, 1) with regime |
| `test_transformer_baseline_shape` | (B, 1) output |
| `test_factory_creates_model[hmm_gated_bilstm]` | factory creates model |
| `test_factory_creates_model[vanilla_lstm]` | factory creates model |
| `test_factory_creates_model[transformer]` | factory creates model |
| `test_factory_lstm_multimodal` | factory + regime forward |
| `test_factory_unknown_type_raises` | ValueError for unknown type |

---

## Known Limitations

- **External network tests not included**: `StockCollector.fetch_data()` and `NewsCollector.fetch_data()` are not tested with live API calls. Use `pytest-mock` / VCR cassettes for integration with external APIs.
- **No GPU tests**: Tests run on CPU only. GPU path is not exercised in CI.
- **arch / statsmodels optional**: ARIMA and GARCH benchmarks degrade gracefully to historical-mean fallback when these packages are not installed. Tests do not verify their accuracy.
- **Dashboard not auto-tested**: Streamlit UI tests require a browser automation framework (Selenium / Playwright). The dashboard was verified manually.

---

## How to Run

```bash
# From repository root
pip install -r requirements.txt
python -m pytest tests/ -v
```

Expected output: `83 passed` in approximately 15 seconds on a modern CPU.
