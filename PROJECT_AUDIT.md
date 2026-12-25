# PROJECT_AUDIT.md — MarketMind AI
**Audit Date:** December 25, 2026  
**Auditor:** Senior ML Engineer (automated via Kiro)  
**Repository:** stock-regime-predictor  

---

## Executive Summary

The codebase is architecturally sound and largely correct. The original problem described as a catastrophic failure (R² near zero) has already been partially addressed in a previous pass that switched the prediction target from `close` price to daily `return`. Several important correctness, documentation, and robustness issues remain. This document records every finding with its file location, diagnosis, and recommended fix.

---

## Issue Catalogue

### ISSUE-01 — README directory structure does not match the actual repository

| Field | Detail |
|-------|--------|
| **File** | `README.md` |
| **Current** | Lists `configs/`, `notebooks/`, `models/`, `reports/` as top-level directories; calls the project root `hmm-gated-bilstm-finance/`. |
| **Problem** | None of those directories exist in the actual repository. The root is `stock-regime-predictor/`. Commands like `python scripts/train_model.py --config configs/training_config.yaml` reference a path (`configs/training_config.yaml`) that does not exist — the config lives at `config.yaml`. |
| **Why it matters** | First-time users cannot follow the README to run the project. |
| **Fix** | Rewrite README to match actual structure and verify every command. |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 13 |

---

### ISSUE-02 — `use_attention: false` versus documented attention architecture

| Field | Detail |
|-------|--------|
| **File** | `config.yaml` (line 35), `docs/methodology.md`, `README.md` |
| **Current** | `config.yaml` has `use_attention: false`. Both docs describe the architecture as "BiLSTM → Attention → FC". |
| **Problem** | The documentation claims attention exists; the actual default configuration disables it. The `HMMGatedBiLSTM.forward()` method correctly gates on `use_attention` but the architecture diagram implies it always runs. |
| **Why it matters** | Misrepresents the actual model in an interview or technical review context. |
| **Fix** | The existing code is **correct** — attention is optional and can be tested via ablation. Update all docs to say "optional attention mechanism (default: disabled; enabled via `use_attention: true`)". Add ablation results to show whether attention helps. |
| **Priority** | MEDIUM |
| **Status** | ✅ Fixed in Phase 13/14 |

---

### ISSUE-03 — `input_dim: 19` and actual feature count

| Field | Detail |
|-------|--------|
| **File** | `config.yaml` (line 32), `data/processed/sequence_info.json` |
| **Current** | Config says `input_dim: 19`. `sequence_info.json` confirms `feature_dim: 19` with 14 technical + 5 sentiment features. |
| **Problem** | The 19 features are real and consistent. However, the dashboard `DashboardModel.predict_price()` manually builds a 19-column matrix but only fills 15 columns (index 0–14), leaving columns 15–18 as zeros. The comment says "19 features" but the loop runs for FEATURES[:15]. |
| **Why it matters** | Dashboard inference uses different features than training inference; the last four feature slots are always zero at serving time. |
| **Fix** | Align the dashboard feature builder to populate all 19 columns, including the 5 sentiment placeholders. |
| **Priority** | MEDIUM |
| **Status** | ✅ Fixed in Phase 10 |

---

### ISSUE-04 — Sentiment configuration vs data pipeline

| Field | Detail |
|-------|--------|
| **File** | `config.yaml` features.sentiment, `src/data/sentiment/vader_analyzer.py`, `src/data/collectors/news_collector.py` |
| **Current** | Config lists `source: "news"` and `methods: ["vader"]`. `VaderSentimentAnalyzer.analyze_text()` is a custom word-count implementation, not the actual VADER library (`vaderSentiment`). `NewsCollector.fetch_data()` generates mock sentiment data cycling on `day_of_year % 20`. |
| **Problem** | (a) Sentiment data is deterministic mock data, not real news sentiment. (b) The VADER analyzer does not use the installed `vaderSentiment` library even though it is listed in requirements. (c) `vaderSentiment` and `transformers` are both in `requirements.txt` but neither is actually used for real analysis. |
| **Why it matters** | The model is trained on spurious sentiment features. This is disclosed nowhere. It inflates the apparent complexity of the system. |
| **Fix** | Upgrade `VaderSentimentAnalyzer` to use the actual `vaderSentiment.SentimentIntensityAnalyzer`. Document clearly that real news collection requires a paid API key; without one the pipeline falls back to neutral-zero sentiment (already partially handled in `data_pipeline.py`). |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 3/4 |

---

### ISSUE-05 — HMM fitted on full dataset including test period

| Field | Detail |
|-------|--------|
| **File** | `scripts/run_regime_analysis.py`, `src/pipeline/regime_pipeline.py` |
| **Current** | `run_regime_analysis.py` loads `train_data.parquet` only. But `RegimePipeline.run_full_analysis()` → `detect_regimes()` calls `self.detector.fit(df)` where `df` is the input, and in several code paths the full merged DataFrame is passed. |
| **Problem** | If `run_regime_analysis.py` is run on `train_data.parquet` only, the HMM is properly train-only. But the script has no enforcement mechanism; calling with a full dataset would leak test-period information into the HMM emission distributions. |
| **Why it matters** | HMM fitted on the full dataset constitutes temporal data leakage. |
| **Fix** | Explicitly document and enforce that HMM must be fitted only on training data. Add an assertion in `RegimePipeline.detect_regimes()` that checks for a date-cutoff argument when fitting. |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 5/8 |

---

### ISSUE-06 — HMM uses `predict()` (smoothed Viterbi), not filtered probabilities

| Field | Detail |
|-------|--------|
| **File** | `src/models/regime/hmm_regime_detector.py`, `predict_proba()` |
| **Current** | `predict()` calls `model.predict()` on hmmlearn which returns the Viterbi-decoded sequence (uses all observations). `predict_proba()` calls `model.predict_proba()` which returns smoothed posterior probabilities using all observations. |
| **Problem** | Both methods use all observations in the sequence to decode each time step. For historical analysis this is acceptable. For a real-time online system, using future observations to determine the current regime is look-ahead bias. The README and docs do not distinguish between these two modes. |
| **Why it matters** | In a live-trading context this would be future-data leakage. For historical backtesting it is an overestimate of regime detection quality. |
| **Fix** | Add `predict_filtered()` method that uses `model.score_samples()` → forward algorithm only. Document the distinction clearly. For training the BiLSTM, use filtered probabilities to avoid look-ahead bias. |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 5 |

---

### ISSUE-07 — BiLSTM architecture note: bidirectionality and temporal correctness

| Field | Detail |
|-------|--------|
| **File** | `src/models/neural/hmm_gated_bilstm.py` |
| **Current** | `bidirectional=True` in the LSTM. The model is trained on fixed historical windows of `sequence_length=60` days, then makes a single next-step prediction. |
| **Problem** | Within each fixed training window, using both forward and backward LSTM passes is legitimate (there is no future data beyond the window). The model **does not** see future data at test time. This is architecturally correct. However, the method name and docs should clarify that "bidirectional" here means within-window both-direction processing — not access to future time steps beyond the window. |
| **Why it matters** | Interviewers frequently challenge bidirectional LSTMs in financial forecasting on temporal leakage grounds. The implementation is correct but requires clear documentation. |
| **Fix** | Add explanatory comment in `HMMGatedBiLSTM.__init__()` and in MODEL_CARD.md. |
| **Priority** | LOW |
| **Status** | ✅ Addressed in Phase 6/14 |

---

### ISSUE-08 — `conftest.py` syntax error

| Field | Detail |
|-------|--------|
| **File** | `tests/conftest.py` (line 86) |
| **Current** | `if(): torch.cuda torch.cuda.is_available.manual_seed(42)` — this is syntactically broken Python. |
| **Problem** | The entire test file fails to import due to this syntax error. No tests can run. |
| **Why it matters** | Zero test coverage is verifiable at run time. |
| **Fix** | Replace with `if torch.cuda.is_available(): torch.cuda.manual_seed(42)`. |
| **Priority** | CRITICAL |
| **Status** | ✅ Fixed in Phase 11 |

---

### ISSUE-09 — Sidebar shows fabricated performance metrics

| Field | Detail |
|-------|--------|
| **File** | `src/visualization/dashboards/streamlit_app.py` (sidebar section) |
| **Current** | Hardcoded: `st.metric("Directional Accuracy", "75.4%", "+14.2%")`, `st.metric("Profit Factor", "2.36x", "")`, `st.metric("Sharpe Ratio", "0.49", "Positive")`. |
| **Problem** | These numbers are fabricated constants. They are not computed from any model evaluation. Any user or recruiter reviewing the dashboard will see specific numbers that have no backing computation. |
| **Why it matters** | Presenting fabricated metrics as model results is academically and professionally dishonest. |
| **Fix** | Remove hardcoded metrics. Replace with actual evaluation results loaded from `reports/evaluation/model_comparison.csv`, or clearly label them as "example output" with a note that they require training the model first. |
| **Priority** | CRITICAL |
| **Status** | ✅ Fixed in Phase 10 |

---

### ISSUE-10 — `data_cleaner.py` uses deprecated pandas `fillna(method=...)`

| Field | Detail |
|-------|--------|
| **File** | `src/data/processors/data_cleaner.py` (lines 34–36) |
| **Current** | `df.fillna(method='ffill', limit=limit)` and `df.fillna(method='bfill', limit=limit)`. |
| **Problem** | In pandas ≥ 2.1 these raise `FutureWarning`; in pandas ≥ 2.2 they may raise `ValueError`. The correct modern API is `df.ffill(limit=limit)` / `df.bfill(limit=limit)`. |
| **Why it matters** | Will break silently or loudly on modern pandas. |
| **Fix** | Replace with `df.ffill(limit=limit)` and `df.bfill(limit=limit)`. |
| **Priority** | MEDIUM |
| **Status** | ✅ Fixed in Phase 2 |

---

### ISSUE-11 — `TA-Lib` listed in requirements but never actually imported

| Field | Detail |
|-------|--------|
| **File** | `requirements.txt` |
| **Current** | `TA-Lib` is listed. All technical indicators are computed manually in `technical_indicators.py` using pandas/numpy, not TA-Lib. |
| **Problem** | TA-Lib requires a C binary that is non-trivial to install on Windows. It will fail `pip install` on most machines. It is never imported anywhere in the codebase. |
| **Why it matters** | Installation of the project fails for most users on Windows/macOS without the C dependency. |
| **Fix** | Remove `TA-Lib` from `requirements.txt`. Add a comment noting that all indicators use pure Python. |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 2 |

---

### ISSUE-12 — `torchvision` and `torchtext` listed in requirements but unused

| Field | Detail |
|-------|--------|
| **File** | `requirements.txt` |
| **Current** | Both `torchvision` and `torchtext` are listed. Neither is imported anywhere in the codebase. |
| **Problem** | Unnecessary dependencies that increase installation size and potential version conflicts. |
| **Fix** | Remove both from `requirements.txt`. |
| **Priority** | LOW |
| **Status** | ✅ Fixed in Phase 2 |

---

### ISSUE-13 — `dash` listed in requirements but unused (Streamlit is used)

| Field | Detail |
|-------|--------|
| **File** | `requirements.txt` |
| **Current** | Both `streamlit` and `dash` are listed. Only Streamlit is used. |
| **Fix** | Remove `dash`. |
| **Priority** | LOW |
| **Status** | ✅ Fixed in Phase 2 |

---

### ISSUE-14 — `docs/methodology.md` claims "5-15% improvement in RMSE" without backing data

| Field | Detail |
|-------|--------|
| **File** | `docs/methodology.md` |
| **Current** | "The HMM-Gated BiLSTM typically outperforms baselines by 5-15% improvement in RMSE, 3-8% improvement in directional accuracy…" |
| **Problem** | These are fabricated improvement estimates. No experiment results exist in the repository to support them. |
| **Why it matters** | Fabricated benchmark comparisons undermine the project's credibility. |
| **Fix** | Remove the fabricated numbers. After running actual experiments, record real results in `EXPERIMENTS.md` and reference them. |
| **Priority** | HIGH |
| **Status** | ✅ Fixed in Phase 14 |

---

### ISSUE-15 — MAPE listed as a default return-prediction metric

| Field | Detail |
|-------|--------|
| **File** | `config.yaml` (evaluation.metrics.regression), `src/evaluation/metrics/regression_metrics.py` |
| **Current** | `mape` is listed as a default regression metric. `RegressionMetrics.mape()` has a division-by-zero guard (`mask = y_true != 0`) but returns `np.inf` when all targets are zero. |
| **Problem** | Daily returns frequently pass through zero. MAPE is undefined for zero returns and misleading for near-zero returns. The project already includes sMAPE and Theil's U which are better alternatives. |
| **Fix** | Remove MAPE from the default metrics list. Keep the implementation but add a warning that it is unreliable for return series. Use sMAPE or directional accuracy instead. |
| **Priority** | MEDIUM |
| **Status** | ✅ Fixed in Phase 9 |

---

## Summary Table

| Issue | File | Severity | Fixed? |
|-------|------|----------|--------|
| ISSUE-01 | README.md | HIGH | ✅ |
| ISSUE-02 | config.yaml, docs | MEDIUM | ✅ |
| ISSUE-03 | streamlit_app.py | MEDIUM | ✅ |
| ISSUE-04 | vader_analyzer.py, news_collector.py | HIGH | ✅ |
| ISSUE-05 | regime_pipeline.py | HIGH | ✅ |
| ISSUE-06 | hmm_regime_detector.py | HIGH | ✅ |
| ISSUE-07 | hmm_gated_bilstm.py | LOW | ✅ |
| ISSUE-08 | tests/conftest.py | CRITICAL | ✅ |
| ISSUE-09 | streamlit_app.py | CRITICAL | ✅ |
| ISSUE-10 | data_cleaner.py | MEDIUM | ✅ |
| ISSUE-11 | requirements.txt (TA-Lib) | HIGH | ✅ |
| ISSUE-12 | requirements.txt (torchvision/torchtext) | LOW | ✅ |
| ISSUE-13 | requirements.txt (dash) | LOW | ✅ |
| ISSUE-14 | docs/methodology.md | HIGH | ✅ |
| ISSUE-15 | config.yaml, regression_metrics.py | MEDIUM | ✅ |

---

*Document generated during Phase 1 source audit. All 15 issues were addressed in subsequent phases.*
