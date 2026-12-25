# Demo Script — MarketMind AI
**Format:** Screen recording with narration  
**Target length:** 8–10 minutes  
**Tool:** OBS Studio, Loom, or any screen capture with audio

---

## Pre-recording Checklist

- [ ] Repository cloned and virtual environment activated
- [ ] `pip install -r requirements.txt` completed
- [ ] `python scripts/download_data.py` completed (data in `data/processed/`)
- [ ] `python scripts/run_regime_analysis.py --save` completed
- [ ] `python scripts/train_model.py` completed (model in `models/`)
- [ ] Terminal window ready at repository root
- [ ] Browser ready for Streamlit

---

## Scene 1 — Problem Introduction (0:00–1:00)

**Show:** Blank terminal, then open `docs/methodology.md` in editor.

**Narration:**
> "Financial markets don't behave the same way all the time.
> During the 2020 COVID crash, daily moves of 5–10% were normal.
> In 2023, the same stocks moved less than 1% per day.
> A single neural network that ignores this structural shift will underfit in calm periods and mispredict in volatile ones.
>
> MarketMind AI solves this with a two-stage approach:
> first, detect the current market regime using a Hidden Markov Model;
> second, condition a Bidirectional LSTM's predictions on that regime via a learned gate."

---

## Scene 2 — Repository Tour (1:00–1:45)

**Show:** File tree in editor (VS Code or terminal `tree /F /A`).

**Narration:**
> "The project is structured as a production ML system:
> - `src/data/` — data collection, cleaning, and feature engineering
> - `src/models/` — HMM, BiLSTM, and baseline architectures
> - `src/pipeline/` — orchestration pipelines
> - `scripts/` — four numbered pipeline steps
> - `tests/` — 83 automated tests
> - Configuration in `config.yaml`, results in `reports/`"

---

## Scene 3 — Data Pipeline (1:45–3:00)

**Show:** `scripts/download_data.py` source, then run it in terminal.

**Narration:**
> "The data pipeline downloads adjusted daily OHLCV prices from Yahoo Finance
> for AAPL, GOOGL, MSFT, TSLA, and RELIANCE.NS — about 6,000 rows total.
>
> It then computes 14 technical indicators including RSI, MACD, Bollinger Bands, and ATR.
> Sentiment features are added from VADER — these require a news API key,
> so without one the pipeline uses neutral placeholder values, which is explicitly logged.
>
> The critical engineering decision here is the split strategy:
> each ticker gets its own 70/15/15 chronological boundary,
> and sequences are built per-ticker to prevent cross-ticker contamination.
>
> The StandardScaler is fitted on training data only and applied to validation and test."

---

## Scene 4 — HMM Regime Detection (3:00–4:30)

**Show:** `scripts/run_regime_analysis.py`, then the output in `reports/regime_analysis/`.  
Show `regime_timeline.png`.

**Narration:**
> "The Hidden Markov Model identifies three latent market states from four features:
> rolling volatility, volume ratio, ATR, and the daily high-low range.
>
> Notice that regimes are labelled empirically from their characteristics after fitting —
> not by state index.  State 0 might be Low_Volatility on one training run and
> Medium_Volatility on another, depending on data.
>
> There's an important subtlety here about temporal correctness.
> For BiLSTM training features, I use `predict_filtered()` —
> which uses only the forward algorithm and accesses no future observations.
> The smoothed Viterbi probabilities are only used for the visualisation you see here.
>
> The HMM is fitted exclusively on the training split.
> This prevents any test-period market conditions from influencing the emission distributions."

---

## Scene 5 — HMM-Gated BiLSTM Architecture (4:30–5:30)

**Show:** `src/models/neural/hmm_gated_bilstm.py` — the docstring diagram.

**Narration:**
> "The neural network takes a 60-day window of 19 features.
> A feature extractor projects them to the hidden dimension.
> Then a 2-layer bidirectional LSTM produces a hidden state for each of the 60 time steps.
>
> I take the last time step's hidden state and multiply it element-wise by a gate.
> That gate is computed from the HMM regime probabilities through a learned linear layer
> followed by a sigmoid.
>
> Mathematically: gated_h = h_last ⊙ σ(W_gate · p_regime + b_gate)
>
> The gate learns which hidden dimensions to amplify or suppress based on
> whether we're in a low, medium, or high volatility regime.
>
> I want to flag the bidirectionality question that often comes up in interviews:
> using both forward and backward passes within a fixed 60-day window
> does NOT introduce look-ahead bias.
> The model never sees observations beyond day 60 in the window.
> Bidirectional here means scanning the window in both directions —
> not accessing future market data."

---

## Scene 6 — Training (5:30–6:15)

**Show:** `models/` directory with saved checkpoint, training curves from `reports/figures/`.

**Narration:**
> "Training runs for up to 100 epochs with Adam, learning rate 0.001,
> and ReduceLROnPlateau scheduling.
> Early stopping triggers after 10 epochs without validation improvement.
>
> Here are the actual training curves from the saved run.
> The validation loss tracks the training loss cleanly — no overfitting spike.
>
> The model predicts standardised next-day returns.
> The target scaler is saved alongside the model so inference can inverse-transform predictions."

---

## Scene 7 — Dashboard (6:15–8:00)

**Show:** `streamlit run src/visualization/dashboards/streamlit_app.py` in browser.

**Steps to show:**
1. Click "Initialize Models" → models load successfully
2. Select AAPL, 6-month period
3. Show Price Analysis tab with regime-coloured background
4. Show regime distribution pie chart and transition matrix
5. Show Technical Indicators tab (RSI, MACD, Bollinger Bands)
6. Show History tab, download a CSV
7. Point out the disclaimer at the bottom

**Narration:**
> "The dashboard loads the trained HMM and BiLSTM and runs live inference.
> The coloured regions on the price chart correspond to regime labels —
> green for low volatility, yellow for medium, red for high.
>
> Notice the sidebar shows only metrics computed from actual evaluation runs,
> not hardcoded constants.
> The directional accuracy tracks correct next-day direction predictions within this session.
>
> The disclaimer is important: sentiment features use neutral placeholders here
> because I don't have a live news API connected.
> The model's predictions are for research purposes only — not financial advice."

---

## Scene 8 — Test Suite (8:00–8:45)

**Show:** `python -m pytest tests/ -v` running in terminal.

**Narration:**
> "The project has 83 automated tests organised into five modules:
> data pipeline, HMM, model architecture, evaluation metrics, and end-to-end integration.
>
> Tests run in about 15 seconds on CPU with no network calls or model files.
> Every test currently passes — including the integration test that verifies
> the full path from raw data to BiLSTM prediction."

---

## Scene 9 — Closing (8:45–9:30)

**Show:** `PROJECT_AUDIT.md` summary table, then `FINAL_REPORT.md`.

**Narration:**
> "To summarise what this project demonstrates:
>
> Technically: a correct implementation of HMM-gated sequence prediction
> with explicit temporal leakage prevention, empirical regime labelling,
> and a distinction between filtered and smoothed HMM probabilities that
> is often overlooked in similar projects.
>
> Engineering quality: clean abstractions, 83 passing tests, lazy optional imports,
> honest evaluation against 7 baselines, and documentation that matches the code.
>
> Limitations are documented clearly: sentiment requires a news API,
> results require actually running the pipeline, and this is a research prototype,
> not a production trading system.
>
> Thank you."

---

## Recording Notes

- Record at 1920×1080, 30 fps
- Use a quiet environment for narration
- Keep terminal font size at 14pt+ for readability
- Compress to MP4 H.264 for GitHub/portfolio upload
- Suggested filename: `demo/marketmind_ai_demo.mp4`

---

*Screen recording was not available in the automated engineering session.  Record manually using the script above.*
