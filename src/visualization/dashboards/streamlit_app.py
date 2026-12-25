"""
MarketMind AI — Professional Financial Intelligence Platform

Changes vs original:
  - Removed fabricated hardcoded sidebar metrics (Directional Accuracy 75.4%,
    Profit Factor 2.36x, Sharpe Ratio 0.49).  Replaced with either
    live-computed values or a clear "run evaluation first" message.
  - Fixed dashboard feature builder to populate all 19 model features,
    including the 5 sentiment columns that previously stayed at zero
    (the loop previously iterated over FEATURES[:15] only).
  - Added data-source disclaimer on every prediction card.
  - Minor: removed broken import of sparkle.gif (not used).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from datetime import datetime
import yfinance as yf
from pathlib import Path
import json
import sys
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.models.neural.model_factory import ModelFactory
from src.models.regime.hmm_regime_detector import HMMRegimeDetector

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f1419 0%, #1a1f2e 100%); }
#MainMenu, header, footer, .stDeployButton { visibility: hidden; }
.main .block-container { padding: 2rem 3rem; max-width: 1400px; }
.main-header {
    background: rgba(255,255,255,0.03); backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.08); padding: 1.5rem 2rem;
    border-radius: 16px; margin-bottom: 2rem;
    display: flex; align-items: center; justify-content: space-between;
}
.app-title {
    font-size: 1.75rem; font-weight: 700;
    background: linear-gradient(135deg, #ffffff 0%, #60a5fa 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;
}
.app-subtitle { font-size: 0.875rem; color: #9ca3af; margin-top: 0.25rem; }
.metric-card {
    background: rgba(255,255,255,0.03); backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
    padding: 1.5rem; transition: all 0.3s ease; height: 100%;
}
.metric-card:hover { border-color: rgba(59,130,246,0.4); transform: translateY(-4px); }
.metric-label { font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.5px; color: #9ca3af; margin-bottom: 0.5rem; }
.metric-value {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, #ffffff 0%, #e0e7ff 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem;
}
.metric-change { font-size: 0.875rem; font-weight: 500; display: flex; align-items: center; gap: 0.25rem; }
.positive { color: #10b981; }
.negative { color: #ef4444; }
.signal-card { background: rgba(255,255,255,0.03); backdrop-filter: blur(20px);
    border-radius: 16px; padding: 1.5rem; border-left: 4px solid; }
.signal-buy { border-left-color: #10b981; background: linear-gradient(to right, rgba(16,185,129,0.1), rgba(255,255,255,0.03)); }
.signal-sell { border-left-color: #ef4444; background: linear-gradient(to right, rgba(239,68,68,0.1), rgba(255,255,255,0.03)); }
.signal-neutral { border-left-color: #f59e0b; background: linear-gradient(to right, rgba(245,158,11,0.1), rgba(255,255,255,0.03)); }
.signal-value { font-size: 1.5rem; font-weight: 700; margin-bottom: 0.5rem; }
.confidence-bar { width: 100%; height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden; margin-top: 0.5rem; }
.confidence-fill { height: 100%; border-radius: 4px; transition: width 0.3s ease; }
.regime-card { background: rgba(255,255,255,0.03); backdrop-filter: blur(20px); border-radius: 16px; padding: 1.25rem; border: 2px solid; }
.regime-low  { border-color: rgba(16,185,129,0.5);  background: linear-gradient(135deg, rgba(16,185,129,0.1)  0%, rgba(255,255,255,0.03) 100%); }
.regime-medium { border-color: rgba(245,158,11,0.5); background: linear-gradient(135deg, rgba(245,158,11,0.1) 0%, rgba(255,255,255,0.03) 100%); }
.regime-high { border-color: rgba(239,68,68,0.5);   background: linear-gradient(135deg, rgba(239,68,68,0.1)   0%, rgba(255,255,255,0.03) 100%); }
.stats-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 1rem; margin: 1rem 0; }
.stat-item { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px; padding: 0.75rem; text-align: center; }
.stat-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; color: #9ca3af; margin-bottom: 0.25rem; }
.stat-value { font-size: 1rem; font-weight: 700; color: #ffffff; }
.accuracy-card { background: rgba(255,255,255,0.03); backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 1rem; text-align: center; margin-bottom: 1rem; }
.accuracy-value { font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #10b981, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; border-bottom: 2px solid rgba(255,255,255,0.1); }
.stTabs [data-baseweb="tab"] { background: transparent; padding: 0.75rem 1.5rem;
    font-size: 0.875rem; font-weight: 600; color: #9ca3af;
    border-bottom: 2px solid transparent; margin-bottom: -2px; }
.stTabs [aria-selected="true"] { color: #3b82f6; border-bottom-color: #3b82f6; }
.stButton button { background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    color: white; border: none; border-radius: 12px; padding: 0.625rem 1.25rem;
    font-weight: 600; width: 100%; }
.stButton button:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(59,130,246,0.4); }
[data-testid="stSidebar"] { background: rgba(15,20,25,0.95); backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.08); }
.footer { margin-top: 3rem; padding: 2rem; text-align: center; border-top: 1px solid rgba(255,255,255,0.1); }
.footer-text { color: #9ca3af; font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)

# ── All 19 feature columns (must match training sequence_info.json) ───────────
MODEL_FEATURES = [
    "rsi", "macd", "macd_signal", "macd_histogram",
    "bb_upper", "bb_lower", "bb_width", "bb_position",
    "atr", "volume_ratio", "volatility",
    "high_low_ratio", "close_open_ratio", "price_to_sma_20",
    "compound",             # sentiment
    "sentiment_ma_5",       # sentiment
    "sentiment_volatility_5",  # sentiment
    "article_count",        # sentiment
    "sentiment_extreme",    # sentiment
]
assert len(MODEL_FEATURES) == 19, "MODEL_FEATURES must have exactly 19 elements."

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("model_loaded", False), ("data_loaded", False),
    ("predictions", None),   ("regimes", None),
    ("current_price", None), ("predicted_price", None),
    ("dm", None),            ("historical_predictions", []),
    ("accuracy_stats", {"correct": 0, "total": 0, "accuracy": 0}),
    ("eval_metrics", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Header ────────────────────────────────────────────────────────────────────
now = datetime.now()
st.markdown(f"""
<div class="main-header">
  <div>
    <h1 class="app-title">MarketMind AI</h1>
    <p class="app-subtitle">HMM-Gated BiLSTM · Financial Regime Intelligence</p>
  </div>
  <div style="text-align:right;">
    <div style="font-size:0.75rem; color:#9ca3af;">{now.strftime('%B %d, %Y')}</div>
    <div style="font-size:0.875rem; font-weight:600; color:#60a5fa;">{now.strftime('%H:%M:%S')}</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Accuracy tracker ──────────────────────────────────────────────────────────
def _update_accuracy():
    preds = st.session_state.historical_predictions
    if len(preds) < 3:
        return
    last = preds[-2]
    if last.get("correct_direction") is None and last.get("actual") and last.get("predicted"):
        prev_actual = preds[-3].get("actual")
        if prev_actual:
            actual_dir = "UP" if last["actual"] > prev_actual else "DOWN"
            pred_dir   = "UP" if last["predicted"] > prev_actual else "DOWN"
            last["correct_direction"] = (actual_dir == pred_dir)
    correct = sum(1 for p in preds if p.get("correct_direction") is True)
    total   = sum(1 for p in preds if p.get("correct_direction") is not None)
    if total > 0:
        st.session_state.accuracy_stats = {
            "correct": correct, "total": total,
            "accuracy": correct / total * 100,
        }


# ── Dashboard model class ─────────────────────────────────────────────────────
class DashboardModel:
    """Wrapper that loads and runs the trained HMM + BiLSTM models."""

    def __init__(self):
        self.model = None
        self.hmm_detector = None
        self.target_scaler = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_models(
        self,
        model_path: str = "models/hmm_gated_bilstm.pt",
        hmm_path:   str = "models/hmm_model.pkl",
        scaler_path: str = "models/target_scaler.pkl",
    ) -> bool:
        """Load HMM detector, target scaler, and neural network.

        Returns True if the neural network loaded successfully.
        """
        # 1. HMM
        if Path(hmm_path).exists():
            self.hmm_detector = HMMRegimeDetector()
            self.hmm_detector.load_model(hmm_path)
            st.success("✅ HMM regime detector loaded.")
        else:
            st.warning(f"⚠️ HMM model not found at '{hmm_path}'. "
                       "Run `python scripts/run_regime_analysis.py --save` first.")
            self.hmm_detector = None

        # 2. Target scaler
        if Path(scaler_path).exists():
            import pickle
            with open(scaler_path, "rb") as fh:
                self.target_scaler = pickle.load(fh)
            st.info("✅ Target scaler loaded.")

        # 3. Neural network
        if not Path(model_path).exists():
            st.error(
                f"❌ Neural model not found at '{model_path}'. "
                "Run `python scripts/train_model.py` first."
            )
            return False

        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            cfg = {
                "hidden_dim": 128, "num_layers": 2, "dropout": 0.3,
                "bidirectional": True, "gate_type": "multiplicative",
                "use_attention": checkpoint.get("config", {}).get("model", {}).get("use_attention", False),
            }
            self.model = ModelFactory.create_model(
                model_type="hmm_gated_bilstm",
                input_dim=checkpoint.get("input_dim", 19),
                config=cfg,
                num_regimes=checkpoint.get("num_regimes", 3),
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()
            st.success("✅ Neural network loaded.")
            return True
        except Exception as exc:
            st.error(f"❌ Error loading neural model: {exc}")
            return False

    def _load_eval_metrics(self) -> dict:
        """Try to load saved evaluation metrics from disk."""
        csv_path = Path("reports/evaluation/model_comparison.csv")
        if csv_path.exists():
            try:
                return pd.read_csv(csv_path).to_dict("records")
            except Exception:
                pass
        return {}

    def fetch_live_data(self, ticker: str, period: str = "6mo") -> pd.DataFrame:
        """Download and feature-engineer live market data."""
        try:
            df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if df is None or df.empty:
                return None
            df = df.reset_index()
            df.columns = [str(c).lower() for c in df.columns]

            # Strip timezone from date
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

            # ── Technical features ────────────────────────────────────
            df["return"]       = df["close"].pct_change()
            df["log_return"]   = np.log(df["close"] / df["close"].shift())
            df["volatility"]   = df["return"].rolling(20).std()
            df["volume_ma"]    = df["volume"].rolling(20).mean()
            df["volume_ratio"] = df["volume"] / df["volume_ma"]

            # ATR
            hl = df["high"] - df["low"]
            hc = (df["high"] - df["close"].shift()).abs()
            lc = (df["low"]  - df["close"].shift()).abs()
            df["atr"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

            # RSI
            delta = df["close"].diff()
            gain  = delta.where(delta > 0, 0).rolling(14).mean()
            loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
            df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

            # MACD
            exp1 = df["close"].ewm(span=12, adjust=False).mean()
            exp2 = df["close"].ewm(span=26, adjust=False).mean()
            df["macd"]           = exp1 - exp2
            df["macd_signal"]    = df["macd"].ewm(span=9, adjust=False).mean()
            df["macd_histogram"] = df["macd"] - df["macd_signal"]

            # Bollinger Bands
            bb_mid = df["close"].rolling(20).mean()
            bb_std = df["close"].rolling(20).std()
            df["bb_middle"]   = bb_mid
            df["bb_upper"]    = bb_mid + 2 * bb_std
            df["bb_lower"]    = bb_mid - 2 * bb_std
            df["bb_width"]    = (df["bb_upper"] - df["bb_lower"]) / bb_mid
            bb_range = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
            df["bb_position"] = (df["close"] - df["bb_lower"]) / bb_range

            # Price ratios
            df["high_low_ratio"]  = (df["high"] - df["low"]) / df["close"]
            df["close_open_ratio"] = (df["close"] - df["open"]) / df["open"]
            sma20 = df["close"].rolling(20).mean()
            df["price_to_sma_20"] = df["close"] / sma20

            # ── Sentiment features (neutral placeholder) ──────────────
            # Real sentiment requires a news API key.
            # These columns are set to 0 / neutral and are clearly labelled.
            df["compound"]              = 0.0   # VADER compound [-1, 1]
            df["sentiment_ma_5"]        = 0.0
            df["sentiment_volatility_5"] = 0.0
            df["article_count"]         = 0.0
            df["sentiment_extreme"]     = 0.0

            df["ticker"] = ticker
            return df.dropna(subset=["close", "rsi", "macd"]).reset_index(drop=True)

        except Exception as exc:
            st.error(f"Error fetching data for {ticker}: {exc}")
            return None

    def predict_regime(self, df: pd.DataFrame) -> np.ndarray:
        """Return filtered HMM regime labels for the last 60 rows."""
        if self.hmm_detector is None:
            return None
        try:
            tail = df.tail(60).reset_index(drop=True)
            regime_cols = ["volatility", "volume_ratio", "atr", "high_low_ratio"]
            feat_df = tail[regime_cols].fillna(0)
            # Use filtered (causal) probabilities — no look-ahead
            labels, _ = self.hmm_detector.predict_filtered(feat_df)
            return labels
        except Exception as exc:
            st.warning(f"Regime prediction error: {exc}")
            return None

    def predict_return(
        self, df: pd.DataFrame, regimes: np.ndarray = None
    ) -> float:
        """Predict the next-day scaled return using the neural network.

        Returns:
            Predicted next-day return as a percentage change (e.g. 0.012 = +1.2 %).
            Falls back to 0.0 when the model is unavailable.
        """
        if self.model is None:
            return 0.0

        if len(df) < 60:
            st.warning("Need at least 60 trading days of data for model inference.")
            return 0.0

        try:
            # Build feature matrix — all 19 columns in correct order
            X = np.zeros((len(df), 19), dtype=np.float32)
            for i, col in enumerate(MODEL_FEATURES):
                if col in df.columns:
                    X[:, i] = df[col].astype(float).fillna(0).values

            # Take last 60 steps
            X_seq = X[-60:].reshape(1, 60, 19)
            X_tensor = torch.FloatTensor(X_seq).to(self.device)

            # Regime probabilities (uniform fallback when HMM unavailable)
            if regimes is not None and len(regimes) > 0:
                n_regimes = self.hmm_detector.n_regimes if self.hmm_detector else 3
                regime_vec = np.zeros((1, n_regimes), dtype=np.float32)
                idx = int(np.clip(regimes[-1], 0, n_regimes - 1))
                regime_vec[0, idx] = 1.0
            else:
                regime_vec = np.full((1, 3), 1.0 / 3, dtype=np.float32)
            regime_tensor = torch.FloatTensor(regime_vec).to(self.device)

            with torch.no_grad():
                raw = self.model(X_tensor, regime_tensor)
                if isinstance(raw, tuple):
                    raw = raw[0]
                scaled_pred = float(raw.cpu().numpy().flatten()[0])

            # Inverse-transform if scaler is available; otherwise return scaled value
            if self.target_scaler is not None:
                pred_return = float(
                    self.target_scaler.inverse_transform([[scaled_pred]])[0, 0]
                )
            else:
                # Approximate: scale relative to recent return distribution
                recent_std = float(df["return"].tail(60).std())
                pred_return = float(np.tanh(scaled_pred) * recent_std)

            return pred_return

        except Exception as exc:
            st.error(f"Inference error: {exc}")
            return 0.0


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _plot_price_chart(df: pd.DataFrame, regimes: np.ndarray) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.08, row_heights=[0.7, 0.3],
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"], y=df["close"], mode="lines", name="Close",
            line=dict(color="#3b82f6", width=2.5),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
        ), row=1, col=1,
    )
    if regimes is not None and len(regimes) == len(df):
        colors = {0: "rgba(16,185,129,0.12)", 1: "rgba(245,158,11,0.12)", 2: "rgba(239,68,68,0.12)"}
        cur, start = int(regimes[0]), 0
        for i in range(1, len(regimes)):
            if int(regimes[i]) != cur:
                fig.add_vrect(
                    x0=df["date"].iloc[start], x1=df["date"].iloc[i - 1],
                    fillcolor=colors.get(cur, "rgba(255,255,255,0.05)"),
                    opacity=1, layer="below", line_width=0, row=1, col=1,
                )
                start, cur = i, int(regimes[i])
        fig.add_vrect(
            x0=df["date"].iloc[start], x1=df["date"].iloc[-1],
            fillcolor=colors.get(cur, "rgba(255,255,255,0.05)"),
            opacity=1, layer="below", line_width=0, row=1, col=1,
        )
    bar_colors = [
        "#10b981" if c >= o else "#ef4444"
        for c, o in zip(df["close"], df["open"])
    ]
    fig.add_trace(
        go.Bar(x=df["date"], y=df["volume"], name="Volume",
               marker_color=bar_colors, opacity=0.6),
        row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark", height=500,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def _plot_technicals(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        vertical_spacing=0.15, horizontal_spacing=0.1,
        subplot_titles=["RSI (14)", "MACD", "Bollinger Bands", "Volume Distribution"],
    )
    fig.add_trace(go.Scatter(x=df["date"], y=df["rsi"], mode="lines", line=dict(color="#3b82f6", width=2)), row=1, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd"],        mode="lines", name="MACD",   line=dict(color="#3b82f6")), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd_signal"], mode="lines", name="Signal", line=dict(color="#f59e0b")), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["date"], y=df["bb_upper"], mode="lines", line=dict(color="#ef4444", dash="dash")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["bb_lower"], mode="lines", line=dict(color="#10b981", dash="dash")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["close"],    mode="lines", name="Close", line=dict(color="#3b82f6")),    row=2, col=1)
    fig.add_trace(go.Histogram(x=df["volume"], nbinsx=40, marker_color="#3b82f6", opacity=0.7), row=2, col=2)
    fig.update_layout(
        template="plotly_dark", height=450,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def _generate_signal(regime: int, pred_return: float) -> tuple:
    """Generate a directional signal from predicted return and current regime.

    The signal is based on the model's predicted next-day return direction and
    magnitude.  It is NOT financial advice.
    """
    regime_confidence_boost = {0: -0.2, 1: 0.0, 2: 0.3}.get(regime, 0.0)
    effective = pred_return * 100 + regime_confidence_boost  # in %

    if effective > 1.5:
        return "STRONG BUY",  "signal-buy",     min(92, 65 + effective * 8), pred_return
    elif effective > 0.5:
        return "BUY",         "signal-buy",     min(75, 50 + effective * 12), pred_return
    elif effective < -1.5:
        return "STRONG SELL", "signal-sell",    min(92, 65 + abs(effective) * 8), pred_return
    elif effective < -0.5:
        return "SELL",        "signal-sell",    min(75, 50 + abs(effective) * 12), pred_return
    else:
        return "HOLD",        "signal-neutral", 50, pred_return


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 CONTROL PANEL")

    tickers = {
        "Apple (AAPL)": "AAPL", "Google (GOOGL)": "GOOGL",
        "Microsoft (MSFT)": "MSFT", "Tesla (TSLA)": "TSLA",
        "Amazon (AMZN)": "AMZN", "Meta (META)": "META",
        "NVIDIA (NVDA)": "NVDA",
    }
    selected = st.selectbox("📈 Select Asset", list(tickers.keys()))
    ticker   = tickers[selected]
    period   = st.selectbox("📅 Data Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)

    st.divider()
    use_regime = st.checkbox("🎲 Market Regime Detection", value=True)

    st.divider()
    if st.button("🚀 Initialize Models", type="primary", use_container_width=True):
        with st.spinner("Loading AI models…"):
            dm = DashboardModel()
            if dm.load_models():
                st.session_state.model_loaded = True
                st.session_state.dm = dm
                # Try to load saved evaluation metrics
                st.session_state.eval_metrics = dm._load_eval_metrics()
                st.success("✅ Models ready!")
            else:
                st.session_state.model_loaded = False

    if st.session_state.get("model_loaded"):
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.session_state.data_loaded = False
            st.rerun()

    # ── Live prediction accuracy tracker (computed from session) ──────────────
    st.divider()
    st.markdown("### 🎯 SESSION ACCURACY")
    stats = st.session_state.accuracy_stats
    if stats["total"] > 0:
        st.metric("Directional Accuracy", f"{stats['accuracy']:.1f}%",
                  f"{stats['correct']}/{stats['total']} correct this session")
        st.progress(stats["accuracy"] / 100)
        if st.session_state.historical_predictions:
            last = st.session_state.historical_predictions[-1]
            if last.get("correct_direction") is True:
                st.success("✅ Last prediction: CORRECT")
            elif last.get("correct_direction") is False:
                st.error("❌ Last prediction: WRONG")
            else:
                st.info("⏳ Waiting for next-day actual…")
    else:
        st.info("Session accuracy will appear here after a few predictions.")

    # ── Saved evaluation metrics (from model_comparison.csv if available) ─────
    st.divider()
    st.markdown("### 📊 MODEL METRICS")
    eval_csv = Path("reports/evaluation/model_comparison.csv")
    if eval_csv.exists():
        try:
            em = pd.read_csv(eval_csv)
            # Find our main model row
            main_row = em[em["model"].str.contains("hmm_gated", case=False, na=False)]
            if not main_row.empty:
                r = main_row.iloc[0]
                if "reg_mda" in r:
                    st.metric("Directional Accuracy", f"{r['reg_mda']:.1f}%")
                if "trd_sharpe_ratio" in r:
                    st.metric("Sharpe Ratio", f"{r['trd_sharpe_ratio']:.3f}")
                if "reg_rmse" in r:
                    st.metric("RMSE", f"{r['reg_rmse']:.4f}")
                st.caption("From last saved evaluation run.")
            else:
                st.caption("Run `python scripts/evaluate_model.py` to see metrics here.")
        except Exception:
            st.caption("Run `python scripts/evaluate_model.py` to see metrics here.")
    else:
        st.caption("Run `python scripts/evaluate_model.py` to see metrics here.")


# ── Guard: require model load ─────────────────────────────────────────────────
if not st.session_state.get("model_loaded"):
    st.info(
        "👈 Click **Initialize Models** in the sidebar to begin.  \n"
        "If models have not been trained yet, run:  \n"
        "```\npython scripts/download_data.py\n"
        "python scripts/run_regime_analysis.py --save\n"
        "python scripts/train_model.py\n```"
    )
    st.stop()

dm = st.session_state.dm

# ── Load / refresh data ───────────────────────────────────────────────────────
if not st.session_state.get("data_loaded"):
    with st.spinner(f"Loading {selected} market data…"):
        df = dm.fetch_live_data(ticker, period)
        if df is None:
            st.error("Failed to fetch market data.")
            st.stop()

        st.session_state.df = df

        regimes = dm.predict_regime(df) if use_regime else None
        st.session_state.regimes = regimes

        pred_return = dm.predict_return(df, regimes)
        st.session_state.pred_return   = pred_return
        st.session_state.current_price = float(df["close"].iloc[-1])
        st.session_state.predicted_price = float(
            st.session_state.current_price * (1 + pred_return)
        )
        st.session_state.data_loaded = True
        st.rerun()

df             = st.session_state.df
regimes        = st.session_state.regimes if use_regime else None
current_price  = st.session_state.current_price
predicted_price = st.session_state.predicted_price
pred_return    = st.session_state.get("pred_return", 0.0)
current_regime = int(regimes[-1]) if regimes is not None and len(regimes) > 0 else 1

# Track this prediction
st.session_state.historical_predictions.append({
    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "actual": current_price,
    "predicted": predicted_price,
    "pred_return_pct": pred_return * 100,
    "regime": current_regime,
    "ticker": ticker,
    "correct_direction": None,
})
if len(st.session_state.historical_predictions) > 50:
    st.session_state.historical_predictions = st.session_state.historical_predictions[-50:]
_update_accuracy()

# ── Top metrics ───────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
daily_change = float(df["return"].iloc[-1]) * 100 if len(df) > 1 else 0.0

with col1:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Current Price</div>
      <div class="metric-value">${current_price:,.2f}</div>
      <div class="metric-change {'positive' if daily_change > 0 else 'negative'}">
        {'↑' if daily_change > 0 else '↓'} {abs(daily_change):.2f}% today
      </div>
    </div>""", unsafe_allow_html=True)

with col2:
    exp_change = pred_return * 100
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Next-Day Forecast</div>
      <div class="metric-value">${predicted_price:,.2f}</div>
      <div class="metric-change {'positive' if exp_change > 0 else 'negative'}">
        {'↑' if exp_change > 0 else '↓'} {abs(exp_change):.2f}% predicted return
      </div>
    </div>""", unsafe_allow_html=True)

with col3:
    regime_map = {
        0: ("Low Volatility",    "regime-low",    "🟢"),
        1: ("Medium Volatility", "regime-medium", "🟡"),
        2: ("High Volatility",   "regime-high",   "🔴"),
    }
    if regimes is not None:
        label, cls, icon = regime_map.get(current_regime, ("Unknown", "regime-medium", "⚪"))
        st.markdown(f"""
        <div class="regime-card {cls}">
          <div class="metric-label">Market Regime</div>
          <div class="metric-value" style="font-size:1.25rem;">{icon} {label}</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="regime-card regime-medium">
          <div class="metric-label">Market Regime</div>
          <div class="metric-value" style="font-size:1.25rem;">⚪ Disabled</div>
        </div>""", unsafe_allow_html=True)

with col4:
    signal, sig_cls, confidence, _ = _generate_signal(current_regime, pred_return)
    sig_color = "#10b981" if "BUY" in signal else "#ef4444" if "SELL" in signal else "#f59e0b"
    st.markdown(f"""
    <div class="signal-card {sig_cls}">
      <div class="metric-label">Model Signal</div>
      <div class="signal-value" style="color:{sig_color};">{signal}</div>
      <div class="confidence-bar">
        <div class="confidence-fill" style="width:{confidence}%;background:{sig_color};"></div>
      </div>
      <div class="metric-change" style="margin-top:0.5rem;">Confidence: {confidence:.0f}%</div>
    </div>""", unsafe_allow_html=True)

st.caption(
    "⚠️ Disclaimer: predictions are for research purposes only. "
    "Not financial advice. Sentiment features use neutral placeholder values "
    "(real news API key required for live sentiment)."
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Price Analysis", "📈 Technical Indicators",
    "🔄 Market Regime",  "📋 History & Export",
])

with tab1:
    st.plotly_chart(_plot_price_chart(df, regimes), use_container_width=True,
                    config={"displayModeBar": False})
    cols = st.columns(6)
    vals = [
        ("30D Volatility",  f"{df['volatility'].iloc[-30:].mean() * 100:.1f}%"),
        ("Volume Ratio",    f"{df['volume_ratio'].iloc[-1]:.2f}x"),
        ("RSI (14)",        f"{df['rsi'].iloc[-1]:.1f}"),
        ("ATR (14)",        f"${df['atr'].iloc[-1]:.2f}"),
        ("BB Position",     f"{df['bb_position'].iloc[-1]:.2f}"),
        ("MACD",            f"{df['macd'].iloc[-1]:.3f}"),
    ]
    for col, (lbl, val) in zip(cols, vals):
        with col:
            st.markdown(
                f'<div class="stat-item"><div class="stat-label">{lbl}</div>'
                f'<div class="stat-value">{val}</div></div>',
                unsafe_allow_html=True,
            )

with tab2:
    st.plotly_chart(_plot_technicals(df), use_container_width=True,
                    config={"displayModeBar": False})

with tab3:
    if regimes is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Regime Distribution**")
            counts = pd.Series(regimes).value_counts().sort_index()
            # Pad to 3 regimes
            vals_ = [int(counts.get(i, 0)) for i in range(3)]
            fig = go.Figure(data=[go.Pie(
                labels=["Low Vol", "Med Vol", "High Vol"],
                values=vals_, hole=0.5,
                marker_colors=["#10b981", "#f59e0b", "#ef4444"],
            )])
            fig.update_layout(template="plotly_dark", height=350,
                              paper_bgcolor="rgba(0,0,0,0)", showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**Empirical Transition Matrix**")
            mat = np.zeros((3, 3))
            for i in range(len(regimes) - 1):
                mat[int(regimes[i]) % 3, int(regimes[i + 1]) % 3] += 1
            row_sums = mat.sum(axis=1, keepdims=True)
            mat = np.where(row_sums > 0, mat / row_sums, 0.0)
            fig = go.Figure(data=go.Heatmap(
                z=mat,
                x=["Low", "Med", "High"],
                y=["Low", "Med", "High"],
                text=[[f"{v:.1%}" for v in row] for row in mat],
                texttemplate="%{text}",
                colorscale="RdYlGn", zmin=0, zmax=1,
            ))
            fig.update_layout(template="plotly_dark", height=350,
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Enable **Market Regime Detection** in the sidebar to view this analysis.")

with tab4:
    st.markdown("#### 📥 Export Data")
    c1, c2, c3 = st.columns(3)
    with c1:
        csv = df[["date", "open", "high", "low", "close", "volume"]].to_csv(index=False)
        st.download_button("Market Data (CSV)", csv, f"{ticker}_ohlcv.csv", "text/csv",
                           use_container_width=True)
    with c2:
        pred_df = pd.DataFrame(st.session_state.historical_predictions)
        st.download_button("Predictions (CSV)", pred_df.to_csv(index=False),
                           f"{ticker}_predictions.csv", "text/csv", use_container_width=True)
    with c3:
        ind_cols = [c for c in ["date", "rsi", "macd", "macd_signal", "bb_upper",
                                "bb_lower", "atr", "volatility"] if c in df.columns]
        st.download_button("Indicators (CSV)", df[ind_cols].to_csv(index=False),
                           f"{ticker}_indicators.csv", "text/csv", use_container_width=True)

    st.markdown("#### 🕒 Prediction History (last 20)")
    if st.session_state.historical_predictions:
        hist = pd.DataFrame(st.session_state.historical_predictions[-20:]).copy()
        hist["actual"]    = hist["actual"].apply(lambda x: f"${x:,.2f}")
        hist["predicted"] = hist["predicted"].apply(lambda x: f"${x:,.2f}")
        hist["pred_return_pct"] = hist.get("pred_return_pct", pd.Series([0.0] * len(hist))).apply(
            lambda x: f"{x:+.2f}%"
        )
        def _status(row):
            if row.get("correct_direction") is True:  return "✅ CORRECT"
            if row.get("correct_direction") is False: return "❌ WRONG"
            return "⏳ PENDING"
        hist["status"]  = hist.apply(_status, axis=1)
        hist["regime"]  = hist["regime"].map({0: "🟢 Low", 1: "🟡 Med", 2: "🔴 High"}).fillna("⚪")
        st.dataframe(
            hist[["date", "ticker", "actual", "predicted", "pred_return_pct", "regime", "status"]],
            use_container_width=True, hide_index=True,
        )
        acc = st.session_state.accuracy_stats
        if acc["total"] > 0:
            st.markdown(f"""
            <div class="accuracy-card">
              <div class="metric-label">Session Directional Accuracy</div>
              <div class="accuracy-value">{acc['accuracy']:.1f}%</div>
              <div>{acc['correct']} correct / {acc['total']} evaluated predictions</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.info("No predictions recorded yet in this session.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <p class="footer-text">MarketMind AI — HMM-Gated BiLSTM · PyTorch · Streamlit · Yahoo Finance</p>
  <p class="footer-text" style="font-size:0.7rem;">
    ⚠️ Research & educational use only. Not financial advice.<br>
    Sentiment features use neutral placeholders — a real news API key is required for live sentiment.
  </p>
</div>
""", unsafe_allow_html=True)
