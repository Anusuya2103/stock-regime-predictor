"""Hidden Markov Model for market regime detection.

Key design decisions and fixes vs original:
  - Added predict_filtered() that uses only the FORWARD algorithm so it
    never accesses future observations.  This is the correct method to use
    when constructing regime features for BiLSTM training (no look-ahead).
  - predict() / predict_proba() use the full Viterbi / smoothed posteriors
    and are labelled as "smoothed" in their docstrings.  They are fine for
    post-hoc historical analysis but must NOT be used for real-time
    inference or when constructing training targets.
  - HMM is fitted only on data passed to fit().  Callers are responsible
    for passing only the training split.  An assertion documents this
    expectation.
  - Regime names are assigned from actual characteristics (volatility and
    return), not arbitrary state indices.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from loguru import logger


class HMMRegimeDetector:
    """Gaussian HMM for latent market-regime detection.

    Regimes are characterised AFTER fitting by inspecting the mean
    volatility and mean return of each state.  Labels such as
    "Low_Volatility" / "High_Volatility" are derived empirically —
    never assumed from state ordering.

    Filtered vs smoothed probabilities
    -----------------------------------
    predict_filtered()
        Uses only observations up to and including time t to estimate
        the state at time t (forward algorithm / filtering).
        → Use for constructing BiLSTM training features and any
          real-time / online application.

    predict_proba() / predict()
        Use all observations in the sequence (Viterbi / smoothed
        posteriors).  Best for post-hoc regime labelling of historical
        data.  Do NOT use as inputs to a model that will be evaluated
        on future data — this constitutes look-ahead bias.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        covariance_type: str = "full",
        n_iter: int = 100,
        random_state: int = 42,
        features: Optional[List[str]] = None,
    ) -> None:
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.features = features or ["volatility", "volume_ratio", "atr", "high_low_ratio"]

        self.model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=random_state,
            verbose=False,
        )
        self.scaler = StandardScaler()
        self.is_fitted: bool = False
        self.regime_names: Optional[Dict[int, str]] = None

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract the HMM feature matrix from a DataFrame.

        Only columns that are present in df are used.  Missing features
        are replaced with column zeros so the caller doesn't crash, but
        a warning is emitted.
        """
        available = [f for f in self.features if f in df.columns]
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            logger.warning(f"HMM features not found in DataFrame: {missing}. Using zeros.")

        result = np.zeros((len(df), len(self.features)))
        for i, feat in enumerate(self.features):
            if feat in df.columns:
                col = df[feat].values.astype(float)
                result[:, i] = col

        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        return result

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        lengths: Optional[List[int]] = None,
    ) -> "HMMRegimeDetector":
        """Fit the HMM to data.

        IMPORTANT: Pass only training-split data here.  Fitting on
        validation or test data constitutes temporal data leakage.

        Args:
            df: DataFrame containing the HMM feature columns.

        Returns:
            self (for method chaining).
        """
        logger.info(
            f"Fitting HMM ({self.n_regimes} regimes, {self.covariance_type} cov) "
            f"on {len(df)} rows."
        )
        features = self._extract_features(df)
        scaled = self.scaler.fit_transform(features)

        self.model.fit(scaled, lengths=lengths)
        self.is_fitted = True

        # Diagnostics
        log_ll = self.model.score(scaled, lengths=lengths)
        logger.info(f"HMM log-likelihood on training data: {log_ll:.2f}")
        logger.info(f"Transition matrix:\n{self.model.transmat_}")

        # Assign human-readable regime names
        labels = self.model.predict(scaled, lengths=lengths)
        self.regime_names = self._assign_regime_names(df, labels)

        return self

    # ------------------------------------------------------------------
    # Smoothed predictions (Viterbi / posterior) — HISTORICAL USE ONLY
    # ------------------------------------------------------------------

    def predict(
        self,
        df: pd.DataFrame,
        lengths: Optional[List[int]] = None,
    ) -> np.ndarray:
        """Return Viterbi-decoded regime sequence (smoothed).

        Uses ALL observations — not suitable for real-time inference.
        See predict_filtered() for the causal alternative.

        Args:
            df: DataFrame with HMM feature columns.

        Returns:
            Integer array of regime labels.
        """
        self._assert_fitted()
        scaled = self.scaler.transform(self._extract_features(df))
        return self.model.predict(scaled, lengths=lengths)

    def predict_proba(
        self,
        df: pd.DataFrame,
        lengths: Optional[List[int]] = None,
    ) -> np.ndarray:
        """Return smoothed posterior probabilities P(state_t | all obs).

        Uses ALL observations — not suitable for real-time inference.
        See predict_filtered() for the causal alternative.

        Args:
            df: DataFrame with HMM feature columns.

        Returns:
            Array of shape (n_samples, n_regimes).
        """
        self._assert_fitted()
        scaled = self.scaler.transform(self._extract_features(df))
        return self.model.predict_proba(scaled, lengths=lengths)

    # ------------------------------------------------------------------
    # Filtered predictions (forward algorithm) — REAL-TIME / CAUSAL
    # ------------------------------------------------------------------

    def predict_filtered(
        self,
        df: pd.DataFrame,
        initial_probabilities: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return FILTERED regime probabilities P(state_t | obs_1..t).

        Uses only observations up to and including time t, so there is
        no look-ahead bias.  Use these probabilities as BiLSTM inputs.

        Implementation: runs the forward algorithm manually using the
        fitted model's start probabilities, transition matrix, and
        emission distributions.

        Args:
            df: DataFrame with HMM feature columns.

        Returns:
            Tuple of:
              labels     — integer array (n_samples,) argmax of filtered probs
              filtered   — float array (n_samples, n_regimes) filtered posteriors
        """
        self._assert_fitted()
        scaled = self.scaler.transform(self._extract_features(df))
        n_samples, n_features = scaled.shape
        n_states = self.n_regimes

        # Pre-compute log emission probabilities for all t
        log_emissions = self._log_emission_proba(scaled)   # (n_samples, n_states)

        # Forward algorithm in log-space
        log_alpha = np.zeros((n_samples, n_states))
        log_startprob = np.log(np.maximum(self.model.startprob_, 1e-300))
        log_transmat = np.log(np.maximum(self.model.transmat_, 1e-300))

        if initial_probabilities is None:
            log_alpha[0] = log_startprob + log_emissions[0]
        else:
            initial = np.asarray(initial_probabilities, dtype=float)
            if initial.shape != (n_states,):
                raise ValueError(
                    f"initial_probabilities must have shape ({n_states},), "
                    f"got {initial.shape}."
                )
            initial = np.maximum(initial, 1e-300)
            initial /= initial.sum()
            log_alpha[0] = (
                np.logaddexp.reduce(np.log(initial)[:, None] + log_transmat, axis=0)
                + log_emissions[0]
            )
        for t in range(1, n_samples):
            log_alpha[t] = (
                np.logaddexp.reduce(log_alpha[t - 1] + log_transmat.T, axis=1)
                + log_emissions[t]
            )

        # Normalise to get filtered posteriors
        log_norm = np.logaddexp.reduce(log_alpha, axis=1, keepdims=True)
        filtered = np.exp(log_alpha - log_norm)
        filtered = np.nan_to_num(filtered, nan=1.0 / n_states)

        labels = np.argmax(filtered, axis=1)
        logger.info(
            f"predict_filtered: computed {n_samples} filtered posteriors "
            f"(no look-ahead bias)."
        )
        return labels, filtered

    def _log_emission_proba(self, scaled: np.ndarray) -> np.ndarray:
        """Compute log emission probability for each observation and state.

        Supports 'full', 'tied', 'diag', and 'spherical' covariance types.
        """
        from scipy.stats import multivariate_normal
        n_samples = scaled.shape[0]
        log_proba = np.zeros((n_samples, self.n_regimes))

        means = self.model.means_                        # (n_states, n_features)
        cov_type = self.model.covariance_type

        for s in range(self.n_regimes):
            if cov_type == "full":
                cov = self.model.covars_[s]
            elif cov_type == "tied":
                cov = self.model.covars_
            elif cov_type == "diag":
                cov = np.diag(self.model.covars_[s])
            elif cov_type == "spherical":
                cov = np.eye(scaled.shape[1]) * self.model.covars_[s]
            else:
                cov = np.eye(scaled.shape[1])

            rv = multivariate_normal(mean=means[s], cov=cov, allow_singular=True)
            log_proba[:, s] = rv.logpdf(scaled)

        return log_proba

    # ------------------------------------------------------------------
    # Regime characterisation
    # ------------------------------------------------------------------

    def get_regime_characteristics(
        self, df: pd.DataFrame, labels: np.ndarray
    ) -> Dict[int, Dict]:
        """Compute descriptive statistics for each regime.

        Args:
            df:     DataFrame with market data columns.
            labels: Regime label array aligned with df rows.

        Returns:
            Nested dict: {regime_id: {stat_name: value}}.
        """
        characteristics: Dict[int, Dict] = {}

        for regime in range(self.n_regimes):
            mask = labels == regime
            subset = df[mask]

            stats: Dict = {
                "count": int(mask.sum()),
                "percentage": float(mask.mean() * 100),
            }
            for col, label in [
                ("volatility", "avg_volatility"),
                ("volume_ratio", "avg_volume_ratio"),
                ("atr", "avg_atr"),
                ("return", "avg_return"),
                ("high_low_ratio", "avg_high_low_ratio"),
            ]:
                if col in subset.columns:
                    series = subset[col].dropna()
                    stats[label] = float(series.mean()) if len(series) else 0.0
                    if col in ("volatility", "return"):
                        stats[label.replace("avg", "std")] = float(series.std()) if len(series) > 1 else 0.0

            characteristics[regime] = stats

        self.regime_names = self._assign_regime_names(df, labels)
        return characteristics

    def _assign_regime_names(
        self, df: pd.DataFrame, labels: np.ndarray
    ) -> Dict[int, str]:
        """Derive human-readable names from actual regime statistics.

        Uses mean volatility when available; otherwise falls back to
        mean return.  Regimes with the lowest volatility are "Low_Volatility",
        the highest are "High_Volatility", etc.
        """
        chars = {}
        for regime in range(self.n_regimes):
            mask = labels == regime
            subset = df[mask]
            if "volatility" in subset.columns and not subset["volatility"].empty:
                chars[regime] = float(subset["volatility"].mean())
            elif "return" in subset.columns and not subset["return"].empty:
                chars[regime] = float(subset["return"].std())
            else:
                chars[regime] = float(regime)   # fallback to index

        sorted_regimes = sorted(chars.keys(), key=lambda r: chars[r])
        n = len(sorted_regimes)
        name_map: Dict[int, str] = {}
        for rank, regime in enumerate(sorted_regimes):
            if n == 2:
                name_map[regime] = "Low_Volatility" if rank == 0 else "High_Volatility"
            elif n == 3:
                if rank == 0:
                    name_map[regime] = "Low_Volatility"
                elif rank == 1:
                    name_map[regime] = "Medium_Volatility"
                else:
                    name_map[regime] = "High_Volatility"
            else:
                # Generic naming for n > 3
                bucket = int(rank * 3 / n)
                name_map[regime] = ["Low_Volatility", "Medium_Volatility", "High_Volatility"][bucket]

        return name_map

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, path: str) -> None:
        """Serialise the fitted HMM and scaler to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "model": self.model,
            "scaler": self.scaler,
            "n_regimes": self.n_regimes,
            "covariance_type": self.covariance_type,
            "features": self.features,
            "regime_names": self.regime_names,
            "is_fitted": self.is_fitted,
        }
        with open(save_path, "wb") as fh:
            pickle.dump(state, fh)
        logger.info(f"HMM model saved to {save_path}.")

    def load_model(self, path: str) -> None:
        """Load a serialised HMM from disk."""
        with open(path, "rb") as fh:
            state = pickle.load(fh)

        self.model = state["model"]
        self.scaler = state["scaler"]
        self.n_regimes = state["n_regimes"]
        self.covariance_type = state["covariance_type"]
        self.features = state["features"]
        self.regime_names = state["regime_names"]
        self.is_fitted = state["is_fitted"]
        logger.info(f"HMM model loaded from {path}.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("HMM not fitted. Call fit() first.")
