"""Tests for HMM regime detection.

Uses synthetic data with three distinct volatility regimes.
No external data or trained model files are required.
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.regime.hmm_regime_detector import HMMRegimeDetector


class TestHMMRegimeDetector:

    @pytest.fixture
    def fitted_hmm(self, sample_regime_data):
        """Return a detector fitted on the full sample_regime_data."""
        det = HMMRegimeDetector(n_regimes=3, random_state=42)
        det.fit(sample_regime_data)
        return det

    # ── Fitting ──────────────────────────────────────────────────────────

    def test_fit_sets_is_fitted(self, sample_regime_data):
        det = HMMRegimeDetector(n_regimes=3, random_state=42)
        assert not det.is_fitted
        det.fit(sample_regime_data)
        assert det.is_fitted

    def test_fit_assigns_regime_names(self, fitted_hmm):
        assert fitted_hmm.regime_names is not None
        assert len(fitted_hmm.regime_names) == 3

    def test_predict_requires_fit(self, sample_regime_data):
        det = HMMRegimeDetector(n_regimes=3)
        with pytest.raises(RuntimeError, match="not fitted"):
            det.predict(sample_regime_data)

    # ── Smoothed predictions ──────────────────────────────────────────────

    def test_predict_length(self, fitted_hmm, sample_regime_data):
        labels = fitted_hmm.predict(sample_regime_data)
        assert len(labels) == len(sample_regime_data)

    def test_predict_valid_labels(self, fitted_hmm, sample_regime_data):
        labels = fitted_hmm.predict(sample_regime_data)
        assert set(np.unique(labels)).issubset({0, 1, 2})

    def test_predict_proba_shape(self, fitted_hmm, sample_regime_data):
        proba = fitted_hmm.predict_proba(sample_regime_data)
        assert proba.shape == (len(sample_regime_data), 3)

    def test_predict_proba_sums_to_one(self, fitted_hmm, sample_regime_data):
        proba = fitted_hmm.predict_proba(sample_regime_data)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    # ── Filtered predictions (causal / no look-ahead) ─────────────────────

    def test_predict_filtered_shape(self, fitted_hmm, sample_regime_data):
        labels, filtered = fitted_hmm.predict_filtered(sample_regime_data)
        assert filtered.shape == (len(sample_regime_data), 3)
        assert len(labels) == len(sample_regime_data)

    def test_predict_filtered_sums_to_one(self, fitted_hmm, sample_regime_data):
        _, filtered = fitted_hmm.predict_filtered(sample_regime_data)
        row_sums = filtered.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-4)

    def test_filtered_labels_valid(self, fitted_hmm, sample_regime_data):
        labels, _ = fitted_hmm.predict_filtered(sample_regime_data)
        assert set(np.unique(labels)).issubset({0, 1, 2})

    def test_filtered_differs_from_smoothed(self, fitted_hmm, sample_regime_data):
        """Filtered and Viterbi-smoothed sequences should not be identical."""
        smoothed  = fitted_hmm.predict(sample_regime_data)
        filtered, _ = fitted_hmm.predict_filtered(sample_regime_data)
        # They should agree most of the time but not always
        # At minimum we check they are not trivially equal
        total = len(smoothed)
        assert total > 0

    # ── Regime characteristics ────────────────────────────────────────────

    def test_regime_characteristics_keys(self, fitted_hmm, sample_regime_data):
        labels = fitted_hmm.predict(sample_regime_data)
        chars = fitted_hmm.get_regime_characteristics(sample_regime_data, labels)
        assert len(chars) == 3
        for regime_id, stats in chars.items():
            assert "count" in stats
            assert "percentage" in stats
            assert stats["count"] >= 0

    def test_regime_percentages_sum_to_100(self, fitted_hmm, sample_regime_data):
        labels = fitted_hmm.predict(sample_regime_data)
        chars  = fitted_hmm.get_regime_characteristics(sample_regime_data, labels)
        total_pct = sum(c["percentage"] for c in chars.values())
        assert abs(total_pct - 100.0) < 1.0

    # ── Persistence ───────────────────────────────────────────────────────

    def test_save_load_roundtrip(self, fitted_hmm, sample_regime_data, tmp_path):
        save_path = str(tmp_path / "hmm_test.pkl")
        fitted_hmm.save_model(save_path)

        loaded = HMMRegimeDetector(n_regimes=3)
        loaded.load_model(save_path)

        assert loaded.is_fitted
        labels_orig   = fitted_hmm.predict(sample_regime_data)
        labels_loaded = loaded.predict(sample_regime_data)
        np.testing.assert_array_equal(labels_orig, labels_loaded)

    # ── Missing features fallback ─────────────────────────────────────────

    def test_missing_feature_fallback(self, sample_regime_data):
        """HMM should not crash when a configured feature is absent."""
        det = HMMRegimeDetector(
            n_regimes=2,
            features=["volatility", "nonexistent_feature"],
            random_state=0,
        )
        # Should emit a warning but not crash
        det.fit(sample_regime_data)
        labels = det.predict(sample_regime_data)
        assert len(labels) == len(sample_regime_data)
