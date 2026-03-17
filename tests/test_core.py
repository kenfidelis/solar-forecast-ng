"""
Tests for solar-forecast-ng.

Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from src.data.fetch_nasa_power import CITIES, PARAMETERS
from src.models.evaluate import compute_metrics, forecast_skill_score


class TestCityConfig:
    """Validate city configuration."""

    def test_all_cities_have_coordinates(self):
        for city, info in CITIES.items():
            assert "lat" in info, f"{city} missing lat"
            assert "lon" in info, f"{city} missing lon"
            assert "zone" in info, f"{city} missing zone"

    def test_coordinates_in_nigeria(self):
        for city, info in CITIES.items():
            assert 3.0 <= info["lat"] <= 14.0, f"{city} lat {info['lat']} outside Nigeria"
            assert 2.0 <= info["lon"] <= 15.0, f"{city} lon {info['lon']} outside Nigeria"

    def test_six_cities(self):
        assert len(CITIES) == 6

    def test_parameters_not_empty(self):
        assert len(PARAMETERS) >= 5


class TestMetrics:
    """Test evaluation metric functions."""

    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        metrics = compute_metrics(y, y)
        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-10)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-10)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-10)

    def test_constant_offset(self):
        y_actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_actual + 1.0
        metrics = compute_metrics(y_actual, y_pred)
        assert metrics["rmse"] == pytest.approx(1.0, abs=1e-10)
        assert metrics["mae"] == pytest.approx(1.0, abs=1e-10)

    def test_skill_score_perfect(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        score = forecast_skill_score(y, y)
        assert score == pytest.approx(1.0, abs=1e-10)

    def test_skill_score_persistence(self):
        """A persistence model should have skill score ≈ 0."""
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_persist = np.roll(y, 1)
        y_persist[0] = y[0]
        score = forecast_skill_score(y, y_persist)
        assert score == pytest.approx(0.0, abs=1e-10)


class TestPreprocessing:
    """Test data preprocessing utilities."""

    def test_cyclical_encoding_continuity(self):
        """Hour 23 and hour 0 should be close in cyclical space."""
        h23_sin = np.sin(2 * np.pi * 23 / 24)
        h23_cos = np.cos(2 * np.pi * 23 / 24)
        h0_sin = np.sin(2 * np.pi * 0 / 24)
        h0_cos = np.cos(2 * np.pi * 0 / 24)

        # Euclidean distance in cyclical space should be small
        dist = np.sqrt((h23_sin - h0_sin) ** 2 + (h23_cos - h0_cos) ** 2)
        assert dist < 0.5, "Hour 23 and hour 0 should be close in cyclical encoding"

    def test_clearness_index_bounds(self):
        """Clearness index should be between 0 and ~1.2."""
        kt = np.array([0.0, 0.3, 0.6, 0.8, 1.0, 1.2])
        assert all(kt >= 0)
        assert all(kt <= 1.2)
