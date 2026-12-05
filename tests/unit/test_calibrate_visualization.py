"""Smoke coverage for openspliceai/calibrate/visualization.py.

Plotting is verified at the "runs without error + writes a PNG" level (Agg backend), not
pixel content, per the coverage policy in tests/README.md."""
import numpy as np
import pytest
import torch

import openspliceai.calibrate.visualization as viz
from openspliceai.calibrate.temperature_scaling import ModelWithTemperature

CLASSES = ["Non-splice", "Acceptor", "Donor"]


def _probs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random((n, 3))
    return p / p.sum(axis=1, keepdims=True)


def test_plot_score_distribution(tmp_path):
    p = _probs()
    labels = np.random.default_rng(1).integers(0, 3, 60)
    viz.plot_score_distribution(p, p, labels, str(tmp_path), 1)
    assert (tmp_path / "prob_dist_acceptor.png").exists()


@pytest.mark.parametrize("index,fname", [(0, "prob_dist_neither.png"),
                                         (1, "prob_dist_acceptor.png"),
                                         (2, "prob_dist_donor.png")])
def test_score_frequency_distribution(tmp_path, index, fname):
    p = _probs()
    labels = np.random.default_rng(2).integers(0, 3, 60)
    viz.score_frequency_distribution(p, p, labels, str(tmp_path), index)
    assert (tmp_path / fname).exists()


def test_plot_calibration_curves(tmp_path):
    b = 5
    cd = [(np.linspace(0.1, 0.9, b), np.linspace(0.1, 0.9, b), np.full(b, 10)) for _ in range(3)]
    viz.plot_calibration_curves(cd, cd, CLASSES, str(tmp_path))
    assert (tmp_path / "calibration_curve.png").exists()


def test_plot_calibration_curves_scaled_curve_with_different_occupied_bins(tmp_path):
    """Regression: a temperature != 1 moves probabilities into a different set of occupied bins,
    so the scaled curve has a different length than the original one. The confidence band for
    the scaled curve must use the *scaled* counts (v0.0.8 pre-release crashed with a shape
    mismatch ValueError here)."""
    from openspliceai.calibrate.calibrate_utils import compute_calibration_curve

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 400)
    probs = np.clip(rng.beta(0.5, 3.0, 400), 0, 1)          # mass piled into the low bins
    probs_scaled = np.clip(probs ** 0.35, 0, 1)              # spread across many more bins
    orig = compute_calibration_curve(labels, probs, n_bins=30, strategy='uniform')
    scaled = compute_calibration_curve(labels, probs_scaled, n_bins=30, strategy='uniform')
    assert len(orig[2]) != len(scaled[2])                    # precondition of the regression
    viz.plot_calibration_curves([orig] * 3, [scaled] * 3, CLASSES, str(tmp_path))
    assert (tmp_path / "calibration_curve.png").exists()


def test_plot_brier_scores(tmp_path):
    viz.plot_brier_scores([0.1, 0.2, 0.3], [0.05, 0.1, 0.15], CLASSES, str(tmp_path))
    assert (tmp_path / "brier_scores.png").exists()


def test_plot_calibration_map(tmp_path, model_80nt):
    mwt = ModelWithTemperature(model_80nt, 3)
    viz.plot_calibration_map(mwt, torch.device("cpu"), str(tmp_path))
    assert (tmp_path / "calibration_map.png").exists()
