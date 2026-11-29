
import numpy as np
import pytest

from src.evaluation.diagnostics import analyze_probability_distribution


def test_probability_distribution():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.80, 0.90])

    result = analyze_probability_distribution(y_true, y_proba)

    negative = result["distributions"]["negative"]
    positive = result["distributions"]["positive"]

    assert negative["count"] == 2
    assert positive["count"] == 2

    assert np.isclose(negative["median"], 0.15)
    assert np.isclose(positive["median"], 0.85)

    assert "q999" in negative
    assert "q01" in positive
    assert "q05" in positive
    assert "q10" in positive

    assert np.isclose(positive["q01"], 0.801)
    assert np.isclose(positive["q05"], 0.805)
    assert np.isclose(positive["q10"], 0.81)

    assert np.isclose(negative["q999"], 0.1999)


def test_auc_score():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.80, 0.90])

    result = analyze_probability_distribution(y_true, y_proba)

    assert np.isclose(result["roc_auc"], 1.0)


def test_threshold_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.80, 0.90])

    result = analyze_probability_distribution(
        y_true,
        y_proba,
        thresholds=[0.50],
    )

    metrics = result["threshold_results"].iloc[0]

    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["tn"] == 2

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["fpr"] == 0.0


def test_false_positive_rate():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_proba = np.array([0.8, 0.1, 0.7, 0.2, 0.9, 0.8])

    result = analyze_probability_distribution(
        y_true,
        y_proba,
        thresholds=[0.5],
    )

    metrics = result["threshold_results"].iloc[0]

    assert metrics["fp"] == 2
    assert metrics["tn"] == 2
    assert np.isclose(metrics["fpr"], 0.5)


def test_invalid_probability():
    y_true = np.array([0, 1])
    y_proba = np.array([0.10, 1.20])

    with pytest.raises(ValueError):
        analyze_probability_distribution(y_true, y_proba)


def test_invalid_dimensions():
    y_true = np.array([0, 1])
    y_proba = np.array([0.10])

    with pytest.raises(ValueError):
        analyze_probability_distribution(y_true, y_proba)


def test_single_class():
    y_true = np.array([0, 0, 0])
    y_proba = np.array([0.10, 0.20, 0.30])

    with pytest.raises(ValueError):
        analyze_probability_distribution(y_true, y_proba)


def test_invalid_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.80, 0.90])

    with pytest.raises(ValueError):
        analyze_probability_distribution(
            y_true,
            y_proba,
            thresholds=[1.5],
        )
