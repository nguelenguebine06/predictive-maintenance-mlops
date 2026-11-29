
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score


def analyze_probability_distribution(
    y_true,
    y_proba,
    thresholds=None,
):
    """
    Analyse la distribution des probabilités prédites
    et les performances obtenues selon plusieurs seuils.

    Cette fonction réalise uniquement un diagnostic.
    Elle ne sélectionne aucun seuil.
    """

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    if len(y_true) != len(y_proba):
        raise ValueError("Les dimensions de y_true et y_proba diffèrent.")

    if len(y_true) == 0:
        raise ValueError("Les données sont vides.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true doit contenir uniquement 0 et 1.")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Les deux classes doivent être présentes.")

    if not np.isfinite(y_proba).all():
        raise ValueError("Les probabilités contiennent des valeurs invalides.")

    if ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError(
            "Les probabilités doivent être comprises entre 0 et 1."
        )

    if thresholds is None:
        thresholds = [
            0.01, 0.02, 0.05, 0.10, 0.15,
            0.20, 0.26, 0.30, 0.40, 0.50,
        ]

    thresholds = list(thresholds)

    if not thresholds:
        raise ValueError("La liste des seuils est vide.")

    if not np.isfinite(thresholds).all():
        raise ValueError("Les seuils contiennent des valeurs invalides.")

    if any(t < 0 or t > 1 for t in thresholds):
        raise ValueError("Les seuils doivent être compris entre 0 et 1.")

    distributions = {}

    for label, name in [(0, "negative"), (1, "positive")]:
        scores = y_proba[y_true == label]

        distributions[name] = {
            "count": int(len(scores)),
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "std": float(np.std(scores)),
            "q25": float(np.quantile(scores, 0.25)),
            "q75": float(np.quantile(scores, 0.75)),
            "q90": float(np.quantile(scores, 0.90)),
            "q95": float(np.quantile(scores, 0.95)),
            "q99": float(np.quantile(scores, 0.99)),
        }

        if label == 1:
            for quantile in [0.01, 0.05, 0.10]:
                distributions[name][f"q{int(quantile * 100):02d}"] = (
                    float(np.quantile(scores, quantile))
                )

        if label == 0:
            distributions[name]["q999"] = float(
                np.quantile(scores, 0.999)
            )

    auc = float(roc_auc_score(y_true, y_proba))

    threshold_results = []

    for threshold in thresholds:
        predictions = (y_proba >= threshold).astype(int)

        tp = int(((y_true == 1) & (predictions == 1)).sum())
        fp = int(((y_true == 0) & (predictions == 1)).sum())
        fn = int(((y_true == 1) & (predictions == 0)).sum())
        tn = int(((y_true == 0) & (predictions == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0

        threshold_results.append({
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "fpr": fpr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    return {
        "distributions": distributions,
        "roc_auc": auc,
        "threshold_results": pd.DataFrame(threshold_results),
    }
