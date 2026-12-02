
"""
Construction des pipelines de classification.
"""

import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.models.hyperparameters import get_model_parameters


def build_model_pipeline(
    model_name: str,
    y_train=None,
) -> Pipeline:
    """
    Construit un pipeline adapté à l'algorithme choisi.

    XGBoost :
        scale_pos_weight est calculé sur y_train uniquement.
    """

    parameters = get_model_parameters(model_name)

    classifiers = {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "hist_gradient_boosting": HistGradientBoostingClassifier,
        "xgboost": XGBClassifier,
        "lightgbm": LGBMClassifier,
    }

    if model_name not in classifiers:
        raise ValueError(f"Modèle non supporté : {model_name}")

    if model_name == "xgboost":
        if y_train is None:
            raise ValueError(
                "y_train est obligatoire pour calculer scale_pos_weight."
            )

        y = np.asarray(y_train)

        if not np.isin(y, [0, 1]).all():
            raise ValueError("y_train doit contenir uniquement 0 et 1.")

        n_positive = np.sum(y == 1)
        n_negative = np.sum(y == 0)

        if n_positive == 0 or n_negative == 0:
            raise ValueError(
                "Les deux classes sont nécessaires pour XGBoost."
            )

        parameters["scale_pos_weight"] = (
            n_negative / n_positive
        )

    classifier = classifiers[model_name](**parameters)

    steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if model_name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))

    steps.append(("classifier", classifier))

    return Pipeline(steps=steps)
