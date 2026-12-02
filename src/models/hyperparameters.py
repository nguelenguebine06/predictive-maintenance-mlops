
"""
Paramètres des modèles utilisés dans le benchmark.
"""

MODEL_PARAMETERS = {
    "logistic_regression": {
        "class_weight": "balanced",
        "max_iter": 2000,
        "solver": "lbfgs",
        "random_state": 42,
    },

    "random_forest": {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 2,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": 2,
},

    "hist_gradient_boosting": {
        "max_iter": 300,
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "class_weight": "balanced",
        "random_state": 42,
    },

    "xgboost": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    },

    "lightgbm": {
        "n_estimators": 300,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "class_weight": "balanced",
        "verbosity": -1,
        "random_state": 42,
        "n_jobs": -1,
    },
}


def get_model_parameters(model_name: str) -> dict:
    """
    Retourne une copie des paramètres d'un modèle.
    """
    from copy import deepcopy

    if model_name not in MODEL_PARAMETERS:
        raise ValueError(
            f"Modèle non supporté : {model_name}. "
            f"Modèles disponibles : {list(MODEL_PARAMETERS)}"
        )

    return deepcopy(MODEL_PARAMETERS[model_name])
