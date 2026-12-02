
import pandas as pd
from src.models.model_factory import build_model_pipeline
from sklearn.pipeline import Pipeline



def get_feature_columns(config):
    feature_config = config["features"]

    selected = feature_config.get("selected", "baseline")

    baseline = list(feature_config["baseline"])
    feature_sets = feature_config.get("feature_sets", {})

    if selected == "baseline":
        return baseline

    if selected == "engineered":
        engineered = list(feature_config.get("engineered", []))
        return baseline + engineered

    if selected in (
        "rolling_1min",
        "rolling_5min",
        "differences_interactions",
    ):
        if selected not in feature_sets:
            raise ValueError(
                f"Configuration de variables absente : {selected}"
            )

        return baseline + list(feature_sets[selected])

    raise ValueError(
        f"Configuration de variables inconnue : {selected}"
    )



def build_training_pipeline(
    config: dict,
    y_train=None,
) -> Pipeline:
    """
    Construit le pipeline du modèle sélectionné dans config.yaml.
    """

    model_config = config["model"]

    # Validation du prétraitement
    preprocessing_config = model_config.get("preprocessing", {})
    scaling = preprocessing_config.get("scaling", "standard")

    if scaling != "standard":
        raise ValueError(
            f"Scaling non supporté : {scaling}. "
            "Seul le scaling 'standard' est accepté."
        )

    configured_name = model_config["name"]

    # Normalisation des noms de modèles
    model_aliases = {
        "logisticregression": "logistic_regression",
        "logistic_regression": "logistic_regression",
        "randomforest": "random_forest",
        "randomforestclassifier": "random_forest",
        "random_forest": "random_forest",
        "histgradientboosting": "hist_gradient_boosting",
        "histgradientboostingclassifier": "hist_gradient_boosting",
        "hist_gradient_boosting": "hist_gradient_boosting",
        "xgbclassifier": "xgboost",
        "xgboost": "xgboost",
        "lgbmclassifier": "lightgbm",
        "lightgbm": "lightgbm",
    }

    normalized_name = (
        configured_name.lower()
        .replace(" ", "")
        .replace("-", "")
    )

    if normalized_name not in model_aliases:
        raise ValueError(
            f"Modèle inconnu dans config.yaml : {configured_name}"
        )

    model_name = model_aliases[normalized_name]

    return build_model_pipeline(
        model_name=model_name,
        y_train=y_train,
    )



def split_features_target(
    df: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Sépare les variables explicatives X et la cible y.
    """

    data_config = config["data"]
    target_column = data_config["target_column"]

    feature_columns = get_feature_columns(config)

    required_columns = [
        *feature_columns,
        target_column,
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing_columns)}"
        )

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    if y.isna().any():
        raise ValueError("La cible contient des valeurs manquantes.")

    if not y.isin([0, 1]).all():
        raise ValueError("La cible doit contenir uniquement 0 et 1.")

    if y.nunique() != 2:
        raise ValueError("La cible doit contenir les deux classes.")

    return X, y


def train_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """
    Entraîne le pipeline sur les données d'apprentissage.
    """

    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train ne sont pas alignés.")

    if X_train.empty:
        raise ValueError("Le jeu d'entraînement est vide.")

    if X_train.isna().all(axis=None):
        raise ValueError("Toutes les variables sont manquantes.")

    if y_train.nunique() != 2:
        raise ValueError("Les deux classes sont nécessaires.")

    has_imputer = "imputer" in pipeline.named_steps

    if X_train.isna().any().any() and not has_imputer:
        raise ValueError(
            "Missing values detected without an imputer in the pipeline."
        )

    pipeline.fit(X_train, y_train)

    return pipeline
