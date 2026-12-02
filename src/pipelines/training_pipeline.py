import numpy as np
import pandas as pd
from src.models.hyperparameters import get_model_parameters
from src.tracking.mlflow_tracking import (
    setup_mlflow,
    start_run,
    log_parameters,
    log_metrics,
    log_model,
)

from numbers import Real

from src.models.training import (
    build_training_pipeline,
    split_features_target,
    train_model,
    get_feature_columns,
)

import tempfile

from src.tracking.mlflow_tracking import log_artifact

from src.evaluation.diagnostics import (
    analyze_probability_distribution,
)
from pathlib import Path
from src.pipelines.validation import build_loeo_folds
from src.pipelines.features_pipeline import prepare_fold_data

from src.evaluation.threshold import select_threshold
from src.evaluation.metrics import evaluate_predictions
from sklearn.metrics import (
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)


def get_positive_probabilities(model, X):
    """
    Retourne les probabilités associées à la classe positive (1).
    """

    classifier = model.named_steps["classifier"]
    classes = classifier.classes_

    positive_indices = np.where(classes == 1)[0]

    if len(positive_indices) != 1:
        raise ValueError("La classe positive 1 est introuvable.")

    return model.predict_proba(X)[:, positive_indices[0]]


def run_loeo_experiment(
    raw_df: pd.DataFrame,
    labeled_df: pd.DataFrame,
    config: dict,
    outer_event_ids: list[int] | None = None,
) -> list[dict]:
    """
    Exécute une validation imbriquée Leave-One-Event-Out.

    Pour chaque fold externe :
    - 3 validations internes ;
    - sélection du seuil sur les prédictions internes regroupées ;
    - réentraînement sur le train externe complet ;
    - évaluation sur le test externe.
    """

    if len(raw_df) != len(labeled_df):
        raise ValueError("Les datasets brut et labellisé ne sont pas alignés.")

    timestamp_col = config["data"]["timestamp_column"]

    if not np.array_equal(
        pd.to_datetime(raw_df[timestamp_col]).to_numpy(),
        pd.to_datetime(labeled_df[timestamp_col]).to_numpy(),
    ):
        raise ValueError("Les timestamps des datasets ne correspondent pas.")

    setup_mlflow(
        experiment_name=config["projet"]["name"]
    )

    outer_folds = build_loeo_folds(labeled_df, config)

    # Permet de limiter l'exécution à certains folds externes.
    if outer_event_ids is not None:
        requested_ids = set(outer_event_ids)

        available_ids = {
            fold["event_id"] for fold in outer_folds
        }

        unknown_ids = requested_ids - available_ids

        if unknown_ids:
            raise ValueError(
                f"Événements inconnus : {sorted(unknown_ids)}"
            )

        outer_folds = [
            fold for fold in outer_folds
            if fold["event_id"] in requested_ids
        ]

    results = []

    for outer_fold in outer_folds:

        outer_event_id = outer_fold["event_id"]

        model_family = config["model"]["name"]
        feature_set = config["features"].get("selected", "baseline")
        feature_columns = get_feature_columns(config)

        with start_run(
                run_name=(
                        f"LOEO-{model_family}-{feature_set}"
                        f"-fold-event-{outer_event_id}"
                ),
                tags={
                    "experiment_type": "algorithm_benchmark",
                    "validation_strategy": "LOEO",
                    "outer_event_id": str(outer_event_id),
                    "model_type": model_family,
                    "model_family": model_family,
                    "feature_set": feature_set,
                    "n_features": str(len(feature_columns)),
                },
        ):
            print(f"\n===== FOLD EXTERNE {outer_event_id} =====")

            # --------------------------------------------------
            # 1. Préparation des données d'entraînement externe
            # --------------------------------------------------

            outer_train_raw = raw_df.loc[
                outer_fold["train_mask"]
            ].reset_index(drop=True)

            outer_train_labeled = labeled_df.loc[
                outer_fold["train_mask"]
            ].reset_index(drop=True)

            # Configuration interne : exclusion de l'événement externe.
            inner_config = {
                **config,
                "target": {
                    **config["target"],
                    "events": [
                        event
                        for event in config["target"]["events"]
                        if event["event_id"] != outer_event_id
                    ],
                },
            }

            inner_folds = build_loeo_folds(
                outer_train_labeled,
                inner_config,
            )

            inner_y_true = []
            inner_y_proba = []
            inner_fold_predictions = []
            # --------------------------------------------------
            # 2. Validations internes
            # --------------------------------------------------
            inner_fold_details = []

            for inner_fold in inner_folds:
                inner_train, inner_valid = prepare_fold_data(
                    outer_train_raw,
                    outer_train_labeled,
                    inner_fold,
                    config,
                )

                X_train, y_train = split_features_target(
                    inner_train,
                    config,
                )

                X_valid, y_valid = split_features_target(
                    inner_valid,
                    config,
                )

                model = build_training_pipeline(
                    config,
                    y_train=y_train,
                )

                train_model(
                    model,
                    X_train,
                    y_train,
                )

                probabilities = get_positive_probabilities(
                    model,
                    X_valid,
                )

                inner_fold_predictions.append({
                    "event_id": inner_fold["event_id"],
                    "timestamp": inner_valid[timestamp_col].to_numpy(),
                    "y_true": y_valid.to_numpy(),
                    "y_proba": probabilities,
                })

                inner_diagnostics = analyze_probability_distribution(
                    y_true=y_valid.to_numpy(),
                    y_proba=probabilities,
                )

                positive_stats = inner_diagnostics["distributions"]["positive"]
                negative_stats = inner_diagnostics["distributions"]["negative"]

                inner_fold_details.append({
                    "event_id": inner_fold["event_id"],
                    "samples": len(y_valid),
                    "positive_samples": int(y_valid.sum()),

                    "positive_q01": positive_stats["q01"],
                    "positive_q05": positive_stats["q05"],
                    "positive_q10": positive_stats["q10"],
                    "positive_median": positive_stats["median"],
                    "positive_q95": positive_stats["q95"],
                    "positive_q99": positive_stats["q99"],

                    "negative_median": negative_stats["median"],
                    "negative_q95": negative_stats["q95"],
                    "negative_q99": negative_stats["q99"],
                    "negative_q999": negative_stats["q999"],

                    "roc_auc": inner_diagnostics["roc_auc"],
                })

                inner_y_true.append(y_valid.to_numpy())
                inner_y_proba.append(probabilities)

                print(
                    f"Validation interne événement "
                    f"{inner_fold['event_id']} terminée."
                )

            # --------------------------------------------------
            # 3. Sélection du seuil sur les prédictions internes
            # --------------------------------------------------

            y_inner = np.concatenate(inner_y_true)
            proba_inner = np.concatenate(inner_y_proba)

            threshold_result = select_threshold(
                y_inner,
                proba_inner,
                config,
            )

            selected_threshold = threshold_result["threshold"]

            print(
                f"Seuil sélectionné : {selected_threshold:.2f}"
            )

            # --------------------------------------------------
            # 3.1 Évaluation individuelle des validations internes
            # --------------------------------------------------

            for detail, prediction_data in zip(
                    inner_fold_details,
                    inner_fold_predictions,
            ):
                y_true_inner = prediction_data["y_true"]
                y_proba_inner = prediction_data["y_proba"]

                y_pred_inner = (
                        y_proba_inner >= selected_threshold
                ).astype(int)

                tn, fp, fn, tp = confusion_matrix(
                    y_true_inner,
                    y_pred_inner,
                    labels=[0, 1],
                ).ravel()

                fpr = fp / (fp + tn) if fp + tn else 0.0

                detail.update({
                    "threshold": float(selected_threshold),

                    "precision": float(precision_score(
                        y_true_inner,
                        y_pred_inner,
                        zero_division=0,
                    )),

                    "recall": float(recall_score(
                        y_true_inner,
                        y_pred_inner,
                        zero_division=0,
                    )),

                    "f2": float(fbeta_score(
                        y_true_inner,
                        y_pred_inner,
                        beta=2,
                        zero_division=0,
                    )),

                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                    "fpr": float(fpr),
                })

            # --------------------------------------------------
            # 4. Préparation du train et test externes
            # --------------------------------------------------

            outer_train, outer_test = prepare_fold_data(
                raw_df,
                labeled_df,
                outer_fold,
                config,
            )

            X_train, y_train = split_features_target(
                outer_train,
                config,
            )

            X_test, y_test = split_features_target(
                outer_test,
                config,
            )

            # --------------------------------------------------
            # 5. Réentraînement sur le train externe complet
            # --------------------------------------------------

            final_model = build_training_pipeline(
                config,
                y_train=y_train,
            )

            train_model(
                final_model,
                X_train,
                y_train,
            )

            # --------------------------------------------------
            # 6. Évaluation sur le test externe
            # --------------------------------------------------

            test_probabilities = get_positive_probabilities(
                final_model,
                X_test,
            )

            test_predictions = (
                    test_probabilities >= selected_threshold
            ).astype(int)

            metrics = evaluate_predictions(
                y_true=y_test,
                y_pred=test_predictions,
                y_proba=test_probabilities,
                beta=config["validation"]["threshold_selection"]["beta"],
            )

            # --------------------------------------------------
            # 7. Diagnostic des probabilités prédites
            # --------------------------------------------------

            diagnostics = analyze_probability_distribution(
                y_true=y_test.to_numpy(),
                y_proba=test_probabilities,
            )

            # Statistiques des distributions
            diagnostic_metrics = {}

            for class_name, statistics in diagnostics["distributions"].items():
                for metric_name, value in statistics.items():
                    if metric_name == "count":
                        continue

                    diagnostic_metrics[
                        f"diagnostic_{class_name}_{metric_name}"
                    ] = float(value)

            # Enregistrement du tableau des seuils dans MLflow
            with tempfile.TemporaryDirectory() as temp_dir:
                csv_path = (
                        Path(temp_dir)
                        / "diagnostic_only_test_threshold_sweep.csv"
                )

                diagnostics["threshold_results"].to_csv(
                    csv_path,
                    index=False,
                )

                log_artifact(csv_path)

            # Paramètres du run
            mlflow_parameters = {
                "outer_event_id": outer_event_id,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "inner_folds": len(inner_folds),
                "inner_validation_samples": len(y_inner),
                "threshold_beta": config["validation"]["threshold_selection"]["beta"],
                "model_type": config["model"]["name"],
                "model_family": config["model"]["name"].lower().replace(" ", "_"),
                "features": ",".join(feature_columns),
                "feature_set": feature_set,
                "n_features": len(feature_columns),
            }

            # Paramètres réellement utilisés par le classifieur
            model_name = config["model"]["name"]

            configured_parameters = get_model_parameters(model_name)

            classifier_parameters = (
                final_model.named_steps["classifier"].get_params(deep=False)
            )

            effective_parameters = {
                name: classifier_parameters[name]
                for name in configured_parameters
                if name in classifier_parameters
            }

            # Paramètre calculé dynamiquement pour XGBoost
            if model_name == "xgboost":
                effective_parameters["scale_pos_weight"] = (
                    classifier_parameters["scale_pos_weight"]
                )

            for name, value in effective_parameters.items():
                if isinstance(value, (dict, list, tuple)):
                    value = str(value)

                mlflow_parameters[f"model_{name}"] = value

            log_parameters(mlflow_parameters)

            # Métriques internes et externes
            mlflow_metrics = get_numeric_metrics(metrics)
            (tn, fp), (fn, tp) = metrics["confusion_matrix"]

            mlflow_metrics.update({
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
            })
            mlflow_metrics.update(diagnostic_metrics)
            mlflow_metrics["inner_f2"] = float(threshold_result["f_beta"])
            mlflow_metrics["selected_threshold"] = float(selected_threshold)

            # Métriques des validations internes
            for detail in inner_fold_details:
                event_id = detail["event_id"]

                for metric_name in [
                    "roc_auc",
                    "precision",
                    "recall",
                    "f2",
                    "fpr",
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                    "positive_q01",
                    "positive_q05",
                    "positive_q10",
                    "positive_median",
                    "positive_q95",
                    "positive_q99",
                    "negative_median",
                    "negative_q95",
                    "negative_q99",
                    "negative_q999",
                ]:
                    mlflow_metrics[
                        f"inner_event{event_id}_{metric_name}"
                    ] = float(detail[metric_name])

            frames = [
                pd.DataFrame({
                    "split": f"inner_event{p['event_id']}",
                    "timestamp": p["timestamp"],
                    "y_true": p["y_true"],
                    "y_proba": p["y_proba"],
                })
                for p in inner_fold_predictions
            ]

            frames.append(
                pd.DataFrame({
                    "split": "outer_test",
                    "timestamp": outer_test[timestamp_col].to_numpy(),
                    "y_true": y_test.to_numpy(),
                    "y_proba": test_probabilities,
                })
            )

            with tempfile.TemporaryDirectory() as temp_dir:
                predictions_path = Path(temp_dir) / "predictions.csv.gz"

                pd.concat(frames, ignore_index=True).to_csv(
                    predictions_path,
                    index=False,
                    compression="gzip",
                )

                log_artifact(predictions_path)

            log_metrics(mlflow_metrics)

            # Sauvegarde du modèle final du fold
            log_model(
                final_model,
                artifact_name="model",
            )

            fold_result = {
                "event_id": outer_event_id,
                "threshold": selected_threshold,
                "inner_f2": threshold_result["f_beta"],
                "metrics": metrics,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "inner_validation_samples": len(y_inner),
                "inner_fold_details": inner_fold_details,
            }

            results.append(fold_result)

            print(f"F2 externe : {metrics['f2']:.4f}")
            print(f"Rappel externe : {metrics['recall']:.4f}")
            print(f"Précision externe : {metrics['precision']:.4f}")

    return results

def get_numeric_metrics(metrics: dict) -> dict:
    numeric_metrics = {}

    for name, value in metrics.items():
        if isinstance(value, (bool, np.bool_)):
            continue

        if isinstance(value, (Real, np.integer, np.floating)):
            if np.isfinite(value):
                numeric_metrics[name] = float(value)

    return numeric_metrics