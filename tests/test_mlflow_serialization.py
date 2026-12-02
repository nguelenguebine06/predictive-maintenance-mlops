
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.models.training import build_training_pipeline
from src.tracking.mlflow_tracking import log_model, setup_mlflow, start_run


MODELS = [
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
]


def main():

    X, y = make_classification(
        n_samples=500,
        n_features=26,
        n_informative=10,
        weights=[0.9, 0.1],
        random_state=42,
    )

    setup_mlflow(
        experiment_name="mlflow-serialization-test"
    )

    for model_name in MODELS:

        print(f"\nTEST : {model_name}")

        config = {
            "model": {"name": model_name},
            "features": {"selected": "engineered"},
        }

        model = build_training_pipeline(config, y_train=y)
        model.fit(X, y)

        try:
            with start_run(run_name=f"serialization-{model_name}"):

                logged_model = log_model(model)

                model_uri = logged_model.model_uri

                loaded_model = mlflow.sklearn.load_model(model_uri)

                original_predictions = model.predict_proba(X[:20])
                loaded_predictions = loaded_model.predict_proba(X[:20])

                np.testing.assert_allclose(
                    original_predictions,
                    loaded_predictions,
                    rtol=1e-5,
                    atol=1e-7,
                )

            print("SUCCÈS : sauvegarde, chargement et prédictions identiques.")

        except Exception as error:
            print("ÉCHEC :", repr(error))
            raise


if __name__ == "__main__":
    main()
