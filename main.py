
import sys
from copy import deepcopy

from src.data.ingestion import load_config, load_dataset
from src.pipelines.training_pipeline import run_loeo_experiment
from src.models.training import get_feature_columns


MODELS_TO_TRAIN = [
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
]


def main():

    print("=" * 70)
    print("PREDICTIVE MAINTENANCE - MLOPS")
    print("BENCHMARK DES 4 MODELES RESTANTS")
    print("=" * 70)

    print("\nENVIRONNEMENT")
    print("Version Python :", sys.version)
    print("Interpréteur :", sys.executable)

    config_path = "config.yaml"

    print("\nCHARGEMENT DE LA CONFIGURATION")

    base_config = load_config(config_path)

    print("Projet :", base_config["projet"]["name"])
    print("Stratégie :", base_config["validation"]["strategy"])

    print("\nCHARGEMENT DES DONNÉES BRUTES")

    raw_df = load_dataset(
        config_path=config_path,
        directory_key="raw_path",
        filename_key="dataset_name",
    )

    print("Dimensions :", raw_df.shape)

    print("\nCHARGEMENT DES DONNÉES LABELLISÉES")

    labeled_df = load_dataset(
        config_path=config_path,
        directory_key="processed_path",
        filename_key="processed_dataset_name",
    )

    print("Dimensions :", labeled_df.shape)

    if len(raw_df) != len(labeled_df):
        raise ValueError(
            "Les datasets brut et labellisé ne sont pas alignés."
        )

    print("\nVÉRIFICATION DES DONNÉES")
    print("Nombre de lignes cohérent :", len(raw_df))

    all_results = {}
    failed_models = []

    feature_set = base_config["features"].get("selected", "baseline")

    print("\nJEU DE VARIABLES :", feature_set)
    print("Nombre de variables :", len(get_feature_columns(base_config)))

    print("\nMODÈLES À ENTRAÎNER")

    for model_name in MODELS_TO_TRAIN:
        print("-", model_name)

    # --------------------------------------------------
    # CAMPAGNE DE BENCHMARK
    # --------------------------------------------------

    for model_name in MODELS_TO_TRAIN:

        print("\n" + "=" * 70)
        print(f"DEBUT DU BENCHMARK : {model_name.upper()}")
        print("=" * 70)

        # Copie indépendante pour chaque modèle
        model_config = deepcopy(base_config)
        model_config["model"]["name"] = model_name

        try:

            results = run_loeo_experiment(
                raw_df=raw_df,
                labeled_df=labeled_df,
                config=model_config,
                outer_event_ids=[1, 2, 3, 4],
            )

            all_results[model_name] = results

            print("\nRÉSULTATS :", model_name.upper())

            for result in results:

                print(f"\nÉvénement testé : {result['event_id']}")
                print(f"Seuil sélectionné : {result['threshold']:.4f}")
                print(f"F2 interne : {result['inner_f2']:.4f}")
                print(f"Échantillons train : {result['train_samples']}")
                print(f"Échantillons test : {result['test_samples']}")

                print("\nMétriques externes :")

                for metric, value in result["metrics"].items():

                    if isinstance(value, (int, float)):
                        print(f"{metric} : {value:.4f}")
                    else:
                        print(f"{metric} : {value}")

            print(f"\nBENCHMARK TERMINÉ : {model_name}")

        except Exception as error:

            failed_models.append({
                "model": model_name,
                "error": str(error),
            })

            print("\nERREUR POUR LE MODÈLE :", model_name)
            print("Détail :", error)
            print("Passage au modèle suivant.")

    # --------------------------------------------------
    # BILAN FINAL
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("BILAN FINAL DE LA CAMPAGNE")
    print("=" * 70)

    print("\nMODÈLES TERMINÉS")

    for model_name, results in all_results.items():
        print(f"{model_name} : {len(results)}/4 folds terminés")

    print("\nMODÈLES EN ÉCHEC")

    if failed_models:
        for failure in failed_models:
            print(f"{failure['model']} : {failure['error']}")
    else:
        print("Aucun échec détecté.")

    print("\nConsulte MLflow pour retrouver les runs, métriques et modèles.")
    print("Campagne terminée.")


if __name__ == "__main__":
    main()
