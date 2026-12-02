
from pathlib import Path
import mlflow

from mlflow import MlflowClient


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SOURCE_DB = ROOT / "notebooks" / "mlflow.db"
TARGET_DB = ROOT / "mlflow.db"

SOURCE_ARTIFACTS = ROOT / "notebooks" / "mlflow_artifacts"

BACKUP_DIR = ROOT / "backup_mlflow"

SOURCE_BACKUP = BACKUP_DIR / "mlflow_notebooks_backup.db"
TARGET_BACKUP = BACKUP_DIR / "mlflow_root_backup.db"

SOURCE_ARTIFACTS_BACKUP = (
    BACKUP_DIR / "mlflow_artifacts_notebooks"
)

TARGET_ARTIFACTS_BACKUP = (
    BACKUP_DIR / "mlflow_artifacts_root"
)

SOURCE_URI = f"sqlite:///{SOURCE_DB.as_posix()}"
TARGET_URI = f"sqlite:///{TARGET_DB.as_posix()}"

SOURCE_EXPERIMENT_NAME = "predictive-maintenance-mlops"
TARGET_EXPERIMENT_NAME = "feature-ablation"

EXPECTED_RUNS = 16

REQUIRED_ARTIFACTS = {
    "predictions.csv.gz",
    "diagnostic_only_test_threshold_sweep.csv",
}


# ============================================================
# 2. GENERAL FUNCTIONS
# ============================================================

def validate_environment():

    required_paths = [
        SOURCE_DB,
        TARGET_DB,
        SOURCE_ARTIFACTS,
        SOURCE_BACKUP,
        TARGET_BACKUP,
        SOURCE_ARTIFACTS_BACKUP,
        TARGET_ARTIFACTS_BACKUP,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Élément nécessaire introuvable : {path}"
            )


def get_artifact_files(client, run_id):

    files = set()

    def explore(path=""):

        for artifact in client.list_artifacts(run_id, path):

            if artifact.is_dir:
                explore(artifact.path)
            else:
                files.add(artifact.path)

    explore()

    return files


def validate_source_run(run, source_client):

    if run.info.status != "FINISHED":
        raise RuntimeError(
            f"Run source non terminé : {run.info.run_name}"
        )

    artifact_dir = (
        SOURCE_ARTIFACTS
        / run.info.run_id
        / "artifacts"
    )

    if not artifact_dir.is_dir():
        raise FileNotFoundError(artifact_dir)

    found_files = {
        path.name
        for path in artifact_dir.iterdir()
        if path.is_file()
    }

    missing = REQUIRED_ARTIFACTS - found_files

    if missing:
        raise RuntimeError(
            f"Artefacts manquants pour {run.info.run_name}: {missing}"
        )

    source_files = get_artifact_files(
        source_client,
        run.info.run_id
    )

    if not REQUIRED_ARTIFACTS.issubset(source_files):
        raise RuntimeError(
            f"Artefacts non accessibles dans MLflow : "
            f"{run.info.run_name}"
        )


# ============================================================
# 3. INITIALISATION DES DEUX BASES
# ============================================================

print("=" * 65)
print("MIGRATION MLFLOW")
print("=" * 65)

validate_environment()

source_client = MlflowClient(
    tracking_uri=SOURCE_URI
)

target_client = MlflowClient(
    tracking_uri=TARGET_URI
)

print("\nBases source et cible accessibles.")


# ============================================================
# 4. RECUPERATION DES RUNS SOURCES
# ============================================================

source_experiment = source_client.get_experiment_by_name(
    SOURCE_EXPERIMENT_NAME
)

if source_experiment is None:
    raise RuntimeError(
        "Expérience source introuvable."
    )

source_runs = source_client.search_runs(
    experiment_ids=[source_experiment.experiment_id],
    max_results=1000
)

source_runs = [
    run for run in source_runs
    if run.data.tags.get("experiment_type") == "feature_ablation"
]

if len(source_runs) != EXPECTED_RUNS:
    raise RuntimeError(
        f"{EXPECTED_RUNS} runs attendus, "
        f"{len(source_runs)} trouvés."
    )

print(f"\nRuns sources identifiés : {len(source_runs)}")

# Vérifier tous les runs avant de commencer le transfert.
for run in source_runs:
    validate_source_run(run, source_client)

print("Vérification des 16 runs sources : OK")


# ============================================================
# 5. PREPARATION DE L'EXPERIENCE CIBLE
# ============================================================

target_experiment = target_client.get_experiment_by_name(
    TARGET_EXPERIMENT_NAME
)

if target_experiment is None:

    target_experiment_id = target_client.create_experiment(
        TARGET_EXPERIMENT_NAME
    )

    print(
        f"\nExpérience créée : {TARGET_EXPERIMENT_NAME}"
    )

else:

    target_experiment_id = target_experiment.experiment_id

    print(
        f"\nExpérience existante : {TARGET_EXPERIMENT_NAME}"
    )


# ============================================================
# 6. VERIFICATION DES TRANSFERTS EXISTANTS
# ============================================================

existing_runs = target_client.search_runs(
    experiment_ids=[target_experiment_id],
    max_results=1000
)

existing_by_source_id = {
    run.data.tags.get("source_run_id"): run
    for run in existing_runs
    if run.data.tags.get("source_run_id")
}

for source_id, existing_run in existing_by_source_id.items():

    if existing_run.info.status == "FINISHED":

        print(
            f"Déjà transféré : "
            f"{existing_run.info.run_name}"
        )

    elif (
        existing_run.info.status == "FAILED"
        and existing_run.data.tags.get("migration_source")
        == "notebooks/mlflow.db"
    ):

        print(
            f"Suppression logique du transfert incomplet : "
            f"{existing_run.info.run_name}"
        )

        target_client.delete_run(
            existing_run.info.run_id
        )

    else:

        raise RuntimeError(
            f"Run cible déjà présent avec un statut "
            f"inattendu : {existing_run.info.run_name}"
        )


# Recalculer les identifiants déjà transférés.
existing_runs = target_client.search_runs(
    experiment_ids=[target_experiment_id],
    max_results=1000
)

transferred_source_ids = {
    run.data.tags.get("source_run_id")
    for run in existing_runs
    if (
        run.data.tags.get("source_run_id")
        and run.info.status == "FINISHED"
    )
}

pending_runs = [
    run for run in source_runs
    if run.info.run_id not in transferred_source_ids
]

print(f"\nRuns à transférer : {len(pending_runs)}")


# ============================================================
# 7. TRANSFERT DES RUNS
# ============================================================

for index, source_run in enumerate(pending_runs, start=1):

    source_id = source_run.info.run_id
    run_name = source_run.info.run_name

    print("\n" + "-" * 60)
    print(f"[{index}/{len(pending_runs)}] {run_name}")

    source_artifact_dir = (
        SOURCE_ARTIFACTS
        / source_id
        / "artifacts"
    )

    # Création du run dans la base cible.
    new_run = target_client.create_run(
        experiment_id=target_experiment_id,
        tags={
            "mlflow.runName": run_name,
        }
    )

    new_id = new_run.info.run_id

    try:

        # ----------------------------------------------------
        # PARAMETRES
        # ----------------------------------------------------

        for key, value in source_run.data.params.items():

            target_client.log_param(
                new_id,
                key,
                value
            )

        # ----------------------------------------------------
        # HISTORIQUE COMPLET DES METRIQUES
        # ----------------------------------------------------

        for key, value in source_run.data.metrics.items():

            history = source_client.get_metric_history(
                source_id,
                key
            )

            if history:

                for metric in history:

                    target_client.log_metric(
                        new_id,
                        key,
                        metric.value,
                        timestamp=metric.timestamp,
                        step=metric.step
                    )

            else:

                target_client.log_metric(
                    new_id,
                    key,
                    value
                )

        # ----------------------------------------------------
        # TAGS
        # ----------------------------------------------------

        for key, value in source_run.data.tags.items():

            if key in {
                "mlflow.runName",
                "mlflow.lifecycleStage",
            }:
                continue

            target_client.set_tag(
                new_id,
                key,
                value
            )

        target_client.set_tag(
            new_id,
            "source_run_id",
            source_id
        )

        target_client.set_tag(
            new_id,
            "migration_source",
            "notebooks/mlflow.db"
        )

        # ----------------------------------------------------
        # ARTEFACTS
        # ----------------------------------------------------

        target_client.log_artifacts(
            new_id,
            str(source_artifact_dir)
        )

        # ----------------------------------------------------
        # VERIFICATION DES PARAMETRES
        # ----------------------------------------------------

        migrated_run = target_client.get_run(new_id)

        if migrated_run.data.params != source_run.data.params:

            raise RuntimeError(
                f"Paramètres différents pour {run_name}"
            )

        # ----------------------------------------------------
        # VERIFICATION DES METRIQUES
        # ----------------------------------------------------

        for key, value in source_run.data.metrics.items():

            migrated_value = migrated_run.data.metrics.get(key)

            if migrated_value != value:

                raise RuntimeError(
                    f"Métrique différente : {key}, {run_name}"
                )

        # ----------------------------------------------------
        # VERIFICATION DES TAGS
        # ----------------------------------------------------

        for key, value in source_run.data.tags.items():

            if key in {
                "mlflow.runName",
                "mlflow.lifecycleStage",
            }:
                continue

            if migrated_run.data.tags.get(key) != value:

                raise RuntimeError(
                    f"Tag différent : {key}, {run_name}"
                )

        # ----------------------------------------------------
        # VERIFICATION DES ARTEFACTS
        # ----------------------------------------------------

        migrated_files = get_artifact_files(
            target_client,
            new_id
        )

        if not REQUIRED_ARTIFACTS.issubset(migrated_files):

            raise RuntimeError(
                f"Artefacts manquants après transfert : {run_name}"
            )

        # ----------------------------------------------------
        # FIN DU RUN
        # ----------------------------------------------------

        target_client.set_terminated(
            new_id,
            status="FINISHED"
        )

        print(f"Transfert réussi : {new_id}")

    except Exception:

        target_client.set_terminated(
            new_id,
            status="FAILED"
        )

        print(f"ÉCHEC DU TRANSFERT : {run_name}")

        raise


# ============================================================
# 8. VERIFICATION FINALE
# ============================================================

print("\n" + "=" * 65)
print("VERIFICATION FINALE")
print("=" * 65)

final_runs = target_client.search_runs(
    experiment_ids=[target_experiment_id],
    max_results=1000
)

successful_runs = [
    run for run in final_runs
    if (
        run.data.tags.get("source_run_id")
        and run.info.status == "FINISHED"
    )
]

failed_runs = [
    run for run in final_runs
    if run.data.tags.get("migration_source")
    == "notebooks/mlflow.db"
    and run.info.status == "FAILED"
]

if len(successful_runs) != EXPECTED_RUNS:

    raise RuntimeError(
        f"Migration incomplète : "
        f"{len(successful_runs)}/{EXPECTED_RUNS}"
    )

total_artifacts = 0

for run in successful_runs:

    files = get_artifact_files(
        target_client,
        run.info.run_id
    )

    if not REQUIRED_ARTIFACTS.issubset(files):

        raise RuntimeError(
            f"Artefacts incomplets : {run.info.run_name}"
        )

    total_artifacts += len(files)

print("Runs sources attendus :", EXPECTED_RUNS)
print("Runs transférés :", len(successful_runs))
print("Artefacts vérifiés :", total_artifacts)
print("Runs en échec :", len(failed_runs))

print("\nMIGRATION TERMINEE AVEC SUCCES")

print(
    "Base cible :",
    TARGET_DB
)

print(
    "Expérience cible :",
    TARGET_EXPERIMENT_NAME
)
