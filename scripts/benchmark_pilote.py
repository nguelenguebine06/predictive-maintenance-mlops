
import gc
import time
import copy
import numpy as np
import pandas as pd
import psutil
from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    fbeta_score,
)

from src.data.ingestion import load_config, load_dataset
from src.pipelines.validation import build_loeo_folds
from src.pipelines.features_pipeline import prepare_fold_data
from src.models.training import (
    split_features_target,
    build_training_pipeline,
    train_model,
    get_feature_columns,
)

# --------------------------------------------------
# 1. Chargement
# --------------------------------------------------

process = psutil.Process()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

config = load_config(CONFIG_PATH)
config = copy.deepcopy(config)
config["features"]["selected"] = "engineered"

raw_df = load_dataset(CONFIG_PATH)

labeled_df = load_dataset(
    CONFIG_PATH,
    directory_key="processed_path",
    filename_key="processed_dataset_name",
)
# --------------------------------------------------
# 2. Sélection du fold externe et interne
# --------------------------------------------------

outer_folds = build_loeo_folds(labeled_df, config)
outer_fold = outer_folds[0]

outer_train_raw = raw_df.loc[
    outer_fold["train_mask"]
].reset_index(drop=True)

outer_train_labeled = labeled_df.loc[
    outer_fold["train_mask"]
].reset_index(drop=True)

inner_config = copy.deepcopy(config)
inner_config["target"]["events"] = [
    event
    for event in config["target"]["events"]
    if event["event_id"] != outer_fold["event_id"]
]

inner_folds = build_loeo_folds(
    outer_train_labeled,
    inner_config,
)

inner_fold = inner_folds[0]

# --------------------------------------------------
# 3. Préparation commune des données
# --------------------------------------------------

train_df, valid_df = prepare_fold_data(
    outer_train_raw,
    outer_train_labeled,
    inner_fold,
    config,
)

X_train, y_train = split_features_target(train_df, config)
X_valid, y_valid = split_features_target(valid_df, config)

assert len(get_feature_columns(config)) == 26
assert list(X_train.columns) == list(X_valid.columns)

print("Événement externe :", outer_fold["event_id"])
print("Événement interne :", inner_fold["event_id"])
print("Variables :", X_train.shape[1])
print("Train :", X_train.shape)
print("Validation :", X_valid.shape)

# Libération des données intermédiaires
del raw_df, labeled_df
del outer_train_raw, outer_train_labeled
del train_df, valid_df
gc.collect()

# --------------------------------------------------
# 4. Benchmark des cinq modèles
# --------------------------------------------------

model_names = [
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
]

results = []

for model_name in model_names:

    print(f"\n===== {model_name.upper()} =====")

    model_config = copy.deepcopy(config)
    model_config["model"]["name"] = model_name

    memory_before = process.memory_info().rss / (1024 ** 3)

    start_train = time.perf_counter()

    model = build_training_pipeline(
        model_config,
        y_train=y_train,
    )

    train_model(model, X_train, y_train)

    training_time = time.perf_counter() - start_train

    start_predict = time.perf_counter()

    probabilities = model.predict_proba(X_valid)[:, 1]

    prediction_time = time.perf_counter() - start_predict

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    predictions = (probabilities >= 0.5).astype(int)

    ap = average_precision_score(y_valid, probabilities)
    roc_auc = roc_auc_score(y_valid, probabilities)

    precision = precision_score(
        y_valid, predictions, zero_division=0
    )

    recall = recall_score(
        y_valid, predictions, zero_division=0
    )

    f2 = fbeta_score(
        y_valid, predictions, beta=2, zero_division=0
    )

    memory_after = process.memory_info().rss / (1024 ** 3)

    result = {
        "model": model_name,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "memory_before_GB": memory_before,
        "memory_after_GB": memory_after,
        "average_precision": ap,
        "roc_auc": roc_auc,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f2_at_0.5": f2,
    }

    results.append(result)

    print(f"Temps entraînement : {training_time:.2f} s")
    print(f"Temps prédiction : {prediction_time:.2f} s")
    print(f"AP : {ap:.4f}")
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"Précision à 0.5 : {precision:.4f}")
    print(f"Rappel à 0.5 : {recall:.4f}")
    print(f"F2 à 0.5 : {f2:.4f}")
    print(f"Mémoire avant : {memory_before:.2f} Go")
    print(f"Mémoire après : {memory_after:.2f} Go")

    del model, probabilities, predictions
    gc.collect()

# --------------------------------------------------
# 5. Tableau comparatif
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = PROJECT_ROOT / "reports" / "metrics" / "benchmark_pilote.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\n===== RÉSULTATS DU BENCHMARK PILOTE =====")
print(results_df.to_string(index=False))
print("\nRésultats sauvegardés dans reports/metrics/")
