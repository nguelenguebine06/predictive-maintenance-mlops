
import numpy as np

from src.data.ingestion import load_config, load_dataset
from src.pipelines.validation import build_loeo_folds
from src.pipelines.features_pipeline import prepare_fold_data
from src.models.training import (
    split_features_target,
    build_training_pipeline,
    train_model,
)

# 1. Chargement des données
config = load_config("../config.yaml")
raw_df = load_dataset("../config.yaml")

labeled_df = load_dataset(
    "../config.yaml",
    directory_key="processed_path",
    filename_key="processed_dataset_name",
)

# 2. Construction du premier fold externe
outer_folds = build_loeo_folds(labeled_df, config)
outer_fold = outer_folds[0]

outer_train_raw = raw_df.loc[
    outer_fold["train_mask"]
].reset_index(drop=True)

outer_train_labeled = labeled_df.loc[
    outer_fold["train_mask"]
].reset_index(drop=True)

# 3. Construction des folds internes
inner_config = {
    **config,
    "target": {
        **config["target"],
        "events": [
            event
            for event in config["target"]["events"]
            if event["event_id"] != outer_fold["event_id"]
        ],
    },
}

inner_folds = build_loeo_folds(
    outer_train_labeled,
    inner_config,
)

inner_fold = inner_folds[0]

# 4. Préparation des données
train_df, valid_df = prepare_fold_data(
    outer_train_raw,
    outer_train_labeled,
    inner_fold,
    config,
)

X_train, y_train = split_features_target(train_df, config)
X_valid, y_valid = split_features_target(valid_df, config)

print("Événement externe :", outer_fold["event_id"])
print("Événement interne :", inner_fold["event_id"])
print("Variables :", len(X_train.columns))
print("Train :", X_train.shape)
print("Validation :", X_valid.shape)
print("Positifs train :", int(y_train.sum()))
print("Positifs validation :", int(y_valid.sum()))

# 5. Construction et entraînement random_forest
test_config = {
    **config,
    "model": {
        **config["model"],
        "name": "random_forest",
    },
}

model = build_training_pipeline(
    test_config,
    y_train=y_train,
)

classifier = model.named_steps["classifier"]

if test_config["model"]["name"] == "xgboost":
    print("scale_pos_weight :", classifier.get_params()["scale_pos_weight"])

elif test_config["model"]["name"] == "lightgbm":
    print("class_weight :", classifier.get_params()["class_weight"])

elif test_config["model"]["name"] == "hist_gradient_boosting":
    print("class_weight :", classifier.get_params()["class_weight"])
elif test_config["model"]["name"] == "random_forest":
    print(
        "class_weight :",
        classifier.get_params()["class_weight"],
    )

train_model(model, X_train, y_train)

# 6. Vérification des probabilités
probabilities = model.predict_proba(X_valid)[:, 1]

assert len(probabilities) == len(y_valid)
assert np.isfinite(probabilities).all()
assert ((probabilities >= 0) & (probabilities <= 1)).all()

print("Entraînement terminé.")
print("Probabilité minimale :", probabilities.min())
print("Probabilité maximale :", probabilities.max())
print("Probabilités moyennes :", probabilities.mean())
