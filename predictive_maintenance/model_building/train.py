# =========================================================
# Imports
# =========================================================
import os
import pandas as pd
import joblib
import mlflow
import xgboost as xgb

from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

from huggingface_hub import HfApi, create_repo, hf_hub_download
from huggingface_hub.utils import RepositoryNotFoundError


# =========================================================
# ENV VALIDATION
# =========================================================
HF_TOKEN = os.getenv("HF_TOKEN")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not set")

if not MLFLOW_TRACKING_URI:
    raise ValueError("MLFLOW_TRACKING_URI not set")

print(f"Using MLflow Server: {MLFLOW_TRACKING_URI}")


# =========================================================
# MLflow Setup
# =========================================================
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

EXPERIMENT_NAME = "predictive-maintenance-engine-condition"
mlflow.set_experiment(EXPERIMENT_NAME)

# mlflow.sklearn.autolog(log_models=False)


# =========================================================
# Hugging Face API
# =========================================================
api = HfApi(token=HF_TOKEN)


# =========================================================
# Load Dataset
# =========================================================
DATASET_REPO = "raj2261992/predictive_maintenance"

Xtrain = pd.read_csv(hf_hub_download(repo_id=DATASET_REPO, filename="X_train.csv", repo_type="dataset"))
Xtest  = pd.read_csv(hf_hub_download(repo_id=DATASET_REPO, filename="X_test.csv", repo_type="dataset"))
ytrain = pd.read_csv(hf_hub_download(repo_id=DATASET_REPO, filename="y_train.csv", repo_type="dataset"))
ytest  = pd.read_csv(hf_hub_download(repo_id=DATASET_REPO, filename="y_test.csv", repo_type="dataset"))


# =========================================================
# Features
# =========================================================
required_columns = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp"
]

target_column = "Engine Condition"

Xtrain = Xtrain[required_columns]
Xtest = Xtest[required_columns]

ytrain = ytrain[target_column]
ytest = ytest[target_column]


# =========================================================
# Class Weight
# =========================================================
neg, pos = ytrain.value_counts()
class_weight = neg / pos


# =========================================================
# Pipeline
# =========================================================
preprocessor = make_column_transformer((StandardScaler(), required_columns))

xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42,
    eval_metric="logloss"
)

param_grid = {
    "xgbclassifier__n_estimators": [50, 100, 150],
    "xgbclassifier__max_depth": [2, 3, 4],
    "xgbclassifier__learning_rate": [0.01, 0.05, 0.1],
    "xgbclassifier__subsample": [0.7, 0.8, 0.9],
    "xgbclassifier__colsample_bytree": [0.6, 0.7, 0.8],
    "xgbclassifier__reg_lambda": [0.5, 1.0]
}

model_pipeline = make_pipeline(preprocessor, xgb_model)


# =========================================================
# Training + MLflow
# =========================================================
with mlflow.start_run(run_name="xgboost-gridsearch"):

    mlflow.set_tags({
        "project": "predictive-maintenance",
        "framework": "xgboost",
        "source": "github-actions"
    })

    grid_search = GridSearchCV(
        model_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="recall",
        n_jobs=-1
    )

    grid_search.fit(Xtrain, ytrain)

    mlflow.log_params(grid_search.best_params_)

    best_model = grid_search.best_estimator_

    threshold = 0.45
    y_train_pred = (best_model.predict_proba(Xtrain)[:, 1] >= threshold).astype(int)
    train_report = classification_report(ytrain, y_train_pred, output_dict=True)
    
    y_pred = (best_model.predict_proba(Xtest)[:, 1] >= threshold).astype(int)
    report = classification_report(ytest, y_pred, output_dict=True)

    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1": train_report["1"]["f1-score"],
        "test_accuracy": report["accuracy"],
        "test_precision": report["1"]["precision"],
        "test_recall": report["1"]["recall"],
        "test_f1": report["1"]["f1-score"]
    })

    model_path = "engine_condition_xgboost_v1.joblib"
    joblib.dump(best_model, model_path)

    mlflow.log_artifact(model_path, artifact_path="model")
    mlflow.sklearn.log_model(best_model, artifact_path="mlflow_model")

    print("Model logged to MLflow")


# =========================================================
# Upload Model to Hugging Face
# =========================================================
MODEL_REPO = "raj2261992/predictive_maintenance_model"

try:
    api.repo_info(repo_id=MODEL_REPO, repo_type="model")
except RepositoryNotFoundError:
    create_repo(repo_id=MODEL_REPO, repo_type="model", private=False)

api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo=model_path,
    repo_id=MODEL_REPO,
    repo_type="model"
)

print("Model uploaded to Hugging Face")
