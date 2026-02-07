# ============================================================
# Data Preparation Pipeline (HF → Local → HF)
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi
import os

# ------------------------------------------------------------
# 1. Authentication (WRITE TOKEN REQUIRED)
# ------------------------------------------------------------
# Get token from environment variable when running as a script
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN not found in environment variables")

api = HfApi(token=HF_TOKEN)

# ------------------------------------------------------------
# 2. Load dataset from Hugging Face
# ------------------------------------------------------------
DATASET_PATH = "hf://datasets/raj2261992/predictive_maintenance/engine_data.csv"
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")
print("Shape:", df.shape)

# ------------------------------------------------------------
# 3. Data Cleaning
# ------------------------------------------------------------
required_columns = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition"
]

df = df[required_columns].dropna()

print("Cleaned dataset shape:", df.shape)

# ------------------------------------------------------------
# 4. Split features and target
# ------------------------------------------------------------
X = df.drop(columns=["Engine Condition"])
y = df["Engine Condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------------------------
# 5. Save locally
# ------------------------------------------------------------
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Train/Test files saved locally")

# ------------------------------------------------------------
# 6. Upload to Hugging Face Dataset
# ------------------------------------------------------------
repo_id = "raj2261992/predictive_maintenance"

files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]

for f in files:
    print(f"Uploading {f}...")
    api.upload_file(
        path_or_fileobj=f,
        path_in_repo=f,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Add {f}"
    )

print("Upload completed successfully")
