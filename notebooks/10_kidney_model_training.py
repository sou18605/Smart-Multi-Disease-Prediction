
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# STEP 1: LOAD THE DATASET
df = pd.read_csv("datasets/kidney.csv")

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset Shape:", df.shape)

# STEP 2: CLEAN COLUMN NAMES
df.columns = df.columns.str.strip()

# STEP 3: REMOVE ID COLUMN
df = df.drop(columns=["id"])

# STEP 4: CLEAN TARGET COLUMN
df["classification"] = (
    df["classification"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "", regex=True)
)

# Convert target labels into numbers
df["classification"] = df["classification"].map({
    "ckd": 1,
    "notckd": 0
})

# Remove records with invalid target values
df = df.dropna(subset=["classification"])

# STEP 5: SEPARATE FEATURES AND TARGET
X = df.drop(columns=["classification"])
y = df["classification"].astype(int)

# STEP 6: DEFINE NUMERICAL AND CATEGORICAL COLUMNS
numeric_columns = [
    "age", "bp", "sg", "al", "su",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wc", "rc"
]

categorical_columns = [
    "rbc", "pc", "pcc", "ba",
    "htn", "dm", "cad", "appet", "pe", "ane"
]

# STEP 7: CONVERT NUMERICAL COLUMNS INTO NUMBERS
for column in numeric_columns:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

# STEP 8: CLEAN CATEGORICAL COLUMNS
for column in categorical_columns:
    X[column] = (
        X[column]
        .astype(object)
        .apply(
            lambda value: str(value).strip().lower()
            if pd.notna(value) else np.nan
        )
    )

# STEP 9: SPLIT THE DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATASET SPLIT INFORMATION")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# STEP 10: NUMERICAL PREPROCESSING
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# STEP 11: CATEGORICAL PREPROCESSING
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# STEP 12: COMBINE PREPROCESSING METHODS
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# STEP 13: CREATE MACHINE LEARNING MODELS
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
}

# STEP 14: TRAIN AND EVALUATE MODELS
best_model = None
best_model_name = ""
best_f1 = -1

for name, classifier in models.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    # Create complete ML pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    ckd_f1 = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    print("\nACCURACY")
    print(round(accuracy * 100, 2), "%")

    print("\nCKD F1 SCORE")
    print(round(ckd_f1, 4))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Not CKD", "CKD"],
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    # Select model using CKD F1 score
    if ckd_f1 > best_f1:
        best_f1 = ckd_f1
        best_model = model
        best_model_name = name

# STEP 15: SAVE THE BEST MODEL
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/kidney_model.pkl"
)

# STEP 16: DISPLAY FINAL RESULT
print("\n" + "=" * 50)
print("BEST KIDNEY DISEASE MODEL")
print("=" * 50)

print("Selected Model:", best_model_name)
print("Best CKD F1 Score:", round(best_f1, 4))

print("\nMODEL SAVED SUCCESSFULLY")
print("File: models/kidney_model.pkl")
