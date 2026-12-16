
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# STEP 1: LOAD DATASET
df = pd.read_csv("datasets/kidney.csv")

# STEP 2: CLEAN COLUMN NAMES
df.columns = df.columns.str.strip()

# STEP 3: REMOVE ID COLUMN
df = df.drop(columns=["id"])

# STEP 4: CLEAN TARGET
df["classification"] = (
    df["classification"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "", regex=True)
)

df["classification"] = df["classification"].map({
    "ckd": 1,
    "notckd": 0
})

df = df.dropna(subset=["classification"])

# STEP 5: SEPARATE FEATURES AND TARGET
X = df.drop(columns=["classification"])
y = df["classification"].astype(int)

# STEP 6: DEFINE COLUMNS
numeric_columns = [
    "age", "bp", "sg", "al", "su",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wc", "rc"
]

categorical_columns = [
    "rbc", "pc", "pcc", "ba",
    "htn", "dm", "cad", "appet", "pe", "ane"
]

# STEP 7: CLEAN NUMERICAL DATA
for column in numeric_columns:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

# STEP 8: CLEAN CATEGORICAL DATA
for column in categorical_columns:
    X[column] = (
        X[column]
        .astype(object)
        .apply(
            lambda value: str(value).strip().lower()
            if pd.notna(value) else np.nan
        )
    )

# STEP 9: SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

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

# STEP 12: COMBINE PREPROCESSING
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# STEP 13: CREATE RANDOM FOREST PIPELINE
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

# STEP 14: DEFINE HYPERPARAMETER SEARCH SPACE
param_grid = {
    "classifier__n_estimators": [100, 200, 300, 400],
    "classifier__max_depth": [None, 5, 10, 15, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"]
}

# STEP 15: CROSS-VALIDATION
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# STEP 16: RANDOMIZED SEARCH
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=30,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nSTARTING HYPERPARAMETER TUNING...")

random_search.fit(X_train, y_train)

# STEP 17: DISPLAY BEST PARAMETERS
print("\nBEST PARAMETERS")
print(random_search.best_params_)

print("\nBEST CROSS-VALIDATION F1 SCORE")
print(round(random_search.best_score_, 4))

# STEP 18: EVALUATE ON TEST DATA
best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

print("\nTEST ACCURACY")
print(round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nTEST CKD F1 SCORE")
print(round(f1_score(y_test, y_pred, pos_label=1), 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Not CKD", "CKD"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# STEP 19: SAVE TUNED MODEL
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/kidney_model_tuned.pkl"
)

print("\nTUNED MODEL SAVED SUCCESSFULLY")
print("Location: models/kidney_model_tuned.pkl")
