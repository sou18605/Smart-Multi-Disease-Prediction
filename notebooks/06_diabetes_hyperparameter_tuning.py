
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

# Step 3: Separate features and target
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# Step 4: Replace invalid zero values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 6: Create machine learning pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Step 7: Define parameters for tuning
parameter_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"],
    "classifier__solver": ["liblinear", "lbfgs"]
}

# Step 8: Create cross-validation strategy
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Step 9: Perform Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nSTARTING HYPERPARAMETER TUNING...")

grid_search.fit(X_train, y_train)

# Step 10: Display best parameters
print("\nBEST PARAMETERS")
print(grid_search.best_params_)

print("\nBEST CROSS-VALIDATION F1 SCORE")
print(round(grid_search.best_score_, 4))

# Step 11: Get the best model
best_model = grid_search.best_estimator_

# Step 12: Test the best model
y_pred = best_model.predict(X_test)

print("\nFINAL MODEL EVALUATION")

print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 3))

print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 3))

print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 3))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

# Step 13: Save the best model
joblib.dump(best_model, "models/diabetes_model.pkl")

# Step 14: Save feature names
joblib.dump(X.columns.tolist(), "models/diabetes_features.pkl")

print("\nTUNED DIABETES MODEL SAVED SUCCESSFULLY")
