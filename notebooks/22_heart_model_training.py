
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load the dataset
df = pd.read_csv("datasets/heart.csv")

# Step 2: Remove duplicate records
df = df.drop_duplicates()

# Step 3: Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Step 4: Define numerical and categorical columns
numerical_columns = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_columns = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# Step 5: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 6: Create numerical preprocessing pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Step 7: Create categorical preprocessing pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Step 8: Combine preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Step 9: Define machine learning models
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

# Step 10: Train and evaluate models
results = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Heart Disease", "Heart Disease"]
    )

    matrix = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    # Store model and evaluation results
    results[name] = {
        "pipeline": pipeline,
        "accuracy": accuracy
    }

# Step 11: Select the model with the highest accuracy
best_model_name = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

best_pipeline = results[best_model_name]["pipeline"]

print("\n" + "=" * 55)
print("BEST MODEL:", best_model_name)
print("BEST ACCURACY:",
      round(results[best_model_name]["accuracy"] * 100, 2), "%")
print("=" * 55)

# Step 12: Save the best model
joblib.dump(best_pipeline, "models/heart_model.pkl")

print("\nBEST HEART DISEASE MODEL SAVED SUCCESSFULLY!")
