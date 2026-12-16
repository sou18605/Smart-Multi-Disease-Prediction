
import pandas as pd
import numpy as np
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
    confusion_matrix,
    f1_score
)

# Step 1: Load dataset
df = pd.read_csv("datasets/liver.csv")

# Step 2: Remove duplicate records
df = df.drop_duplicates()

# Step 3: Separate features and target
X = df.drop("Dataset", axis=1)
y = df["Dataset"].map({1: 1, 2: 0})

# Step 4: Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 6: Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Step 7: Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Step 8: Combine preprocessing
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

best_model = None
best_f1 = -1
best_model_name = ""

# Step 10: Train and evaluate models
for name, classifier in models.items():

    print("\n" + "=" * 50)
    print(name.upper())
    print("=" * 50)

    # Create complete pipeline
    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Make predictions
    y_pred = model_pipeline.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label=1)

    print("\nAccuracy:", accuracy)
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Liver Disease", "Liver Disease"]
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nLiver Disease F1-Score:", f1)

    # Select best model based on liver disease F1-score
    if f1 > best_f1:
        best_f1 = f1
        best_model = model_pipeline
        best_model_name = name

# Step 11: Save best model
joblib.dump(best_model, "models/liver_model.pkl")

# Step 12: Display best model
print("\n" + "=" * 50)
print("BEST MODEL:", best_model_name)
print("BEST LIVER DISEASE F1-SCORE:", best_f1)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 50)
