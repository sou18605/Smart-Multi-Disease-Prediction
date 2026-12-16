
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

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

# Step 9: Create Random Forest pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

# Step 10: Define hyperparameters
param_distributions = {
    "classifier__n_estimators": [100, 200, 300, 400],
    "classifier__max_depth": [None, 5, 10, 15, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"]
}

# Step 11: Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Step 12: Randomized Search
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Step 13: Train and tune model
print("\nSTARTING HYPERPARAMETER TUNING...")

random_search.fit(X_train, y_train)

# Step 14: Display best parameters
print("\nBEST PARAMETERS")
print(random_search.best_params_)

print("\nBEST CROSS-VALIDATION F1-SCORE")
print(random_search.best_score_)

# Step 15: Evaluate tuned model
best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

print("\nTUNED MODEL ACCURACY")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Liver Disease", "Liver Disease"]
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nLIVER DISEASE F1-SCORE")
print(f1_score(y_test, y_pred, pos_label=1))

# Step 16: Save tuned model
joblib.dump(best_model, "models/liver_model_tuned.pkl")

print("\nTUNED LIVER MODEL SAVED SUCCESSFULLY")
