
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Step 1: Load the dataset
df = pd.read_csv("datasets/heart.csv")

print("ORIGINAL DATASET SHAPE")
print(df.shape)

# Step 2: Remove duplicate records
df = df.drop_duplicates()

print("\nDATASET SHAPE AFTER REMOVING DUPLICATES")
print(df.shape)

# Step 3: Separate input features and target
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

# Step 8: Combine both pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Step 9: Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Step 10: Display results
print("\nTRAINING DATA SHAPE")
print(X_train_processed.shape)

print("\nTESTING DATA SHAPE")
print(X_test_processed.shape)

print("\nTRAINING TARGET DISTRIBUTION")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION")
print(y_test.value_counts())

print("\nMISSING VALUES IN TRAINING DATA")
print(pd.DataFrame(X_train_processed).isnull().sum().sum())

# Step 11: Save the preprocessor
joblib.dump(preprocessor, "models/heart_preprocessor.pkl")

print("\nHEART DISEASE PREPROCESSING COMPLETED")
print("Preprocessor saved successfully!")
