
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Step 1: Load dataset
df = pd.read_csv("datasets/liver.csv")

print("ORIGINAL DATASET SHAPE")
print(df.shape)

# Step 2: Remove duplicate records
df = df.drop_duplicates()

print("\nDATASET SHAPE AFTER REMOVING DUPLICATES")
print(df.shape)

# Step 3: Separate features and target
X = df.drop("Dataset", axis=1)
y = df["Dataset"].map({1: 1, 2: 0})

# Step 4: Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

print("\nNUMERICAL COLUMNS")
print(numerical_columns)

print("\nCATEGORICAL COLUMNS")
print(categorical_columns)

# Step 5: Split data into training and testing sets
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

# Step 9: Fit on training data and transform both datasets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Step 10: Display final shapes
print("\nTRAINING DATA SHAPE")
print(X_train_processed.shape)

print("\nTESTING DATA SHAPE")
print(X_test_processed.shape)

print("\nTRAINING TARGET DISTRIBUTION")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION")
print(y_test.value_counts())

print("\nMISSING VALUES IN TRAINING DATA")
print(np.isnan(X_train_processed).sum())

# Step 11: Save preprocessor
import joblib
joblib.dump(preprocessor, "models/liver_preprocessor.pkl")

print("\nLIVER DATA PREPROCESSING COMPLETED SUCCESSFULLY")
