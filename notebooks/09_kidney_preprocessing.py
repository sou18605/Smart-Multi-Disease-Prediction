
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# Step 1: Load kidney disease dataset
df = pd.read_csv("datasets/kidney.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

# Step 3: Remove unnecessary ID column
df = df.drop("id", axis=1)

# Step 4: Clean categorical values
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip().str.lower()

# Step 5: Define numerical columns
numerical_columns = [
    "age", "bp", "sg", "al", "su",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wc", "rc"
]

# Step 6: Convert numerical columns into numeric format
for column in numerical_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Step 7: Check target column values
print("\nKIDNEY DISEASE CLASSIFICATION COUNTS")
print(df["classification"].value_counts(dropna=False))

# Step 8: Encode target variable
df["classification"] = df["classification"].replace({
    "ckd": 1,
    "notckd": 0
})

# Check whether unexpected target values exist
if df["classification"].isnull().any():
    raise ValueError(
        "Unexpected or missing target values found. "
        "Check the classification column."
    )

df["classification"] = df["classification"].astype(int)

# Step 9: Separate input features and target
X = df.drop("classification", axis=1)
y = df["classification"]

print("\nINPUT FEATURES")
print(X.head())

print("\nTARGET VARIABLE")
print(y.head())

# Step 10: Check missing values
print("\nMISSING VALUES")
print(X.isnull().sum())

# Step 11: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 12: Display dataset split information
print("\nDATASET SPLIT INFORMATION")

print("Original Dataset:", df.shape)
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Step 13: Save processed datasets
X_train.to_csv("datasets/kidney_X_train.csv", index=False)
X_test.to_csv("datasets/kidney_X_test.csv", index=False)

y_train.to_csv("datasets/kidney_y_train.csv", index=False)
y_test.to_csv("datasets/kidney_y_test.csv", index=False)

# Step 14: Display class distribution
print("\nTRAINING TARGET DISTRIBUTION")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION")
print(y_test.value_counts())

print("\nKIDNEY DATA PREPROCESSING COMPLETED SUCCESSFULLY")
