
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Step 1: Load the diabetes dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

print("\nORIGINAL DATASET")
print(df.head())

# Step 3: Check missing values
print("\nMISSING VALUES BEFORE PREPROCESSING")
print(df.isnull().sum())

# Step 4: Replace invalid zero values with NaN
# Zero is not a valid measurement for these columns.
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    df[column] = df[column].replace(0, np.nan)

# Step 5: Fill missing values using median
imputer = SimpleImputer(strategy="median")

df[zero_columns] = imputer.fit_transform(df[zero_columns])

# Step 6: Check missing values after preprocessing
print("\nMISSING VALUES AFTER PREPROCESSING")
print(df.isnull().sum())

# Step 7: Separate input features and target variable
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

print("\nINPUT FEATURES")
print(X.head())

print("\nTARGET VARIABLE")
print(y.head())

# Step 8: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 9: Display dataset sizes
print("\nDATASET SPLIT INFORMATION")

print("Original Dataset:", df.shape)
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Step 10: Save processed datasets
X_train.to_csv("datasets/X_train.csv", index=False)
X_test.to_csv("datasets/X_test.csv", index=False)

y_train.to_csv("datasets/y_train.csv", index=False)
y_test.to_csv("datasets/y_test.csv", index=False)

print("\nDIABETES DATA PREPROCESSING COMPLETED SUCCESSFULLY")
