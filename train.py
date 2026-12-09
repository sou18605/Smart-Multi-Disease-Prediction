
import pandas as pd
import numpy as np

# Step 1: Load the dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Step 3: Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Step 4: Display last five records
print("\nLAST FIVE RECORDS")
print(df.tail())

# Step 5: Display dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Step 6: Display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Step 7: Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Step 8: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 9: Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 10: Display statistical information
print("\nSTATISTICAL INFORMATION")
print(df.describe())

# Step 11: Display diabetes diagnosis count
print("\nDIABETES DIAGNOSIS COUNT")
print(df["Diagnosis"].value_counts())

# Step 12: Display diagnosis in percentage
print("\nDIABETES DIAGNOSIS PERCENTAGE")
print(df["Diagnosis"].value_counts(normalize=True) * 100)
