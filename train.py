
import pandas as pd
import numpy as np

# Step 1: Load the dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Step 3: Display last five records
print("\nLAST FIVE RECORDS")
print(df.tail())

# Step 4: Display dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Step 5: Display column names
print("\nCOLUMN NAMES")
print(df.columns)

# Step 6: Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Step 7: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 8: Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 9: Display statistical information
print("\nSTATISTICAL INFORMATION")
print(df.describe())

# Step 10: Display diabetes outcome count
print("\nDIABETES OUTCOME COUNT")
print(df["Outcome"].value_counts())
