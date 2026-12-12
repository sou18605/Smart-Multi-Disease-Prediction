import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load the diabetes dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Step 3: Set graph style
sns.set_style("whitegrid")


# Graph 1: Diabetes Diagnosis Count
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Diagnosis")

plt.title("Diabetes Diagnosis Count")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Patients")

plt.show()


# Graph 2: Age Distribution
plt.figure(figsize=(7, 5))

sns.histplot(data=df, x="Age", bins=20, kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.show()


# Graph 3: Glucose Level Distribution
plt.figure(figsize=(7, 5))

sns.histplot(data=df, x="Glucose", bins=20, kde=True)

plt.title("Glucose Level Distribution")
plt.xlabel("Glucose Level")
plt.ylabel("Frequency")

plt.show()


# Graph 4: BMI Distribution
plt.figure(figsize=(7, 5))

sns.histplot(data=df, x="BMI", bins=20, kde=True)

plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")

plt.show()


# Graph 5: Correlation Heatmap
plt.figure(figsize=(10, 7))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Diabetes Dataset Correlation Heatmap")

plt.show()

print("\nDIABETES VISUALIZATION COMPLETED SUCCESSFULLY")
