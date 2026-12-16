
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset
df = pd.read_csv("datasets/liver.csv")

# Step 2: Set visualization style
sns.set_style("whitegrid")

# Step 3: Visualize target distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Dataset")
plt.title("Liver Disease Distribution")
plt.xlabel("Dataset (1 = Liver Disease, 2 = No Liver Disease)")
plt.ylabel("Number of Patients")
plt.show()

# Step 4: Visualize gender distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Gender")
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")
plt.show()

# Step 5: Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Step 6: Total bilirubin distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Total_Bilirubin", bins=30, kde=True)
plt.title("Total Bilirubin Distribution")
plt.xlabel("Total Bilirubin")
plt.ylabel("Frequency")
plt.show()

# Step 7: Albumin distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Albumin", bins=20, kde=True)
plt.title("Albumin Distribution")
plt.xlabel("Albumin")
plt.ylabel("Frequency")
plt.show()

# Step 8: Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Liver Dataset Correlation Heatmap")
plt.show()

# Step 9: Compare age with disease classification
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Dataset", y="Age")
plt.title("Age vs Liver Disease Classification")
plt.xlabel("Dataset")
plt.ylabel("Age")
plt.show()

print("\nLIVER DATASET VISUALIZATION COMPLETED")
