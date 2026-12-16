
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset
df = pd.read_csv("datasets/heart.csv")

# Step 2: Set visualization style
sns.set_style("whitegrid")

# Step 3: Heart disease distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="target")
plt.title("Heart Disease Distribution")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Number of Patients")
plt.show()

# Step 4: Gender distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="sex")
plt.title("Gender Distribution")
plt.xlabel("Sex (0 = Female, 1 = Male)")
plt.ylabel("Number of Patients")
plt.show()

# Step 5: Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Step 6: Cholesterol distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="chol", bins=20, kde=True)
plt.title("Cholesterol Distribution")
plt.xlabel("Cholesterol")
plt.ylabel("Frequency")
plt.show()

# Step 7: Maximum heart rate distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="thalach", bins=20, kde=True)
plt.title("Maximum Heart Rate Distribution")
plt.xlabel("Maximum Heart Rate")
plt.ylabel("Frequency")
plt.show()

# Step 8: Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Heart Disease Correlation Heatmap")
plt.tight_layout()
plt.show()

# Step 9: Age vs heart disease
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="target", y="age")
plt.title("Age vs Heart Disease")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Age")
plt.show()

print("\nHEART DISEASE VISUALIZATION COMPLETED")
