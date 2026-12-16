
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load the original dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

# Step 3: Separate features and target
X = df.drop("Diagnosis", axis=1)

# Step 4: Replace invalid zero values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)

# Step 5: Load the trained model
model = joblib.load("models/diabetes_model.pkl")

# Step 6: Extract Logistic Regression coefficients
classifier = model.named_steps["classifier"]

importance = np.abs(classifier.coef_[0])

# Step 7: Create feature importance DataFrame
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Step 8: Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nDIABETES FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

# Step 9: Visualize feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Diabetes Feature Importance")
plt.xlabel("Absolute Logistic Regression Coefficient")
plt.ylabel("Features")

plt.tight_layout()
plt.show()

# Step 10: Save feature importance
importance_df.to_csv(
    "datasets/diabetes_feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")
