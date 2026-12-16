
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Step 1: Load the original trained model
model = joblib.load("models/heart_model.pkl")

# Step 2: Get the preprocessor and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Step 3: Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Step 4: Get absolute coefficient values
coefficients = abs(classifier.coef_[0])

# Step 5: Create feature importance DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": coefficients
})

# Step 6: Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Step 7: Display feature importance
print("\nHEART DISEASE FEATURE IMPORTANCE")
print(importance_df)

# Step 8: Select top 10 features
top_features = importance_df.head(10)

# Step 9: Visualize feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Heart Disease Feature Importance")
plt.xlabel("Absolute Coefficient Value")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# Step 10: Save feature importance
importance_df.to_csv(
    "datasets/heart_feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE SAVED SUCCESSFULLY!")
