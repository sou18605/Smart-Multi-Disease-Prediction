
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load trained model
model = joblib.load("models/liver_model_tuned.pkl")

# Step 2: Extract feature importance
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

importance_values = classifier.feature_importances_

# Step 3: Create feature importance DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Step 4: Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nLIVER DISEASE FEATURE IMPORTANCE")
print(importance_df)

# Step 5: Visualize top 10 features
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features - Liver Disease Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# Step 6: Save feature importance
importance_df.to_csv(
    "datasets/liver_feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE SAVED SUCCESSFULLY")
