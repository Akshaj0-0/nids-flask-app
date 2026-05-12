import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

print("Loading dataset...")

# Replace with your dataset path
DATASET_PATH = "datasets/UNSW_NB15_training-set.csv"

# Load dataset
_df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")

# Keep only numeric columns
numeric_df = _df.select_dtypes(include=[np.number])

# Ensure label column exists
if "label" not in numeric_df.columns:
    raise Exception("Dataset must contain 'label' column")

# Features and target
X = numeric_df.drop("label", axis=1)
y = numeric_df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed")

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")

# Save model
joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")