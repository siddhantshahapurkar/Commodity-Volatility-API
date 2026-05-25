import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from data_pipeline import fetch_and_engineer_data

def train_model():
    print("Initiating training pipeline...")
    
    # 1. Ingest engineered data
    df = fetch_and_engineer_data()
    
    # 2. Define features (X) and target (y)
    feature_cols = ["oil_rolling_vol_5d", "usd_return_3d", "ovx_momentum"]
    X = df[feature_cols]
    y = df["target"]
    
    # 3. Time-series safe split (Strictly NO shuffling)
    # 80% for training (older data), 20% for testing (newer data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    
    # 4. Initialize and train the Random Forest
    # We keep max_depth shallow (5) to prevent overfitting on noisy macro data
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    
    # 5. Evaluate performance
    print("\n--- Model Evaluation ---")
    preds = model.predict(X_test)
    print(classification_report(y_test, preds))
    
    # 6. Serialize and save the model artifact
    # Calculate the absolute path to the models directory
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR = os.path.join(BASE_DIR, "../models")
    model_path = os.path.join(MODELS_DIR, "volatility_rf_model.joblib")
    
    # Ensure the directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # In a real MLOps pipeline, we would push this to an S3 bucket or MLflow registry
    joblib.dump(model, model_path)
    print(f"\nSuccess: Model serialized and saved to {model_path}")

if __name__ == "__main__":
    train_model()