from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

# Initialize FastAPI app
app = FastAPI(
    title="Macro Volatility Predictor API",
    description="Predicts the probability of high crude oil volatility based on macro indicators.",
    version="1.0.0"
)

# Define the absolute path to the model
# This ensures it works whether run locally or inside a Docker container
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/volatility_rf_model.joblib")

# Load model globally so it stays in memory across API requests
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully into memory.")
except Exception as e:
    print(f"Warning: Model failed to load. Error: {e}")

# Define the strict JSON schema for incoming requests
class MarketFeatures(BaseModel):
    oil_rolling_vol_5d: float = Field(..., description="5-day rolling standard deviation of daily returns")
    usd_return_3d: float = Field(..., description="3-day percentage return of the US Dollar Index")
    ovx_momentum: float = Field(..., description="Current OVX divided by OVX from 5 days ago")

@app.get("/")
def health_check():
    """Endpoint for load balancers to verify the API is running."""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
def predict_volatility(features: MarketFeatures):
    """Takes macro features and returns a volatility risk prediction."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run train.py first.")
    
    try:
        # Extract features in the exact order the model expects
        input_data = np.array([[
            features.oil_rolling_vol_5d,
            features.usd_return_3d,
            features.ovx_momentum
        ]])
        
        # Run inference
        prediction = int(model.predict(input_data)[0])
        probability = float(model.predict_proba(input_data)[0][1])
        
        return {
            "high_volatility_predicted": bool(prediction == 1),
            "probability_of_high_vol": round(probability, 4),
            "risk_level": "HIGH" if probability > 0.5 else "NORMAL"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")