from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.soc_agent import soc_analyst_agent
app = FastAPI()

MODEL_URI = "models:/Best_BGL_Anomaly_Model/Production"

model = mlflow.pyfunc.load_model(MODEL_URI)


@app.get("/")
def home():
    return {"message": "Agentic MLOps API Running"}


@app.post("/predict")
def predict(data: dict):

    input_df = pd.DataFrame([data])

    prediction = model.predict(input_df)

    # Anomaly score
    try:
        probability = model.predict_proba(input_df)
        anomaly_score = float(probability[0][1])
    except Exception:
        anomaly_score = float(prediction[0])

    # Risk level
    if anomaly_score >= 0.8:
        risk_level = "Critical"
    elif anomaly_score >= 0.6:
        risk_level = "High"
    elif anomaly_score >= 0.4:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    # Agentic AI response
    agent_response = soc_analyst_agent(
        prediction=int(prediction[0]),
        anomaly_score=anomaly_score
    )

    # Final API response
    return {
        "prediction": prediction.tolist(),
        "anomaly_score": anomaly_score,
        "risk_level": risk_level,
        "agent_analysis": agent_response
    }