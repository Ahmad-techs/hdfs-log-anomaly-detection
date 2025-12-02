# src/api.py
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from src.constants import *
from typing import List

MODEL_PATH = ROOT_DIR / "models" / "hdfs_ocsvm_iter1.joblib"
SCALER_PATH = ROOT_DIR / "models" / "scaler.joblib"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

app = FastAPI(title="HDFS Anomaly Detection API")

class HDFSLog(BaseModel):
    Events: List[int]

@app.post("/predict")
def predict(log: HDFSLog):

    events = log.Events
    if len(events) < 29:
        events.extend([0] * (29 - len(log.Events)))
    X = pd.DataFrame([{f"E{i+1}": e for i, e in enumerate(events)}])
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)
    pred_mapped = ["Normal" if x == 1 else "Anomalous" for x in pred]

    score = model.decision_function(X_scaled).tolist()

    return {"prediction": pred_mapped[0], "score": score[0]}
