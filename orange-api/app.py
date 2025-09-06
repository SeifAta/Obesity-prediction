import os
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = "model.pkl"
API_KEY = "replace-with-your-secret-key"

model = joblib.load(MODEL_PATH)
app = FastAPI()

class PredictRequest(BaseModel):
    favc: str
    family_history: str
    faf: float
    tue: float
    age: int

@app.post("/predict")
def predict(req: PredictRequest):
    data = req.dict()
    yesno = {"Yes":1, "No":0, "yes":1, "no":0}
    data["favc"] = yesno.get(data["favc"], data["favc"])
    data["family_history"] = yesno.get(data["family_history"], data["family_history"])
    X = pd.DataFrame([data])
    pred = model.predict(X)[0]
    return {"prediction": str(pred)}
