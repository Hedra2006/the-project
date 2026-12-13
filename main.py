from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import create_model

BASE = Path(__file__).parent
model = joblib.load(BASE / "model.pkl")
scaler = joblib.load(BASE / "scaler.pkl")
encoders = joblib.load(BASE / "encoders.pkl")
features = joblib.load(BASE / "feature_columns.pkl")

# شكل البيانات المطلوبة: النصوص لازم تكون من القيم اللي الموديل شافها
Player = create_model("Player", **{
    col: (Literal[tuple(encoders[col].classes_.tolist())] if col in encoders else float, ...)
    for col in features
})

app = FastAPI(title="Gaming Addiction API")

# وقت النشر استبدل النجمة برابط موقعك
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/features")
def get_features():
    """الموقع يستخدمها علشان يبني الفورم"""
    return {c: encoders[c].classes_.tolist() if c in encoders else "number" for c in features}


@app.post("/predict")
def predict(player: Player):
    df = pd.DataFrame([player.model_dump()], columns=features)
    for col, le in encoders.items():
        df[col] = le.transform(df[col])
    x = scaler.transform(df)
    return {
        "addicted": int(model.predict(x)[0]),
        "probability": round(float(model.predict_proba(x)[0, 1]), 3),
    }
