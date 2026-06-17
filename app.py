from fastapi import FastAPI
import pandas as pd
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Cognitive State Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5174",
        "https://digital-twin-zeta-beige.vercel.app/",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("fatigue_model.pkl")

print("MODEL LOADED")

test = pd.DataFrame(
    [[0.4, 0.87, 0.40]],
    columns=[
        "blink_rate",
        "avg_ear",
        "ear_variance"
    ]
)

print(
    "STARTUP TEST:",
    model.predict_proba(test)
)

labels = {
    0: "Fatigued",
    1: "Focused",
    2: "Neutral"
}

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/predict")
def predict(
    blink_rate: float,
    avg_ear: float,
    ear_variance: float
):
    sample = pd.DataFrame(
        [[blink_rate, avg_ear, ear_variance]],
        columns=[
            "blink_rate",
            "avg_ear",
            "ear_variance"
        ]
    )

    probs = model.predict_proba(sample)[0]

    prediction = labels[np.argmax(probs)]

    confidence = round(float(max(probs)) * 100, 2)

    print("Received:")
    print("blink_rate =", blink_rate)
    print("avg_ear =", avg_ear)
    print("ear_variance =", ear_variance)

    print("Probabilities =", probs)
    print("Prediction =", prediction)
    print("Confidence =", confidence)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            "Fatigued": round(float(probs[0]) * 100, 2),
            "Focused": round(float(probs[1]) * 100, 2),
            "Neutral": round(float(probs[2]) * 100, 2)
        }
    }