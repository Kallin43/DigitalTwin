import pandas as pd
import joblib
import numpy as np

model = joblib.load("fatigue_model.pkl")

tests = {
    "Focused":  [0.4, 0.87, 0.40],
    "Neutral":  [1.5, 0.89, 0.63],
    "Fatigued": [3.8, 0.88, 0.80]
}

labels = {
    0: "Fatigued",
    1: "Focused",
    2: "Neutral"
}

for name, values in tests.items():

    sample = pd.DataFrame(
        [values],
        columns=[
            "blink_rate",
            "avg_ear",
            "ear_variance"
        ]
    )

    probs = model.predict_proba(sample)[0]

    pred = labels[np.argmax(probs)]

    print("\n", name)
    print("Prediction:", pred)
    print("Probabilities:", probs)