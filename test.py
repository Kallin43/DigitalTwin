import pandas as pd

df = pd.read_csv("data.csv")

print(
    df.groupby("label")["blink_rate"].describe()
)

df.groupby("label")[[
    "blink_rate",
    "avg_ear",
    "ear_variance"
]].mean()

print(model.feature_importances_)