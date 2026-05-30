import pandas as pd
import numpy as np
from collections import Counter

df = pd.read_csv("data.csv")

X = df[
    [
        "blink_rate",
        "avg_ear",
        "ear_variance"
    ]
].values

y = df["label"].values

WINDOW = 10

X_sequences = []
y_sequences = []

for i in range(len(X) - WINDOW):

    X_sequences.append(X[i:i+WINDOW])

    y_sequences.append(y[i+WINDOW])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

print(X_sequences.shape)
print(y_sequences.shape)

print("\nLabel Distribution:")
print(Counter(y_sequences))