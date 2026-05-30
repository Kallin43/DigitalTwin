import pandas as pd
import numpy as np
#import joblib

#from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

# Load dataset
df = pd.read_csv("data.csv")

X = df[
    [
        "blink_rate",
        "avg_ear",
        "ear_variance"
    ]
].values

#scaler = StandardScaler()

#X = scaler.fit_transform(X)

#joblib.dump(
    #scaler,
    #"lstm_scaler.pkl"
#)

y = df["label"].values

WINDOW = 10

X_sequences = []
y_sequences = []

for i in range(len(X) - WINDOW):

    X_sequences.append(X[i:i+WINDOW])

    y_sequences.append(y[i+WINDOW])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y_sequences)

y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X_sequences,
    y_categorical,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(
    LSTM(
        32,
        input_shape=(WINDOW, 3)
    )
)

model.add(
    Dense(
        3,
        activation="softmax"
    )
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_test, y_test)
)

# Save model
model.save("lstm_fatigue_model.keras")

print(dict(enumerate(encoder.classes_)))

print("Model saved!")