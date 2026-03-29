import joblib
import numpy as np

model = joblib.load("models/xgb_model.pkl")

def predict_fraud(amount):
    data = np.array([[amount]])

    pred = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]

    return pred, round(prob * 100, 2)