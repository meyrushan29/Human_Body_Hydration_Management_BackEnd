# backend/main.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import requests
from tensorflow.keras.models import load_model

app = FastAPI(title="Hydration LSTM Backend")

# =========================
# 1. LOAD ARTIFACTS
# =========================
MODEL_DIR = "models"

lstm_model = load_model(f"{MODEL_DIR}/lstm_hydration_model.h5", compile=False)
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
num_cols = joblib.load(f"{MODEL_DIR}/num_cols.pkl")
cat_cols = joblib.load(f"{MODEL_DIR}/cat_cols.pkl")
df_cat_columns = joblib.load(f"{MODEL_DIR}/df_cat_columns.pkl")
num_medians = joblib.load(f"{MODEL_DIR}/num_medians.pkl")
cat_most_frequent = joblib.load(f"{MODEL_DIR}/cat_most_frequent.pkl")
SEQ_LEN = joblib.load(f"{MODEL_DIR}/seq_len.pkl")

features_dim = len(num_cols) + len(df_cat_columns)

# =========================
# 2. WEATHER API CONFIG
# =========================

# Your real OpenWeather API key
WEATHER_API_KEY = "2bad72ca2d64c45695d213d266c62aee"

def get_weather(lat: float, lon: float):
    """
    Fetch current temperature (°C) and humidity (%) from OpenWeather API
    using latitude and longitude.
    """
    if not WEATHER_API_KEY:
        raise RuntimeError("Please set your OpenWeather API key in WEATHER_API_KEY.")

    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric"
    )
    try:
        resp = requests.get(url, timeout=10)
    except requests.RequestException as e:
        raise RuntimeError(f"Weather API request failed: {e}")

    if resp.status_code != 200:
        raise RuntimeError(f"Weather API error: {resp.status_code} - {resp.text}")

    data = resp.json()
    main = data.get("main", {})
    temp = main.get("temp", None)
    humidity = main.get("humidity", None)

    if temp is None or humidity is None:
        raise RuntimeError("Weather API did not return temp/humidity.")

    return float(temp), float(humidity)

# =========================
# 3. INPUT SCHEMA
# =========================

class UserInput(BaseModel):
    age: int
    gender: str
    weight_kg: float
    height_cm: float
    water_intake_l: float          # current intake in liters (e.g. 0.3 for 300ml)
    steps_per_day: float
    exercise_minutes: float
    swapt: str                     # "Yes"/"No"
    urinate: str                   # "Yes"/"No"
    urine_color: str               # "Clear"/"Yellow"/"Dark Yellow"/etc.
    latitude: float                # from device GPS
    longitude: float               # from device GPS
    seven_day_avg_intake: float    # weekly avg intake in L (use 1.5 if unknown)
    hour: int                      # current hour (0–23)

# =========================
# 4. SUGGESTION LOGIC
# =========================

def personalised_suggestions_from_prob(prob, urine_color, temp, ex_minutes, hour):
    suggestions = []

    # Base risk level
    if prob >= 0.7:
        risk_level = "HIGH"
        suggestions.append(
            "You are at HIGH hydration risk. Increase water intake and monitor your urine color."
        )
    elif prob >= 0.4:
        risk_level = "MODERATE"
        suggestions.append(
            "You are at MODERATE hydration risk. Try to drink more regularly in the next few hours."
        )
    else:
        risk_level = "LOW"
        suggestions.append(
            "Your hydration risk is LOW. Maintain your current hydration behavior."
        )

    # Urine color
    if urine_color == "Dark Yellow":
        suggestions.append(
            "Your urine color is dark yellow, indicating possible dehydration. Drink more water soon."
        )
    elif urine_color == "Yellow":
        suggestions.append(
            "Your urine is yellow. Keep an eye on your intake and drink steadily."
        )

    # Weather
    if temp is not None and temp > 30:
        suggestions.append(
            "It is hot today. Increase your fluid intake to avoid heat stress."
        )

    # Exercise
    if ex_minutes is not None and ex_minutes > 20:
        suggestions.append(
            "You have exercised today. Rehydrate properly after activity."
        )

    # Time of day
    if hour < 10:
        suggestions.append(
            "Try to start your morning with at least one glass of water."
        )

    return risk_level, suggestions

# =========================
# 5. HELPER: RISK ESTIMATION IF MODEL HAS SINGLE OUTPUT
# =========================

def estimate_risk_from_intake(next3h_ml: float) -> float:
    """
    Heuristic: if predicted intake for next 3h is low, risk is high.
    Assume ~600 ml over 3h is 'good'.
    """
    recommended_3h_ml = 600.0
    x = (recommended_3h_ml - next3h_ml) / 200.0  # more negative x -> more water -> lower risk
    prob = 1.0 / (1.0 + np.exp(-x))
    # clamp to [0, 1]
    return float(max(0.0, min(1.0, prob)))

def make_model_prediction(X_seq):
    """
    Handle both:
    - single-output models
    - two-output models [regression, classification]
    """
    pred = lstm_model.predict(X_seq, verbose=0)

    # Case 1: multi-output model = list of arrays
    if isinstance(pred, list):
        if len(pred) == 2:
            reg_pred, cls_pred = pred
            next3h_ml = float(reg_pred[0][0])
            risk_prob = float(cls_pred[0][0])
        else:
            # Take first as regression and estimate risk
            reg_pred = pred[0]
            next3h_ml = float(reg_pred[0][0])
            risk_prob = estimate_risk_from_intake(next3h_ml)

    # Case 2: single array output
    else:
        arr = np.array(pred)
        if arr.ndim == 2 and arr.shape[1] == 1:
            # Single regression output
            next3h_ml = float(arr[0][0])
            risk_prob = estimate_risk_from_intake(next3h_ml)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            # Two values in one vector: [reg, risk]
            next3h_ml = float(arr[0][0])
            risk_prob = float(arr[0][1])
        else:
            raise RuntimeError(f"Unexpected model output shape: {arr.shape}")

    # clamp prob to [0, 1]
    risk_prob = max(0.0, min(1.0, risk_prob))
    return next3h_ml, risk_prob

# =========================
# 6. PREPARE SEQUENCE FOR NEW USER (NO HISTORY)
# =========================

def prepare_sequence_for_new_user_first_time(user_dict: dict):
    """
    Build a fake sequence of length SEQ_LEN by repeating the same row.
    This is used for first-time users without history.
    """
    # Basic BMI safety check
    height_m = user_dict["height_cm"] / 100 if user_dict["height_cm"] > 0 else 1.0

    temp_df = pd.DataFrame([{
        "Age": user_dict["age"],
        "Weight[Kg]": user_dict["weight_kg"],
        "Height[Cm]": user_dict["height_cm"],
        "BMI": user_dict["weight_kg"] / (height_m ** 2),
        "Water Intake (Liters/day)": user_dict["water_intake_l"],
        "Steps/Day": user_dict["steps_per_day"],
        "Exercise Minutes/Day": user_dict["exercise_minutes"],
        "Temperature (°C)": user_dict["temperature_c"],
        "Humidity (%)": user_dict["humidity_percent"],
        "7day_avg_intake": user_dict["seven_day_avg_intake"],
        "Hour": user_dict["hour"],
        "Gender": user_dict["gender"],
        "Swapt": user_dict["swapt"],
        "Urinate": user_dict["urinate"],
        "Urine Color": user_dict["urine_color"],
    }])

    # Fill numeric missing using medians from training
    for col in num_cols:
        if col not in temp_df.columns:
            temp_df[col] = num_medians[col]
        temp_df[col] = temp_df[col].fillna(num_medians[col])

    # Fill categorical missing using most frequent from training
    for col in cat_cols:
        if col not in temp_df.columns:
            temp_df[col] = cat_most_frequent[col]
        temp_df[col] = temp_df[col].fillna(cat_most_frequent[col])

    # One-hot encode
    temp_cat = pd.get_dummies(temp_df[cat_cols], drop_first=True)

    # Align with training cat columns
    missing_cols = set(df_cat_columns) - set(temp_cat.columns)
    for c in missing_cols:
        temp_cat[c] = 0

    # Extra safety: drop unknown extra cols
    temp_cat = temp_cat[df_cat_columns]

    # Numeric part
    temp_num = temp_df[num_cols]

    # Combine
    X_row = pd.concat([temp_num, temp_cat], axis=1)

    # Scale
    X_scaled = scaler.transform(X_row)

    # Repeat to form sequence for LSTM
    seq = np.repeat(X_scaled, SEQ_LEN, axis=0)
    seq = seq.reshape(1, SEQ_LEN, X_scaled.shape[1])
    return seq

# =========================
# 7. API ENDPOINTS
# =========================

@app.get("/")
def root():
    return {"message": "Hydration LSTM backend is running ✅"}

@app.post("/predict")
def predict(user_input: UserInput):
    # Convert Pydantic object to dict
    user_dict = user_input.dict()

    # 1) Get weather: temperature & humidity from latitude, longitude
    try:
        temp_c, humidity_percent = get_weather(
            user_dict["latitude"], user_dict["longitude"]
        )
    except Exception as e:
        # Also print to console for debugging
        print(f"[ERROR] Weather fetch failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch weather data: {e}"
        )

    # 2) Attach to user_dict for model
    user_dict["temperature_c"] = temp_c
    user_dict["humidity_percent"] = humidity_percent

    # 3) Prepare sequence for LSTM
    try:
        X_seq = prepare_sequence_for_new_user_first_time(user_dict)
    except Exception as e:
        print(f"[ERROR] Sequence preparation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to prepare input sequence: {e}"
        )

    # 4) Predict with LSTM model (robust to different output formats)
    try:
        next3h_ml, risk_prob = make_model_prediction(X_seq)
    except Exception as e:
        print(f"[ERROR] Model prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {e}"
        )

    # 5) Generate personalised suggestions
    risk_level, suggestions = personalised_suggestions_from_prob(
        risk_prob,
        user_dict["urine_color"],
        temp_c,
        user_dict["exercise_minutes"],
        user_dict["hour"]
    )

    # 6) Return response
    return {
        "next_3h_water_intake_ml": round(next3h_ml, 1),
        "risk_probability": round(risk_prob, 3),
        "risk_level": risk_level,
        "temperature_c": round(temp_c, 1),
        "humidity_percent": round(humidity_percent, 1),
        "suggestions": suggestions
    }
