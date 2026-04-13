import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from step1_load_data import load_data
from step2_preprocessing import preprocess_data
from step3_features import feature_engineering

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Driver Risk Dashboard", layout="wide")

st.title("🚗 Driver Behavior & Accident Risk Dashboard")

# ==============================
# LOAD DATA
# ==============================
#df = load_data("clean_data.csv")
import os
df = load_data(os.path.join(os.path.dirname(__file__), "clean_data.csv"))
df = preprocess_data(df)

st.subheader("📊 Raw Data Preview")
st.dataframe(df.head())

# ==============================
# FEATURE ENGINEERING
# ==============================
X_train, X_test, y_train, y_test = feature_engineering(df)

# ==============================
# TRAIN MODEL
# ==============================
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

st.success("✅ Model Trained Successfully")

# ==============================
# PREDICTIONS
# ==============================
y_pred = model.predict(X_test)
accuracy = (y_pred == y_test).mean()

st.metric("📈 Model Accuracy", f"{accuracy*100:.2f}%")

# ==============================
# RISK SCORE
# ==============================
probs = model.predict_proba(X_test)
risk_scores = probs[:, 1]

st.subheader("⚠️ Risk Score Distribution")
st.bar_chart(pd.DataFrame(risk_scores, columns=["Risk Score"]))

# ==============================
# USER INPUT (LIVE PREDICTION)
# ==============================
st.subheader("🔍 Test Your Driving Input")

accx = st.number_input("AccX", value=0.0)
accy = st.number_input("AccY", value=0.0)
accz = st.number_input("AccZ", value=0.0)
gyrox = st.number_input("GyroX", value=0.0)
gyroy = st.number_input("GyroY", value=0.0)
gyroz = st.number_input("GyroZ", value=0.0)

if st.button("Predict"):

    # Create fake window-like input (simple)
    sample = np.array([[accx, accy, accz, gyrox, gyroy, gyroz] * 3])

    pred = model.predict(sample)
    prob = model.predict_proba(sample)[0][1]

    st.subheader("🚗 Prediction Result")

    if pred[0] == 1:
        st.error(f"Aggressive Driving Detected ⚠️ (Risk: {prob:.2f})")
    else:
        st.success(f"Normal Driving ✅ (Risk: {prob:.2f})")

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.markdown("Made for ML Project 🚀")   