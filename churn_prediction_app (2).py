# -*- coding: utf-8 -*-
"""Customer Churn Prediction - Streamlit app

Same layout as the Walmart Store Sales app: title, sidebar inputs,
a table of the entered features, then the predicted result.

Run:  streamlit run churn_prediction_app.py
Needs: streamlit, pandas, numpy, scikit-learn
"""

import os
import pickle
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

MODEL_PATH = "churn_model.pkl"
CHURN_DAYS = 30  # churn threshold from the notebook (30 days of inactivity)

# Feature names exactly as built in the notebook's user_features table.
# 'event_type' holds the total number of purchases (the notebook never renamed it).
FEATURES = ["recency", "session_count", "event_type", "total_spent"]


# ---------------------------------------------------------------------------
# Training code (same steps as Customer_Churn_Prediction_Project.ipynb)
# ---------------------------------------------------------------------------
def train_model(df: pd.DataFrame) -> dict:
    # Convert event_time to datetime
    df = df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"])

    # Data cleaning / preprocessing
    df.dropna(subset=["user_id"], inplace=True)
    df["category_code"] = df["category_code"].fillna("Unknown")
    df["brand"] = df["brand"].fillna("Unknown")
    df["price"] = df.groupby("category_id")["price"].transform(lambda x: x.fillna(x.median()))
    df.dropna(subset=["category_id"], inplace=True)
    df["user_session"] = df["user_session"].ffill()

    # Churn definition: last activity before (latest date - 30 days)
    latest_date = df["event_time"].max()
    churn_threshold = latest_date - timedelta(days=CHURN_DAYS)
    user_last_activity = df.groupby("user_id")["event_time"].max()

    # User-level features: recency, sessions, purchases, spending
    user_features = df.groupby("user_id").agg({
        "event_time": lambda x: (latest_date - x.max()).days,
        "user_session": "nunique",
        "event_type": lambda x: (x == "purchase").sum(),
        "price": "sum",
    }).rename(columns={
        "event_time": "recency",
        "user_session": "session_count",
        "price": "total_spent",
    })
    user_features["churn"] = (user_last_activity < churn_threshold).astype(int).reindex(user_features.index)

    # Train / test split and Random Forest
    X = user_features[FEATURES]
    y = user_features["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    return {
        "model": model,
        "features": FEATURES,
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred).tolist(),
    }


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as file:
            return pickle.load(file)
    return None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
st.title("🛍️📉🔮 Customer Churn Prediction")

st.sidebar.title("User Input Features")


def user_input_features():
    recency = st.sidebar.number_input("Enter the Recency (days since last activity)", min_value=0, value=10, step=1)
    session_count = st.sidebar.number_input("Enter the number of sessions", min_value=0, value=5, step=1)
    purchases = st.sidebar.number_input("Enter the total purchases", min_value=0, value=1, step=1)
    total_spent = st.sidebar.number_input("Enter the total spending", min_value=0.0, value=100.0)
    dic = {"recency": recency, "session_count": session_count,
           "event_type": purchases, "total_spent": total_spent}
    return pd.DataFrame(dic, index=[0])


result = user_input_features()

# Show the inputs with readable column names
st.write(result.rename(columns={
    "recency": "Recency (days)", "session_count": "Sessions",
    "event_type": "Total purchases", "total_spent": "Total spent"}))

bundle = load_model()

# First run: no saved model yet, so train one from the events dataset
if bundle is None:
    st.warning("No trained model found. Upload the events.csv dataset to train one (one-time step).")
    uploaded = st.file_uploader("Upload events.csv", type="csv")
    if uploaded is not None:
        with st.spinner("Training Random Forest model..."):
            bundle = train_model(pd.read_csv(uploaded))
            with open(MODEL_PATH, "wb") as file:
                pickle.dump(bundle, file)
        st.cache_resource.clear()
        st.success(f"Model trained and saved to {MODEL_PATH}. Accuracy: {bundle['accuracy']:.4f}")
    else:
        st.stop()

model = bundle["model"]
X = result[bundle["features"]]

pred = model.predict(X)
proba = model.predict_proba(X)[0]
churn_prob = proba[list(model.classes_).index(1)] if 1 in model.classes_ else 0.0

st.title("The Predicted result is")
st.write(pred)

if pred[0] == 1:
    st.error(f"⚠️ This customer is likely to CHURN (probability {churn_prob:.0%}).")
else:
    st.success(f"✅ This customer is likely to STAY (churn probability {churn_prob:.0%}).")

# Model details from the notebook's evaluation step
with st.expander("Model performance"):
    st.write(f"Model Accuracy: {bundle['accuracy']:.4f}")
    st.text(bundle["report"])
    st.write("Confusion Matrix")
    st.write(pd.DataFrame(bundle["confusion"]))

with st.expander("Feature importance"):
    st.bar_chart(pd.Series(model.feature_importances_, index=bundle["features"]))
