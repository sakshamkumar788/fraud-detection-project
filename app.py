import streamlit as st
import pandas as pd
import pickle

st.title("Credit Card Fraud Detector")
st.write("Enter transaction details below to check the fraud risk.")

with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0)
time = st.number_input("Transaction Time (seconds since first transaction in dataset)", min_value=0.0, value=50000.0)

st.write("Adjust the PCA features if you want (defaults are 0 = average transaction):")
v_features = []
cols = st.columns(4)
for i in range(1, 29):
    with cols[i % 4]:
        v = st.number_input(f"V{i}", value=0.0, format="%.3f", key=f"v{i}")
        v_features.append(v)

if st.button("Check Transaction"):
    input_data = pd.DataFrame([v_features + [amount, time]],
                               columns=[f"V{i}" for i in range(1, 29)] + ["Amount_scaled", "Time_scaled"])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Likely FRAUD — probability: {probability:.2%}")
    else:
        st.success(f"✅ Likely Normal — fraud probability: {probability:.2%}")