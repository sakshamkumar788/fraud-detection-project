import streamlit as st
import pandas as pd
import pickle

st.title("Credit Card Fraud Detector")
st.write("Click below to test the model on a real transaction it has never seen before.")

with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

samples = pd.read_csv("test_samples.csv")
feature_cols = [c for c in samples.columns if c not in ["Class", "Real_Amount"]]

if "correct" not in st.session_state:
    st.session_state.correct = 0
    st.session_state.total = 0

if st.button("Test a Random Transaction"):
    row = samples.sample(1)
    actual = row["Class"].values[0]
    input_data = row[feature_cols]

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.session_state.total += 1
    if prediction == actual:
        st.session_state.correct += 1

    st.write(f"**Actual label:** {'Fraud' if actual == 1 else 'Normal'}")

    if prediction == 1:
        st.error(f"⚠️ Model predicted: FRAUD ({probability:.2%} confidence)")
        st.write(f"**Transaction Amount:** ₹{row['Real_Amount'].values[0]:.2f}")
        st.write("*(Amount and time are shown in scaled form; the other 28 features are anonymized transaction patterns the model also uses, but are not human-interpretable individually.)*")
    else:
        st.success(f"✅ Model predicted: Normal ({1-probability:.2%} confidence)")

    st.write(f"**Running accuracy this session:** {st.session_state.correct}/{st.session_state.total}")