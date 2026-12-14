import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detector")
st.title("Credit Card Fraud Detector")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()
file = st.file_uploader("Upload a transactions CSV (same columns as sample.csv)", type="csv")
threshold = st.slider("Flag as fraud when the model score is at least", 0.05, 0.95, 0.50, 0.05)

data = pd.read_csv(file if file else "sample.csv")
if not file:
    st.caption("Showing the built-in sample. Upload a file to score your own.")

missing = [c for c in model.feature_names_in_ if c not in data.columns]
if missing:
    st.error(f"The file is missing these columns: {', '.join(missing)}")
    st.stop()

data["fraud_score"] = model.predict_proba(data[model.feature_names_in_])[:, 1]
flagged = data[data["fraud_score"] >= threshold].sort_values("fraud_score", ascending=False)

left, right = st.columns(2)
left.metric("Transactions checked", len(data))
right.metric("Flagged as fraud", len(flagged))
st.dataframe(flagged[["fraud_score", "Time", "Amount"]], hide_index=True)
st.download_button("Download all scores", data.to_csv(index=False), "scores.csv")
