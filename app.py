import pandas as pd
import streamlit as st
from src.data_loader import ROOT, DATA
from src.predict import FraudPredictor

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("Credit Card Fraud Detection")
st.caption("Local research dashboard • Random Forest • No AWS or retraining")
page = st.sidebar.radio("Navigation", ["Overview", "Prediction", "Performance", "Methodology"])

@st.cache_resource
def predictor():
    return FraudPredictor()

@st.cache_data
def historical(path, modified):
    return pd.read_csv(path)

if page == "Overview":
    st.write("Supervised binary classification of anonymized historical transactions.")
    for col, label, value in zip(st.columns(3), ["Transactions", "Fraud cases", "Features"], ["284,807", "492", "30"]):
        col.metric(label, value)
    st.info("Choose Prediction to select a historical test transaction or upload a compatible CSV.")
elif page == "Prediction":
    st.warning("Educational use only. Inputs require original compatible PCA features V1–V28, Time and Amount. Scores are not calibrated guarantees.")
    mode = st.radio("Input", ["Historical test transaction", "CSV upload"])
    frame = None
    if mode == "Historical test transaction":
        path = DATA / "test.csv"
        if not path.exists():
            st.info("Run python prepare_data.py from the project root first.")
        else:
            data = historical(str(path), path.stat().st_mtime_ns)
            idx = st.number_input("Test row (zero-based)", min_value=0, max_value=len(data)-1, step=1)
            frame = data.iloc[[int(idx)]]
            st.dataframe(frame.drop(columns=["Class"], errors="ignore"))
    else:
        upload = st.file_uploader("Compatible CSV", type="csv")
        if upload is not None:
            try:
                frame = pd.read_csv(upload)
                st.dataframe(frame.head())
            except Exception as exc:
                st.error(str(exc))
    if frame is not None:
        try:
            engine = predictor()
            st.caption(f"Fixed decision threshold: {engine.threshold:.16g}")
            result = engine.predict(frame)
            count = int(result.Predicted_Class.sum())
            for col, label, value in zip(st.columns(3), ["Transactions", "Predicted legitimate", "Flagged"], [len(result), len(result)-count, count]):
                col.metric(label, value)
            cols = ["Time", "Amount", "Fraud_Score", "Predicted_Class", "Prediction"]
            if "Class" in result:
                cols.append("Class")
            st.dataframe(result[cols])
            st.download_button("Download predictions", result.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
elif page == "Performance":
    st.subheader("Frozen model: historical holdout results")
    p = ROOT / "results"
    metrics = pd.read_csv(p / "phase7/final_test_metrics.csv")
    st.dataframe(metrics, hide_index=True)
    st.write("37 of 52 fraud cases detected; 5 false alarms and 15 missed fraud cases.")
    st.bar_chart(pd.read_csv(p / "phase7/validation_vs_test.csv").set_index("Metric"))
    st.subheader("Model comparison")
    st.dataframe(pd.read_csv(p / "phase5/initial_model_comparison.csv"), hide_index=True)
    st.dataframe(pd.read_csv(p / "phase6/tuned_model_comparison.csv"), hide_index=True)
    st.subheader("Impurity-based feature importance")
    st.bar_chart(pd.read_csv(p / "phase7/feature_importance.csv").head(10).set_index("Feature"))
else:
    st.markdown((ROOT / "docs/methodology.md").read_text())
