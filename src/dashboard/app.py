import streamlit as st
import requests
import json

st.set_page_config(page_title="Agentic MLOps Dashboard", layout="wide")

st.title("Agentic MLOps Log Anomaly Detection")
st.subheader("AI SOC Analyst Agent")

sample_json = """
{
  "Timestamp": -1.188089428,
  "EventId": -0.148888182,
  "A": 0.132934373,
  "C": -0.232214094,
  "G": 0.197388223
}
"""

json_input = st.text_area(
    "Paste X_train Row JSON",
    value=sample_json,
    height=300
)

if st.button("Analyze Log"):

    try:
        payload = json.loads(json_input)

        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

        result = response.json()

        st.subheader("Model Prediction")
        col1, col2, col3 = st.columns(3)

        col1.metric("Prediction", result["prediction"][0])
        col2.metric("Anomaly Score", round(result["anomaly_score"], 3))
        col3.metric("Risk Level", result["risk_level"])

        st.subheader("AI SOC Agent Analysis")

        agent = result["agent_analysis"]

        st.write("**Agent:**", agent["agent"])
        st.write("**Model Used:**", agent["model_used"])
        st.write("**Recommendation:**", agent["recommendation"])
        st.write("**Reason:**", agent["reason"])
        st.write("**Next Action:**", agent["next_action"])

        st.subheader("Full API Response")
        st.json(result)

    except Exception as e:
        st.error(f"Error: {e}")