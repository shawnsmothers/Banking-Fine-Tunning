import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

SAMPLES = {
    "AML suspicious activity reporting": (
        "A bank must file a suspicious activity report within 30 calendar days "
        "when it detects structured deposits designed to avoid reporting thresholds."
    ),
    "KYC beneficial ownership": (
        "Banks shall verify beneficial ownership for legal entity customers "
        "before opening a new account and retain verification records for five years."
    ),
    "Sanctions payment screening": (
        "Banks must screen cross-border wire transfers against applicable sanctions lists "
        "before processing the transaction and escalate potential matches to compliance staff."
    ),
    "Recordkeeping threshold rule": (
        "A financial institution must maintain records for cash transactions exceeding $10,000 "
        "for at least five years from the transaction date."
    ),
    "Enhanced due diligence": (
        "Banks shall apply enhanced due diligence when onboarding politically exposed persons "
        "or customers located in high-risk jurisdictions."
    ),
}

st.set_page_config(page_title="Banking Compliance Interpreter", layout="wide")

st.title("Banking Compliance Policy Interpreter")
st.caption("Adapter-only demo: convert banking regulatory text into structured compliance-control JSON.")

sample_name = st.selectbox("Sample policy", list(SAMPLES.keys()))
policy_text = st.text_area("Regulatory or policy text", value=SAMPLES[sample_name], height=170)

if st.button("Interpret", type="primary"):
    with st.spinner("Interpreting with the fine-tuned LoRA adapter..."):
        try:
            response = httpx.post(
                f"{API_URL}/interpret",
                json={"policy_text": policy_text},
                timeout=180,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            st.error(f"Request failed: {exc}")
        else:
            left, right = st.columns([1, 2])
            with left:
                st.metric("Model", "Fine-tuned LoRA adapter")
                st.metric("Latency", f"{payload['latency_ms']} ms")
                if payload.get("backend_used") != "local_adapter":
                    st.warning(f"Unexpected backend used: {payload.get('backend_used')}")
                if payload.get("notes"):
                    st.info(payload["notes"])
            with right:
                st.json(payload["result"])

with st.expander("API health"):
    try:
        health = httpx.get(f"{API_URL}/health", timeout=10).json()
        st.json(health)
    except Exception as exc:
        st.warning(f"FastAPI service is not reachable yet: {exc}")

