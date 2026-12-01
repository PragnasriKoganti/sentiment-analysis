"""
Streamlit UI for the Sentiment Analysis Project
Run with: streamlit run app.py
"""

import json
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------- Config ----------
MODEL_DIR = "model/distilbert-sentiment"
BI_REPORT_PATH = "reports/bi_report.json"
CHART_PATH = "reports/sentiment_chart.png"

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")


# ---------- Load model (cached so it only loads once) ----------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def predict_sentiment(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

    # Adjust these labels if your model's label order is different.
    # Check model/distilbert-sentiment/config.json -> id2label
    labels = model.config.id2label if hasattr(model.config, "id2label") else {0: "Negative", 1: "Positive"}
    pred_id = int(torch.argmax(probs))
    return labels[pred_id], float(probs[pred_id]), {labels[i]: float(probs[i]) for i in range(len(probs))}


# ---------- Sidebar navigation ----------
st.sidebar.title("📊 Sentiment Analysis")
page = st.sidebar.radio("Go to", ["Predict Sentiment", "Business Intelligence Report"])

# ---------- Page 1: Predict Sentiment ----------
if page == "Predict Sentiment":
    st.title("💬 Sentiment Prediction")
    st.write("Enter text below to analyze its sentiment using the fine-tuned DistilBERT model.")

    if not Path(MODEL_DIR).exists():
        st.error(
            f"Model folder not found at `{MODEL_DIR}`. "
            "Make sure `model.safetensors` is downloaded and placed there "
            "(see the README for the download link)."
        )
    else:
        text_input = st.text_area("Enter text", height=150, placeholder="Type or paste a sentence here...")

        if st.button("Analyze Sentiment", type="primary"):
            if text_input.strip() == "":
                st.warning("Please enter some text first.")
            else:
                with st.spinner("Analyzing..."):
                    tokenizer, model = load_model()
                    label, confidence, all_scores = predict_sentiment(text_input, tokenizer, model)

                st.subheader("Result")
                col1, col2 = st.columns(2)
                with col1:
                    if label.lower() == "positive":
                        st.success(f"**{label}** ({confidence:.1%} confidence)")
                    elif label.lower() == "negative":
                        st.error(f"**{label}** ({confidence:.1%} confidence)")
                    else:
                        st.info(f"**{label}** ({confidence:.1%} confidence)")

                with col2:
                    st.bar_chart(all_scores)

# ---------- Page 2: BI Report ----------
elif page == "Business Intelligence Report":
    st.title("📈 Business Intelligence Report")

    report_path = Path(BI_REPORT_PATH)
    chart_path = Path(CHART_PATH)

    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)

        st.subheader("Summary")
        # Display top-level metrics if the JSON has simple key-value pairs
        if isinstance(report_data, dict):
            simple_items = {k: v for k, v in report_data.items() if isinstance(v, (str, int, float))}
            if simple_items:
                cols = st.columns(len(simple_items))
                for col, (key, value) in zip(cols, simple_items.items()):
                    col.metric(key.replace("_", " ").title(), value)

        st.subheader("Full Report Data")
        st.json(report_data)
    else:
        st.warning(f"No report found at `{BI_REPORT_PATH}`. Run `03_business_intelligence_report.py` first.")

    if chart_path.exists():
        st.subheader("Sentiment Chart")
        st.image(str(chart_path), use_container_width=True)
    else:
        st.warning(f"No chart image found at `{CHART_PATH}`.")
