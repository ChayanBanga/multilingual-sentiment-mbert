import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import requests

# Page config
st.set_page_config(
    page_title="Multilingual Sentiment Analyzer",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 Multilingual Sentiment Analyzer")
st.markdown("Powered by fine-tuned mBERT — works in 100+ languages")

# Load model
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("Chayan123banga/multilingual-sentiment-mbert")
    model = AutoModelForSequenceClassification.from_pretrained("Chayan123banga/multilingual-sentiment-mbert")
    model.eval()
    return tokenizer, model

with st.spinner("Loading model..."):
    tokenizer, model = load_model()

# Prediction function
def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item() * 100
    return pred, confidence

# ── Section 1: Custom Text ──
st.header("📝 Analyze Your Text")
user_input = st.text_area("Enter text in any language:", height=100)

if st.button("Analyze", type="primary"):
    if user_input.strip():
        pred, confidence = predict(user_input)
        if pred == 1:
            st.success(f"✅ POSITIVE — {confidence:.1f}% confident")
        else:
            st.error(f"❌ NEGATIVE — {confidence:.1f}% confident")
    else:
        st.warning("Please enter some text!")

st.divider()


# ── Section 2: Live News ──

st.header("📰 Live News Sentiment")

@st.cache_resource
def load_news_model():
    return pipeline("sentiment-analysis",
                    model="cardiffnlp/twitter-xlm-roberta-base-sentiment")

@st.cache_data(ttl=1800)
def get_news(topic, key):
    r = requests.get(
        "https://newsdata.io/api/1/latest",
        params={"apikey": key, "qInTitle": topic, "language": "en"},
        timeout=15,
    )
    r.raise_for_status()
    return r.json().get("results", [])

key = st.secrets.get("NEWSDATA_API_KEY", "")
topic = st.text_input("Enter news topic:", value="artificial intelligence")

if st.button("Fetch & Analyze News"):
    if not key:
        st.error("Add NEWSDATA_API_KEY to Streamlit secrets.")
        st.stop()
    try:
        with st.spinner("Fetching and analyzing..."):
            articles = get_news(topic, key)
            # remove duplicate headlines
            unique = list({a["title"].lower(): a for a in articles if a.get("title")}.values())
            results = load_news_model()([a["title"] for a in unique]) if unique else []
    except requests.RequestException:
        st.error("Couldn't fetch news. Check your key or try again later.")
        st.stop()

    if not unique:
        st.info("No articles found. Try a broader topic.")
        st.stop()

    counts = {"positive": 0, "neutral": 0, "negative": 0}
    icons = {"positive": "🟢", "neutral": "⚪", "negative": "🔴"}
    for a, res in zip(unique, results):
        label = res["label"].lower()
        counts[label] += 1
        with st.container(border=True):
            st.markdown(f"{icons[label]} **{label.title()}** ({res['score']:.0%})")
            st.write(a["title"])
            if a.get("link"):
                st.link_button("Read article", a["link"])

    for col, (name, n) in zip(st.columns(3), counts.items()):
        col.metric(name.title(), n)

st.divider()
st.caption("Text box: fine-tuned mBERT | News: XLM-RoBERTa (positive/neutral/negative)")
