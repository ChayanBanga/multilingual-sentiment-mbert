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


# ── Section 2: Movie Reviews ──
st.header("🎬 Movie Review Sentiment")
key = st.secrets.get("TMDB_API_KEY", "")

def tmdb(path, **params):
    r = requests.get(f"https://api.themoviedb.org/3/{path}",
                     params={"api_key": key, **params}, timeout=15)
    r.raise_for_status()
    return r.json().get("results", [])

name = st.text_input("Enter a movie name:", value="Inception")

if st.button("Analyze Reviews"):
    if not key:
        st.error("Add TMDB_API_KEY to Streamlit secrets.")
        st.stop()
    try:
        movies = tmdb("search/movie", query=name)
        reviews = tmdb(f"movie/{movies[0]['id']}/reviews") if movies else []
    except requests.RequestException:
        st.error("Couldn't reach TMDB. Check your key and try again.")
        st.stop()

    if not reviews:
        st.info("No movie or reviews found. Try another title.")
        st.stop()

    st.subheader(f"{movies[0]['title']} ({movies[0].get('release_date', '')[:4]})")
    positive = 0
    for rev in reviews[:10]:
        pred, confidence = predict(rev["content"])
        positive += int(pred == 1)
        label = "✅ Positive" if pred == 1 else "❌ Negative"
        with st.expander(f"{label} ({confidence:.1f}%) by {rev['author']}"):
            st.write(rev["content"])

    total = len(reviews[:10])
    st.metric("Positive reviews", f"{positive} of {total}")

st.divider()
st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

