import html
import json
import pickle
import re
from pathlib import Path

import contractions
import emoji
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

MODEL_DIR = Path(__file__).parent / "saved_models"

st.set_page_config(page_title="COVID-19 Tweet Sentiment")


@st.cache_resource
def load_nlp():
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    stops = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
    return stops, WordNetLemmatizer(), TweetTokenizer()


def preprocess(text):
    # must stay identical to the notebook
    stops, lemmatizer, tokenizer = load_nlp()
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", html.unescape(text))
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("\x92", "'").replace("’", "'")
    text = contractions.fix(text).lower()
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in tokenizer.tokenize(text) if t not in stops]
    return " ".join(lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v")) for t in tokens)


@st.cache_resource
def load_label_encoder():
    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras(filename):
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_DIR / filename)
    with open(MODEL_DIR / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(MODEL_DIR / "sequence_config.json") as f:
        config = json.load(f)
    return model, tokenizer, config["max_len"]


@st.cache_resource
def load_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODEL_DIR / "bert_sentiment_model"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return model, tokenizer


def predict_keras(text, filename):
    from tensorflow.keras.utils import pad_sequences
    model, tokenizer, max_len = load_keras(filename)
    seq = tokenizer.texts_to_sequences([preprocess(text)])
    padded = pad_sequences(seq, maxlen=max_len, padding="pre", truncating="post")
    return model.predict(padded, verbose=0)[0]


def predict_bert(text):
    import torch
    model, tokenizer = load_bert()
    inputs = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].numpy()


st.title("COVID-19 Tweet Sentiment Analysis")

text = st.text_area("Enter a tweet or any text", height=120)
choice = st.selectbox("Choose a model", ["DistilBERT", "LSTM", "Simple RNN"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
        st.stop()

    with st.spinner("Predicting..."):
        if choice == "DistilBERT":
            probs = predict_bert(text)
        else:
            if not preprocess(text):
                st.warning("No usable words left after cleaning. Try a longer text.")
                st.stop()
            filename = "lstm_model.keras" if choice == "LSTM" else "rnn_model.keras"
            probs = predict_keras(text, filename)

    classes = load_label_encoder().classes_
    best = int(np.argmax(probs))

    st.subheader(f"Predicted sentiment: {classes[best]}")
    st.metric("Confidence", f"{probs[best]:.2%}")

    table = pd.DataFrame({"Sentiment": classes, "Probability": probs}).set_index("Sentiment")
    st.bar_chart(table)
    st.dataframe(table.style.format("{:.2%}"))