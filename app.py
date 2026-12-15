"""
app.py - Streamlit web app for the Medical Abstract Classifier
Author : Fariha Imran (FA24-BBD-027)
Run    : streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_text

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"

st.set_page_config(page_title="Medical Abstract Classifier", page_icon="🩺", layout="wide")

CLASS_INFO = {
    "Neoplasms": ("🧬", "Tumours and cancers"),
    "Digestive System Diseases": ("🍽️", "Stomach, liver, intestines and related conditions"),
    "Nervous System Diseases": ("🧠", "Brain, nerves, stroke, seizures"),
    "Cardiovascular Diseases": ("❤️", "Heart and blood-vessel conditions"),
    "General Pathological Conditions": ("🩺", "General disease processes, infections, injuries"),
}

SHORT = {
    "Neoplasms": "Neoplasms",
    "Digestive System Diseases": "Digestive",
    "Nervous System Diseases": "Nervous",
    "Cardiovascular Diseases": "Cardiovascular",
    "General Pathological Conditions": "General Pathological",
}

EXAMPLES = {
    "Cardiovascular": "Catheterization laboratory events and hospital outcome with direct angioplasty "
                      "for acute myocardial infarction. Patients with coronary artery occlusion were treated "
                      "and monitored for cardiogenic shock and hypertension.",
    "Neoplasms": "A randomized trial of adjuvant chemotherapy in patients with metastatic breast carcinoma. "
                 "Tumor response, survival and malignant cell progression were evaluated after treatment.",
    "Nervous system": "Patients with recurrent epileptic seizures and prior stroke underwent neurological "
                      "examination and brain imaging to assess cerebral damage and headache symptoms.",
    "Digestive system": "Chronic hepatitis and liver cirrhosis were associated with gallbladder disease and "
                        "severe gastrointestinal bleeding; endoscopy of the esophagus revealed colitis.",
}


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    with open(MODEL_DIR / "model_metadata.json") as f:
        meta = json.load(f)
    return model, vectorizer, meta


model, vectorizer, meta = load_artifacts()
class_names = {int(k): v for k, v in meta["classes"].items()}

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About this project")
    st.write("**NLP Semester Project** - multiclass text classification of medical abstracts.")
    st.write("**Student:** Fariha Imran  \n**Reg #:** FA24-BBD-027")
    st.divider()
    best = meta["best_model"]
    m = meta["metrics"][best]
    st.subheader("Model")
    st.write(f"**{best}** + TF-IDF (1-2 grams)")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['Accuracy']*100:.1f}%")
    c2.metric("Macro F1", f"{m['F1-score (macro)']*100:.1f}%")
    st.caption(f"Trained on {meta['n_train']:,} abstracts, tested on {meta['n_test']:,} unseen abstracts.")
    st.divider()
    st.subheader("Categories")
    for name, (icon, desc) in CLASS_INFO.items():
        st.write(f"{icon} **{name}**  \n<small>{desc}</small>", unsafe_allow_html=True)

# --------------------------------------------------------------------- main
st.title("🩺 Medical Abstract Classifier")
st.write("Paste the text of a medical research abstract and the model will predict which "
         "**disease category** it belongs to, with a confidence score for every category.")

if "text_input" not in st.session_state:
    st.session_state["text_input"] = ""

st.write("**Try an example:**")
cols = st.columns(len(EXAMPLES) + 1)
for col, (label, txt) in zip(cols, EXAMPLES.items()):
    if col.button(label, width="stretch"):
        st.session_state["text_input"] = txt
if cols[-1].button("Clear", width="stretch"):
    st.session_state["text_input"] = ""

text = st.text_area("Abstract text", key="text_input", height=220,
                    placeholder="Paste a medical abstract here (at least a couple of sentences)...")
predict = st.button("🔍 Predict category", type="primary")

if predict:
    n_words = len(text.split())
    if n_words == 0:
        st.warning("Please enter some text first.")
    elif n_words < 8:
        st.warning("The text is very short - please enter at least a couple of sentences for a reliable prediction.")
    else:
        cleaned = clean_text(text)
        if not cleaned:
            st.warning("No usable words were found after cleaning. Please enter normal English text.")
        else:
            X = vectorizer.transform([cleaned])
            if X.nnz == 0:
                st.warning("None of the words in this text are known to the model's vocabulary. "
                           "Try a medical abstract.")
            else:
                proba = model.predict_proba(X)[0]
                classes = [class_names[int(c)] for c in model.classes_]
                order = proba.argsort()[::-1]
                top, conf = classes[order[0]], float(proba[order[0]])
                icon, desc = CLASS_INFO[top]

                left, right = st.columns([1, 1.2])
                with left:
                    st.subheader("Predicted category")
                    st.success(f"{icon}  **{top}**")
                    st.caption(desc)
                    st.metric("Confidence", f"{conf*100:.1f}%")
                    if conf < 0.5:
                        st.info("Confidence is low - the abstract may touch several categories "
                                "or fall outside the topics the model was trained on.")
                    second = classes[order[1]]
                    st.write(f"Second most likely: **{second}** ({proba[order[1]]*100:.1f}%)")
                with right:
                    st.subheader("Probability for each category")
                    chart = pd.DataFrame({"Category": [SHORT[c] for c in classes], "Probability": proba}).sort_values("Probability")
                    st.bar_chart(chart.set_index("Category"), horizontal=True, color="#1b7f79")
                    table = pd.DataFrame({"Category": [classes[i] for i in order],
                                          "Probability": [f"{proba[i]*100:.2f}%" for i in order]})
                    st.dataframe(table, hide_index=True, width="stretch")

                with st.expander("See how the text was pre-processed"):
                    st.write("**Cleaned text** (lower-cased, punctuation/numbers/stop-words removed, stemmed):")
                    st.code(cleaned[:1500] + (" ..." if len(cleaned) > 1500 else ""), language=None)

st.divider()
st.caption("Educational project - predictions are made by a machine-learning model and must not be used "
           "for medical decisions.")
