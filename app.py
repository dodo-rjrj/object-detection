import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import time

# =========================
# CONFIG
# =========================

IMG_SIZE = 224

CLASSES = [
    "airplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "casque", "cat", "chair", "chairs_table",
    "cow", "dog", "man", "motorcycle", "plant",
    "sheep", "sofa", "souris", "train", "tv"
]

CONFIDENCE_THRESHOLD = 70

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Object Detection — IA",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# =========================
# CSS
# =========================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    background-color: #0d1f2d !important;
    color: #c8b89a !important;
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background-color: #0d1f2d !important;
}

.main .block-container {
    padding: 0 2rem 5rem;
    max-width: 860px;
}

/* HEADER */
.header-bar {
    background: #0a1a27;
    border-bottom: 1px solid #1e3448;
    padding: 1rem 2rem;
    margin: 0 -2rem 3rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.header-label {
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #b8975a;
    font-weight: 500;
    margin-bottom: 0.3rem;
}

.header-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 38px;
    font-weight: 600;
    color: #e8d5b7;
    letter-spacing: -0.5px;
    line-height: 1;
}

.header-title em {
    font-style: italic;
    color: #b8975a;
}

.header-meta {
    text-align: right;
    font-size: 11px;
    color: #3a5a73;
    line-height: 1.8;
    letter-spacing: 0.5px;
}

/* INTRO SECTION */
.intro-section {
    background: #0a1a27;
    border: 1px solid #1e3448;
    border-left: 3px solid #b8975a;
    border-radius: 4px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 2.5rem;
}

.intro-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 18px;
    font-weight: 600;
    color: #e8d5b7;
    margin-bottom: 0.6rem;
    letter-spacing: 0.3px;
}

.intro-text {
    font-size: 13px;
    color: #5a7a93;
    line-height: 1.8;
}

.intro-text strong {
    color: #b8975a;
    font-weight: 500;
}

/* STATS ROW */
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: #1e3448;
    border: 1px solid #1e3448;
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 2.5rem;
}

.stat-item {
    background: #0a1a27;
    padding: 1.1rem 1rem;
    text-align: center;
}

.stat-val {
    font-family: 'Cormorant Garamond', serif;
    font-size: 24px;
    font-weight: 600;
    color: #b8975a;
    line-height: 1;
    margin-bottom: 0.3rem;
}

.stat-key {
    font-size: 9px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #3a5a73;
}

/* SECTION TITLE */
.section-label {
    font-size: 9px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #3a5a73;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1e3448;
}

/* MODE SELECTOR */
.stRadio > div {
    display: flex;
    gap: 12px;
    flex-direction: row !important;
}

.stRadio > div > label {
    flex: 1;
    background: #0a1a27 !important;
    border: 1px solid #1e3448 !important;
    border-radius: 6px !important;
    padding: 1rem 1.25rem !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    color: #5a7a93 !important;
    font-size: 13px !important;
}

.stRadio > div > label:hover {
    border-color: #b8975a55 !important;
    color: #c8b89a !important;
}

.stRadio > div > label[data-baseweb="radio"] {
    border-color: #b8975a !important;
    color: #e8d5b7 !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: #0a1a27 !important;
    border: 1px dashed #1e3448 !important;
    border-radius: 6px !important;
    padding: 1rem !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: #b8975a55 !important;
}

/* CAMERA */
[data-testid="stCameraInput"] > div {
    background: #0a1a27 !important;
    border: 1px solid #1e3448 !important;
    border-radius: 6px !important;
}

/* BUTTONS */
.stButton > button {
    background: transparent !important;
    border: 1px solid #1e3448 !important;
    color: #5a7a93 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border-radius: 4px !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    border-color: #b8975a55 !important;
    color: #b8975a !important;
}

.stButton > button[kind="primary"] {
    background: #b8975a !important;
    border-color: #b8975a !important;
    color: #0a1a27 !important;
    font-weight: 600 !important;
}

.stButton > button[kind="primary"]:hover {
    background: #a8874a !important;
    border-color: #a8874a !important;
}

/* IMAGE */
[data-testid="stImage"] img {
    border-radius: 6px;
    border: 1px solid #1e3448;
}

/* RESULT CARD */
.result-card {
    background: #0a1a27;
    border: 1px solid #1e3448;
    border-radius: 6px;
    padding: 1.75rem;
    margin-top: 1.5rem;
    position: relative;
    overflow: hidden;
}

.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #b8975a, #5a7a93);
}

.result-grid {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 1.25rem;
}

.result-label-key {
    font-size: 9px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #3a5a73;
    margin-bottom: 0.4rem;
}

.result-label-val {
    font-family: 'Cormorant Garamond', serif;
    font-size: 36px;
    font-weight: 600;
    color: #e8d5b7;
    letter-spacing: -0.5px;
    text-transform: capitalize;
}

.result-conf-key {
    font-size: 9px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #3a5a73;
    text-align: right;
    margin-bottom: 0.4rem;
}

.result-conf-val {
    font-family: 'Cormorant Garamond', serif;
    font-size: 36px;
    font-weight: 600;
    text-align: right;
    letter-spacing: -0.5px;
}

.conf-high { color: #7ab87a; }
.conf-mid  { color: #b8975a; }
.conf-low  { color: #b85a5a; }

.conf-bar-bg {
    height: 2px;
    background: #1e3448;
    border-radius: 1px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}

.conf-bar-fill {
    height: 100%;
    border-radius: 1px;
}

/* TOP PREDS */
.top-pred-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0;
    border-bottom: 1px solid #1e3448;
}

.top-pred-row:last-child {
    border-bottom: none;
}

.top-pred-name {
    font-size: 13px;
    color: #c8b89a;
    text-transform: capitalize;
}

.top-pred-score {
    font-family: 'Cormorant Garamond', serif;
    font-size: 15px;
    color: #b8975a;
}

/* CLASSES */
.classes-wrap {
    margin-top: 2.5rem;
    padding-top: 1.5rem;
    border-top: 1px solid #1e3448;
}

.class-tag {
    display: inline-block;
    font-size: 10px;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 3px 10px;
    border: 1px solid #1e3448;
    border-radius: 3px;
    color: #3a5a73;
    margin: 3px;
    background: #0a1a27;
}

/* ALERTS */
div[data-testid="stAlert"] {
    background: #0a1a27 !important;
    border: 1px solid #1e3448 !important;
    border-left: 3px solid #b8975a !important;
    color: #5a7a93 !important;
    border-radius: 4px !important;
}

/* SUCCESS */
div[data-testid="stAlert"][data-type="success"] {
    border-left-color: #7ab87a !important;
}

/* SPINNER */
.stSpinner > div {
    border-top-color: #b8975a !important;
}

/* HIDE streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

hr { border-color: #1e3448 !important; }
</style>
""", unsafe_allow_html=True)


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")


# =========================
# PREDICT
# =========================

def predict(image, model):
    if image is None:
        return "Invalid image", 0, np.zeros(len(CLASSES))
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = np.array(img, dtype=np.float32)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(pred))
    conf = round(float(pred[idx]) * 100, 1)
    label = "Unknown" if conf < CONFIDENCE_THRESHOLD else CLASSES[idx]
    return label, conf, pred


def get_top_predictions(pred, top=3):
    top_indices = np.argsort(pred)[-top:][::-1]
    return [(CLASSES[i], round(float(pred[i]) * 100, 1)) for i in top_indices]


# =========================
# RENDER RESULT
# =========================

def render_result(label, conf, top_preds):
    conf_class = "conf-high" if conf >= 75 else "conf-mid" if conf >= 50 else "conf-low"
    bar_color = "#7ab87a" if conf >= 75 else "#b8975a" if conf >= 50 else "#b85a5a"

    top_rows = ""
    for cls, score in top_preds:
        top_rows += f"""
        <div class="top-pred-row">
            <span class="top-pred-name">{cls}</span>
            <span class="top-pred-score">{score}%</span>
        </div>"""

    st.markdown(f"""
    <div class="result-card">
        <div class="result-grid">
            <div>
                <div class="result-label-key">Objet detecte</div>
                <div class="result-label-val">{label}</div>
            </div>
            <div>
                <div class="result-conf-key">Confiance</div>
                <div class="result-conf-val {conf_class}">{conf}%</div>
            </div>
        </div>
        <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{conf}%; background:{bar_color};"></div>
        </div>
        <div class="result-label-key" style="margin-bottom:0.75rem;">Predictions alternatives</div>
        {top_rows}
    </div>
    """, unsafe_allow_html=True)

    if conf < 50:
        st.warning("Confiance insuffisante — veuillez repositionner l'objet ou utiliser une image plus nette.")


# =========================
# HEADER
# =========================

st.markdown("""
<div class="header-bar">
    <div>
        <div class="header-label">Projet Intelligence Artificielle</div>
        <div class="header-title">Detection <em>d'Objets</em></div>
    </div>
    <div class="header-meta">
        2eme annee Genie Informatique<br>
        Salma Marzouk<br>
        Douae Rajei
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# INTRO
# =========================

st.markdown("""
<div class="intro-section">
    <div class="intro-title">Presentation du projet</div>
    <div class="intro-text">
        Ce projet presente un systeme de detection et classification d'objets du quotidien
        base sur un reseau de neurones convolutif. Deux approches ont ete implementees et comparees :
        une approche <strong>CNN sur mesure avec MobileNetV2</strong> (transfer learning),
        et une approche basee sur <strong>YOLOv8</strong> (modele pre-entraine).
        L'objectif est d'analyser les performances, la precision et la vitesse de chaque methode
        sur un ensemble de 21 categories d'objets.
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# STATS
# =========================

st.markdown("""
<div class="stats-row">
    <div class="stat-item">
        <div class="stat-val">21</div>
        <div class="stat-key">Classes</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">224</div>
        <div class="stat-key">Input px</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">MNV2</div>
        <div class="stat-key">Architecture</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">TF 2</div>
        <div class="stat-key">Framework</div>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# MODEL LOAD
# =========================

try:
    model = load_model()
    st.success("Modele charge avec succes")
except Exception as e:
    st.error(f"Erreur chargement modele : {e}")
    st.stop()

# =========================
# MODE
# =========================

st.markdown('<div class="section-label">Mode de detection</div>', unsafe_allow_html=True)

mode = st.radio(
    "Mode de detection",
    ["Upload image", "Webcam live"],
    label_visibility="collapsed"
)

st.markdown("<hr>", unsafe_allow_html=True)

# =========================
# UPLOAD MODE
# =========================

if mode == "Upload image":

    st.markdown('<div class="section-label">Importer une image</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        st.image(image, use_column_width=True)

        col1, col2 = st.columns([3, 1])
        with col1:
            detect_btn = st.button("Lancer la detection", type="primary", use_container_width=True)
        with col2:
            reset_btn = st.button("Reinitialiser", use_container_width=True)

        if detect_btn:
            with st.spinner("Analyse en cours..."):
                time.sleep(0.4)
                label, conf, pred = predict(img_bgr, model)
                top_preds = get_top_predictions(pred)
            render_result(label, conf, top_preds)

        if reset_btn:
            st.rerun()

# =========================
# WEBCAM MODE
# =========================

elif mode == "Webcam live":

    st.markdown('<div class="section-label">Capture webcam</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:12px;color:#3a5a73;margin-bottom:1rem;">Positionnez l\'objet au centre du cadre avant la capture.</p>', unsafe_allow_html=True)

    photo = st.camera_input("Prendre une photo", label_visibility="collapsed")

    if photo:
        image = Image.open(photo).convert("RGB")
        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns([3, 1])
        with col1:
            detect_btn = st.button("Analyser la capture", type="primary", use_container_width=True)
        with col2:
            retry_btn = st.button("Reprendre", use_container_width=True)

        if detect_btn:
            with st.spinner("Analyse en cours..."):
                time.sleep(0.4)
                label, conf, pred = predict(img_bgr, model)
                top_preds = get_top_predictions(pred)
            render_result(label, conf, top_preds)

        if retry_btn:
            st.rerun()

# =========================
# CLASSES
# =========================

tags = "".join([f'<span class="class-tag">{c}</span>' for c in CLASSES])
st.markdown(f"""
<div class="classes-wrap">
    <div class="section-label">Categories reconnues</div>
    <div>{tags}</div>
</div>
""", unsafe_allow_html=True)

# =========================
# FOOTER
# =========================

st.markdown("""
<div style="text-align:center; margin-top:4rem; padding-top:1.5rem; border-top:1px solid #1e3448;">
    <div style="font-size:9px; letter-spacing:3px; text-transform:uppercase; color:#1e3448;">
        ENSA Tanger &nbsp;·&nbsp; 2eme annee Genie Informatique &nbsp;·&nbsp; Salma Marzouk &nbsp;·&nbsp; Douae Rajei
    </div>
</div>
""", unsafe_allow_html=True)