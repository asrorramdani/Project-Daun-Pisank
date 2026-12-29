import glob
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Project · Daun Pisank ",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# KONSTANTA & PATH (Portabel untuk Windows & Linux Cloud)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
BASE_OUT = BASE_DIR / "uas_outputs"
BEST_MODEL_PATH = BASE_OUT / "best_model_uas.keras"
META_PATH = BASE_OUT / "model_metadata.json"
CSV_PATH = BASE_OUT / "hasil_evaluasi_9_eksperimen.csv"
MODELS_DIR = BASE_OUT / "models"
PLOTS_DIR = BASE_OUT / "plots"

# Nanti ganti USERNAME & NAMA_REPO setelah rilis di GitHub (Langkah 4)
MODEL_URL = "https://github.com/asrorramdani/Project-Daun-Pisank/releases/download/v1.0/best_model_uas.keras"


def ensure_best_model() -> Path:
    """Download model terbaik dari GitHub Releases jika belum ada (di cloud)."""
    if BEST_MODEL_PATH.exists():
        return BEST_MODEL_PATH

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with st.spinner("Mengunduh model terbaik (±228 MB) untuk pertama kali..."):
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(BEST_MODEL_PATH, "wb") as out:
            shutil.copyfileobj(resp, out)
    return BEST_MODEL_PATH


PREPROCESS_FN = {
    "MobileNetV2":    tf.keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input,
    "ResNet50":       tf.keras.applications.resnet50.preprocess_input,
}

CLASS_COLORS = {
    "cordana":        "#FB923C",
    "healthy":        "#34D399",
    "pestalotiopsis": "#C084FC",
    "sigatoka":       "#FACC15",
}

DISEASE_DETAIL = {
    "cordana": {
        "nama": "Cordana Leaf Spot",
        "gejala": "Bercak oval besar berwarna cokelat pucat dengan tepi kuning cerah pada helaian daun.",
        "penanganan": "Pangkas daun yang terinfeksi berat, jaga jarak tanam agar sirkulasi udara baik, dan hindari kelembapan berlebih."
    },
    "healthy": {
        "nama": "Daun Sehat (Healthy)",
        "gejala": "Permukaan daun hijau merata tanpa bercak nekrosis atau lesi patogen.",
        "penanganan": "Pertahankan pemupukan berimbang dan lakukan pemantauan rutin mingguan."
    },
    "pestalotiopsis": {
        "nama": "Pestalotiopsis Leaf Blight",
        "gejala": "Bercak cokelat keabu-abuan dengan batas tepi gelap, sering muncul dari tepi atau ujung daun.",
        "penanganan": "Bersihkan serasah daun terinfeksi di sekitar rumpun dan lakukan sanitasi kebun secara berkala."
    },
    "sigatoka": {
        "nama": "Sigatoka Leaf Spot",
        "gejala": "Garis atau bercak nekrosis memanjang sejajar tulang daun berwarna cokelat tua hingga kehitaman.",
        "penanganan": "Segera buang daun terinfeksi, perbaiki drainase lahan, dan pertimbangkan pengendalian fungisida sesuai anjuran."
    }
}

NAV_ITEMS = [
    ("overview",  "01 · Overview"),
    ("evaluasi",  "02 · Evaluasi"),
    ("scan",      "03 · Scan Daun"),
    ("riset",     "04 · Riset"),
]

if "history" not in st.session_state:
    st.session_state.history = []
if "page" not in st.session_state:
    st.session_state.page = "overview"
if "last_results" not in st.session_state:
    st.session_state.last_results = []
# ==============================================================================
# CSS DARK BENTO GRID (GEN-Z BOTANICAL TECH)
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #0B110E;
    --surface: #131C18;
    --surface-2: #192520;
    --border: #25362E;
    --text: #F2F7F4;
    --muted: #93AA9D;
    --lime: #C6F45D;
    --mint: #34D399;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: var(--bg) !important;
    background-image:
        radial-gradient(circle at 10% 8%, rgba(198, 244, 93, 0.08), transparent 32%),
        radial-gradient(circle at 90% 12%, rgba(52, 211, 153, 0.09), transparent 35%);
    color: var(--text) !important;
}

/* Sembunyikan sidebar sepenuhnya (pakai Top Pill Nav modern) */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0.5rem;
}

.block-container {
    padding: 1.4rem 1.8rem 3rem 1.8rem !important;
    max-width: 1260px;
}

/* Global typography contrast */
p, span, li, label, h1, h2, h3, h4 {
    color: var(--text);
}
[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

/* Brand Header */
.top-brand {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 14px 18px;
    background: rgba(19, 28, 24, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 18px;
    margin-bottom: 14px;
}
.brand-left {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: var(--lime);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    color: #0B110E;
    font-weight: 800;
}
.brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.72rem;
    color: var(--muted);
}
.brand-badge {
    background: rgba(198, 244, 93, 0.12);
    border: 1px solid rgba(198, 244, 93, 0.35);
    color: var(--lime) !important;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 5px 12px;
    border-radius: 999px;
}

/* Navigation Pill Buttons */
.stButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.48rem 1rem !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    color: var(--muted) !important;
    transition: all 0.18s ease !important;
}
.stButton > button p {
    color: var(--muted) !important;
}
.stButton > button:hover {
    border-color: rgba(198, 244, 93, 0.5) !important;
    background: var(--surface-2) !important;
}
.stButton > button:hover p {
    color: var(--text) !important;
}
.stButton > button[kind="primary"] {
    background: var(--lime) !important;
    border-color: var(--lime) !important;
    color: #0B110E !important;
    font-weight: 700 !important;
    box-shadow: 0 0 18px rgba(198, 244, 93, 0.22);
}
.stButton > button[kind="primary"] p {
    color: #0B110E !important;
}
.stButton > button[kind="primary"]:disabled {
    background: #233029 !important;
    border-color: #2C3D34 !important;
    box-shadow: none !important;
}
.stButton > button[kind="primary"]:disabled p {
    color: #5E7568 !important;
}
.stDownloadButton > button {
    border-radius: 999px !important;
    border: 1px solid rgba(52, 211, 153, 0.45) !important;
    background: rgba(52, 211, 153, 0.1) !important;
    color: var(--mint) !important;
    font-weight: 600 !important;
}
.stDownloadButton > button p {
    color: var(--mint) !important;
}

/* Bento Cards */
.bento-hero {
    background: linear-gradient(135deg, #15241D 0%, #101A15 60%, #172B22 100%);
    border: 1px solid #2A3F35;
    border-radius: 22px;
    padding: 28px 30px;
    height: 100%;
    position: relative;
    overflow: hidden;
}
.hero-chip {
    display: inline-block;
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: var(--mint);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.hero-h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1.12;
    letter-spacing: -0.02em;
    margin: 0 0 10px 0;
    color: #FFFFFF;
}
.hero-accent {
    color: var(--lime);
}
.hero-p {
    font-size: 0.92rem;
    color: var(--muted);
    margin: 0;
    max-width: 580px;
}

.bento-winner {
    background: linear-gradient(145deg, #C6F45D 0%, #A8E03C 100%);
    border-radius: 22px;
    padding: 24px 24px;
    height: 100%;
    color: #0B110E !important;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.bento-winner * {
    color: #0B110E !important;
}
.win-kicker {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    opacity: 0.75;
}
.win-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    margin: 4px 0 2px 0;
    line-height: 1.1;
}
.win-scen {
    font-size: 0.82rem;
    font-weight: 600;
    opacity: 0.82;
    margin-bottom: 14px;
}
.win-stat-row {
    display: flex;
    justify-content: space-between;
    padding-top: 12px;
    border-top: 1px solid rgba(11, 17, 14, 0.2);
    font-size: 0.82rem;
    font-weight: 700;
}

.stat-tile {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 18px;
    height: 100%;
    margin-bottom: 8px;
}
.stat-label {
    font-size: 0.76rem;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.stat-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.15;
}
.stat-sub {
    font-size: 0.74rem;
    color: var(--mint);
    margin-top: 6px;
    font-weight: 500;
}

.glass-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px 22px;
    margin-bottom: 12px;
}
.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 4px 0;
}
.card-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin: 0 0 12px 0;
}

.pill-num {
    display: inline-block;
    background: rgba(198, 244, 93, 0.14);
    color: var(--lime);
    border: 1px solid rgba(198, 244, 93, 0.35);
    font-size: 0.7rem;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    margin-right: 8px;
}

.callout-dark {
    background: rgba(52, 211, 153, 0.08);
    border: 1px solid rgba(52, 211, 153, 0.28);
    border-radius: 16px;
    padding: 14px 18px;
    margin-top: 10px;
}
.callout-dark-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--mint);
    margin-bottom: 3px;
}
.callout-dark-text {
    font-size: 0.82rem;
    color: #CFE0D6;
    margin: 0;
}

.class-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 12px 0;
}
.class-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 8px;
    text-align: center;
}
.class-num {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--lime);
}
.class-name {
    font-size: 0.7rem;
    color: var(--muted);
}

.split-bar {
    display: flex;
    height: 26px;
    border-radius: 999px;
    overflow: hidden;
    gap: 3px;
    margin-top: 8px;
}
.split-seg {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
}

.legend-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.78rem;
    margin: 0 6px 6px 0;
    color: var(--text);
}
.legend-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
}

.empty-scan {
    background: var(--surface-2);
    border: 1.5px dashed #324A3E;
    border-radius: 16px;
    padding: 36px 20px;
    text-align: center;
    margin-bottom: 14px;
}

/* Native Streamlit container border */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-weight: 600;
    font-size: 0.86rem;
    padding: 8px 6px 10px 6px;
}
.stTabs [aria-selected="true"] {
    color: var(--lime) !important;
    border-bottom: 2px solid var(--lime) !important;
}

/* Inputs & Uploader */
div[data-baseweb="select"] > div {
    background-color: var(--surface-2) !important;
    border: 1px solid #2F443A !important;
    border-radius: 12px !important;
}
span[data-baseweb="tag"] {
    background-color: rgba(198, 244, 93, 0.16) !important;
    color: var(--lime) !important;
    border: 1px solid rgba(198, 244, 93, 0.35) !important;
    border-radius: 999px !important;
}
span[data-baseweb="tag"] span {
    color: var(--lime) !important;
}
[data-testid="stFileUploader"] section {
    background: var(--surface-2) !important;
    border: 1.5px dashed #3E6150 !important;
    border-radius: 16px !important;
    padding: 18px !important;
}
[data-testid="stFileUploader"] button {
    background: var(--lime) !important;
    color: #0B110E !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
    border: none !important;
}
[data-testid="stFileUploader"] button * {
    color: #0B110E !important;
}

/* Responsif untuk layar HP */
@media (max-width: 768px) {
    .block-container {
        padding: 0.9rem 0.75rem 2.2rem 0.75rem !important;
    }
    .bento-hero {
        padding: 20px 18px;
    }
    .hero-h1 {
        font-size: 1.5rem;
    }
    .stat-val {
        font-size: 1.3rem;
    }
    .class-grid {
        grid-template-columns: repeat(2, 1fr);
    }
    .stButton > button {
        font-size: 0.78rem !important;
        padding: 0.4rem 0.6rem !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HELPER FUNCTIONS (KOMPATIBEL KERAS 3 / TF 2.16–2.22)
# ==============================================================================
@st.cache_data
def load_csv_results():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return None


@st.cache_data
def load_metadata():
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            return json.load(f)
    return None


@st.cache_resource
def load_keras_model(path):
    target_path = Path(path)
    if not target_path.exists() and target_path.name == BEST_MODEL_PATH.name:
        target_path = ensure_best_model()
    return tf.keras.models.load_model(target_path, compile=False)


def get_last_conv_layer_name(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            shape = getattr(layer.output, "shape", None)
            if shape is not None and len(shape) == 4:
                return layer.name
        except Exception:
            continue
    return None


def make_gradcam_heatmap(img_preprocessed, model, last_conv_layer_name, pred_index):
    inputs = model.inputs[0] if isinstance(model.inputs, (list, tuple)) and len(model.inputs) == 1 else model.inputs
    target_output = model.outputs[0] if isinstance(model.outputs, (list, tuple)) and len(model.outputs) == 1 else model.output

    grad_model = tf.keras.models.Model(
        inputs=inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, target_output]
    )
    img_tensor = tf.convert_to_tensor(img_preprocessed, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        if isinstance(conv_outputs, (list, tuple)):
            conv_outputs = conv_outputs[0]
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(img_uint8, heatmap, alpha=0.45):
    heatmap_resized = cv2.resize(heatmap, (img_uint8.shape[1], img_uint8.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    jet_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_map = cv2.cvtColor(jet_map, cv2.COLOR_BGR2RGB)
    return np.uint8(img_uint8 * (1 - alpha) + jet_map * alpha)


def apply_field_simulation(img_uint8, brightness=-25, blur_ksize=3):
    img_float = np.clip(img_uint8.astype(np.float32) + brightness, 0, 255).astype(np.uint8)
    if blur_ksize >= 3:
        img_float = cv2.GaussianBlur(img_float, (blur_ksize, blur_ksize), 0)
    return img_float


def infer_arch_from_filename(filename, fallback_arch):
    for arch in PREPROCESS_FN:
        if arch.lower() in filename.lower():
            return arch
    return fallback_arch


def render_stat_tile(label, val, sub):
    st.markdown(f"""
    <div class="stat-tile">
        <div class="stat-label">{label}</div>
        <div class="stat-val">{val}</div>
        <div class="stat-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def render_callout(title, text):
    st.markdown(f"""
    <div class="callout-dark">
        <div class="callout-dark-title">✦ {title}</div>
        <p class="callout-dark-text">{text}</p>
    </div>
    """, unsafe_allow_html=True)


def render_scan_status(placeholder, results_list):
    with placeholder.container(border=True):
        badge_text = "SELESAI" if results_list else "READY"
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <div class="card-title" style="margin:0;">Status Diagnosis</div>
            <span class="brand-badge">{badge_text}</span>
        </div>
        """, unsafe_allow_html=True)

        if not results_list:
            st.markdown("""
            <div class="empty-scan">
                <div style="font-size:1.8rem;margin-bottom:6px;">🌿</div>
                <div style="font-weight:700;color:#F2F7F4;margin-bottom:4px;">Belum ada foto dipindai</div>
                <div style="font-size:0.8rem;color:#93AA9D;">Unggah foto daun di panel kiri lalu klik <strong>Analisis foto</strong>.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            latest = results_list[-1]
            st.success(f"**{latest['nama']}** · `{latest['confidence']:.1f}%`")
            st.caption(f"File: `{latest['file']}` · Waktu: `{latest['infer_ms']:.1f} ms`")

        chips = "".join(
            f"<span class='legend-chip'><span class='legend-dot' style='background:{col}'></span>{cls.capitalize()}</span>"
            for cls, col in CLASS_COLORS.items()
        )
        st.markdown(f"<div style='font-size:0.76rem;color:#93AA9D;font-weight:600;margin:8px 0 6px 0;'>4 Kelas Klasifikasi</div>{chips}", unsafe_allow_html=True)


# ==============================================================================
# MUAT DATA
# ==============================================================================
df_res = load_csv_results()
meta = load_metadata()


# ==============================================================================
# TOP BRAND BAR & PILL NAVIGATION
# ==============================================================================
st.markdown("""
<div class="top-brand">
    <div class="brand-left">
        <div class="brand-icon">🌿</div>
        <div>
            <div class="brand-name">Project · Daun Pisank</div>
            <div class="brand-sub">Deep Learning & Grad-CAM Leaf Analyzer</div>
        </div>
    </div>
    <div class="brand-badge">CNN × 3 SKENARIO</div>
</div>
""", unsafe_allow_html=True)

nav_cols = st.columns(4)
for i, (key, label) in enumerate(NAV_ITEMS):
    with nav_cols[i]:
        is_active = (st.session_state.page == key)
        if st.button(label, key=f"topnav_{key}", type="primary" if is_active else "secondary", width="stretch"):
            st.session_state.page = key
            st.rerun()

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
page = st.session_state.page


# ==============================================================================
# 01 · OVERVIEW (BENTO GRID)
# ==============================================================================
if page == "overview":
    if df_res is None or df_res.empty:
        st.error(f"File `{CSV_PATH}` tidak ditemukan. Pastikan folder `uas_outputs/` ada di direktori proyek.")
        st.stop()

    best = df_res.iloc[0]

    # Hero Bento Row
    h_left, h_right = st.columns([1.9, 1.0], gap="medium")
    with h_left:
        st.markdown("""
        <div class="bento-hero">
            <div class="hero-chip">01 / BENCHMARK EKSPERIMEN</div>
            <h1 class="hero-h1">Analisis Performa <span class="hero-accent">9 Model CNN</span></h1>
            <p class="hero-p">
                Perbandingan menyeluruh MobileNetV2, EfficientNetB0, dan ResNet50 pada tiga skenario augmentasi data BananaLSD—diuji pada citra murni dan simulasi gangguan lapangan.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with h_right:
        st.markdown(f"""
        <div class="bento-winner">
            <div>
                <div class="win-kicker">● Juara Uji Lapangan</div>
                <div class="win-name">{best['Arsitektur']}</div>
                <div class="win-scen">{best['Skenario']}</div>
            </div>
            <div class="win-stat-row">
                <span>Macro-F1 Field</span>
                <span>{best['Field_MacroF1 (%)']}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # 4 Stat Tiles
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_stat_tile("◈ Akurasi Uji Murni", f"{best['Clean_Acc (%)']}%", f"Macro-F1 {best['Clean_MacroF1 (%)']}%")
    with s2:
        render_stat_tile("⌖ Akurasi Lapangan", f"{best['Field_Acc (%)']}%", f"Turun {best['Drop_Acc (%)']} poin")
    with s3:
        render_stat_tile("⚡ Kecepatan Inferensi", f"{best['Inferensi (ms/img)']} ms", "Rata-rata per citra")
    with s4:
        render_stat_tile("▤ Ukuran Model", f"{best['Model_Size (MB)']} MB", "Siap deploy di web")

    # Interactive Filter + Charts Bento
    with st.container(border=True):
        f1, f2 = st.columns(2)
        with f1:
            pilih_arch = st.multiselect("Filter Arsitektur", list(df_res["Arsitektur"].unique()), default=list(df_res["Arsitektur"].unique()))
        with f2:
            pilih_scen = st.multiselect("Filter Skenario", list(df_res["Skenario"].unique()), default=list(df_res["Skenario"].unique()))

        df_filt = df_res[df_res["Arsitektur"].isin(pilih_arch) & df_res["Skenario"].isin(pilih_scen)].copy()

        if df_filt.empty:
            st.warning("Pilih minimal 1 arsitektur dan 1 skenario untuk menampilkan grafik.")
        else:
            t1, t2, t3 = st.tabs(["Perbandingan Macro-F1", "Efisiensi vs Akurasi", "Tabel Data"])

            with t1:
                df_plot = df_filt.sort_values(by=["Skenario", "Field_MacroF1 (%)"], ascending=[False, False]).copy()
                df_plot["Label"] = df_plot["Arsitektur"] + "<br><span style='font-size:10px;color:#93AA9D'>" + df_plot["Skenario"] + "</span>"

                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    name="Uji Murni", x=df_plot["Label"], y=df_plot["Clean_MacroF1 (%)"],
                    marker_color="#34D399",
                    text=[f"{v:.1f}" for v in df_plot["Clean_MacroF1 (%)"]],
                    textposition="inside", textfont=dict(color="#0B110E", size=10)
                ))
                fig_bar.add_trace(go.Bar(
                    name="Uji Lapangan", x=df_plot["Label"], y=df_plot["Field_MacroF1 (%)"],
                    marker_color="#C6F45D",
                    text=[f"{v:.1f}" for v in df_plot["Field_MacroF1 (%)"]],
                    textposition="inside", textfont=dict(color="#0B110E", size=10)
                ))
                fig_bar.update_layout(
                    barmode="group", bargap=0.28, bargroupgap=0.08, height=360,
                    font=dict(color="#F2F7F4", family="Inter"),
                    plot_bgcolor="#131C18", paper_bgcolor="#131C18",
                    margin=dict(l=10, r=10, t=20, b=10),
                    yaxis=dict(range=[0, 108], gridcolor="#22322B", zerolinecolor="#2C4037"),
                    xaxis=dict(showgrid=False),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_bar, width="stretch")

            with t2:
                fig_scat = px.scatter(
                    df_filt, x="Inferensi (ms/img)", y="Field_MacroF1 (%)",
                    size="Model_Size (MB)", color="Arsitektur", symbol="Skenario",
                    color_discrete_map={
                        "ResNet50": "#C6F45D",
                        "MobileNetV2": "#34D399",
                        "EfficientNetB0": "#60A5FA",
                    },
                    hover_data=["Clean_Acc (%)", "Field_Acc (%)", "Total_Params"],
                    title="Trade-off Kecepatan vs Generalisasi Lapangan"
                )
                fig_scat.update_layout(
                    font=dict(color="#F2F7F4", family="Inter"),
                    plot_bgcolor="#131C18", paper_bgcolor="#131C18", height=360,
                    yaxis=dict(gridcolor="#22322B"), xaxis=dict(gridcolor="#22322B")
                )
                st.plotly_chart(fig_scat, width="stretch")

            with t3:
                st.dataframe(df_filt.drop(columns=["Model_Path"], errors="ignore"), width="stretch", hide_index=True)
                st.download_button(
                    "Unduh Rekap (.csv)",
                    data=df_filt.to_csv(index=False).encode("utf-8"),
                    file_name="rekap_analisis_bananalsd.csv",
                    mime="text/csv"
                )

    render_callout(
        f"Insight utama · {best['Arsitektur']} ({best['Skenario']})",
        f"Mencapai Macro-F1 lapangan {best['Field_MacroF1 (%)']}% dengan akurasi {best['Field_Acc (%)']}% (hanya turun {best['Drop_Acc (%)']} poin dari kondisi uji murni {best['Clean_Acc (%)']}%)."
    )


# ==============================================================================
# 02 · EVALUASI & GRAD-CAM GALLERY
# ==============================================================================
elif page == "evaluasi":
    st.markdown("""
    <div class="bento-hero" style="padding:22px 26px;margin-bottom:14px;">
        <div class="hero-chip">02 / VISUALISASI MODEL</div>
        <h1 class="hero-h1" style="font-size:1.8rem;">Galeri Evaluasi & <span class="hero-accent">Grad-CAM</span></h1>
        <p class="hero-p">Semua artefak grafik dari eksperimen Colab: confusion matrix, kurva akurasi, dan validasi fokus fitur.</p>
    </div>
    """, unsafe_allow_html=True)

    if not os.path.exists(PLOTS_DIR):
        st.warning(f"Folder `{PLOTS_DIR}` belum ditemukan.")
    else:
        plot_files = sorted(glob.glob(os.path.join(PLOTS_DIR, "*.png")))
        if not plot_files:
            st.info("Belum ada gambar `.png` di folder `uas_outputs/plots/`.")
        else:
            cm_plots = [p for p in plot_files if "confusion" in os.path.basename(p).lower()]
            grad_plots = [p for p in plot_files if "gradcam" in os.path.basename(p).lower()]
            other_plots = [p for p in plot_files if p not in cm_plots and p not in grad_plots]

            if cm_plots:
                with st.container(border=True):
                    st.markdown("<div class='card-title'>Confusion Matrix</div><div class='card-sub'>Perbandingan prediksi pada data uji murni vs gangguan lapangan.</div>", unsafe_allow_html=True)
                    for p in cm_plots:
                        st.image(p, width="stretch")

            if other_plots:
                cols = st.columns(min(2, len(other_plots)))
                for idx_p, p in enumerate(other_plots):
                    title_p = os.path.basename(p).replace("_", " ").replace(".png", "").title()
                    with cols[idx_p % len(cols)]:
                        with st.container(border=True):
                            st.markdown(f"<div class='card-title' style='margin-bottom:8px'>{title_p}</div>", unsafe_allow_html=True)
                            st.image(p, width="stretch")

            if grad_plots:
                with st.container(border=True):
                    st.markdown("<div class='card-title'>Sampel Grad-CAM</div><div class='card-sub'>Heatmap area daun yang memengaruhi keputusan klasifikasi model.</div>", unsafe_allow_html=True)
                    for p in grad_plots:
                        st.image(p, width="stretch")

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    if st.button("→  Coba Live Scan Daun Sekarang", type="primary"):
        st.session_state.page = "scan"
        st.rerun()


# ==============================================================================
# 03 · SCAN DAUN (LIVE INFERENCE + GRAD-CAM)
# ==============================================================================
elif page == "scan":
    st.markdown("""
    <div class="bento-hero" style="padding:22px 26px;margin-bottom:14px;">
        <div class="hero-chip">03 / LIVE AI SCANNER</div>
        <h1 class="hero-h1" style="font-size:1.8rem;">Diagnosis Foto <span class="hero-accent">Daun Pisang</span></h1>
        <p class="hero-p">Unggah foto baru dari HP atau laptop untuk prediksi kelas, probabilitas, saran penanganan, dan overlay Grad-CAM.</p>
    </div>
    """, unsafe_allow_html=True)

    model_options = {}
    if meta:
        model_options[f"⭐ {meta['best_architecture']} · {meta['best_scenario']} (Terbaik)"] = (
            BEST_MODEL_PATH, meta["best_architecture"]
        )
    if os.path.exists(MODELS_DIR):
        for mpath in sorted(glob.glob(os.path.join(MODELS_DIR, "*.keras"))):
            mname = os.path.basename(mpath)
            arch_guess = infer_arch_from_filename(mname, meta["best_architecture"] if meta else "MobileNetV2")
            model_options[mname] = (mpath, arch_guess)

    if not model_options:
        st.error("Belum ada model `.keras` di folder `uas_outputs/`.")
        st.stop()

    left_col, right_col = st.columns([1.8, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("<div class='card-title'>Atur Parameter & Unggah Foto</div><div class='card-sub'>Mendukung JPG, JPEG, PNG, WEBP dan multi-upload.</div>", unsafe_allow_html=True)

            selected_label = st.selectbox("Model inferensi", list(model_options.keys()))
            selected_model_path, selected_arch = model_options[selected_label]

            c_sl, c_tg = st.columns([1.5, 1.0])
            with c_sl:
                alpha_val = st.slider("Opasitas Grad-CAM", 0.15, 0.80, 0.45, 0.05)
            with c_tg:
                st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
                sim_lapangan = st.toggle("Simulasi lapangan", value=False, help="Redupkan cahaya & tambahkan blur ringan.")

            uploaded_files = st.file_uploader(
                "Pilih foto daun pisang",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True
            )

            if uploaded_files:
                prev_cols = st.columns(min(4, len(uploaded_files)))
                for i_prev, pf in enumerate(uploaded_files[:4]):
                    try:
                        img_prev = ImageOps.exif_transpose(Image.open(pf)).convert("RGB")
                        with prev_cols[i_prev]:
                            st.image(img_prev, caption=pf.name[:16], width="stretch")
                    except Exception:
                        pass

            st_col, btn_col = st.columns([1.8, 1.0])
            with st_col:
                st.caption(f"{len(uploaded_files)} foto siap dipindai." if uploaded_files else "Belum ada foto dipilih.")
            with btn_col:
                run_btn = st.button("→  Analisis foto", type="primary", width="stretch", disabled=not bool(uploaded_files))

    with right_col:
        right_placeholder = st.empty()
        render_scan_status(right_placeholder, st.session_state.last_results)

    if run_btn and uploaded_files:
        try:
            with st.spinner(f"Memindai dengan `{selected_arch}`..."):
                model = load_keras_model(selected_model_path)
                last_conv_name = get_last_conv_layer_name(model)
                preprocess_fn = PREPROCESS_FN[selected_arch]
                class_names = meta["class_names"] if meta else ["cordana", "healthy", "pestalotiopsis", "sigatoka"]
                img_size = tuple(meta["img_size"]) if meta else (224, 224)

                batch_results = []
                for up_file in uploaded_files:
                    up_file.seek(0)
                    raw_img = ImageOps.exif_transpose(Image.open(up_file)).convert("RGB")
                    img_uint8 = np.array(raw_img.resize(img_size), dtype=np.uint8)
                    img_proc_u8 = apply_field_simulation(img_uint8) if sim_lapangan else img_uint8

                    img_batch = np.expand_dims(img_proc_u8.astype("float32"), axis=0)
                    img_preprocessed = preprocess_fn(img_batch.copy())

                    t0 = time.perf_counter()
                    preds_raw = model.predict(img_preprocessed, verbose=0)
                    preds = preds_raw[0] if len(preds_raw.shape) > 1 else preds_raw
                    infer_ms = (time.perf_counter() - t0) * 1000

                    pred_idx = int(np.argmax(preds))
                    pred_label = class_names[pred_idx]
                    confidence = float(preds[pred_idx]) * 100
                    info = DISEASE_DETAIL.get(pred_label, {})

                    gradcam_img, gradcam_err = None, None
                    if last_conv_name is not None:
                        try:
                            heatmap = make_gradcam_heatmap(img_preprocessed, model, last_conv_name, pred_idx)
                            if heatmap is not None:
                                gradcam_img = overlay_gradcam(img_proc_u8, heatmap, alpha=alpha_val)
                            else:
                                gradcam_err = "Gradien Grad-CAM kosong."
                        except Exception as ge:
                            gradcam_err = str(ge)
                    else:
                        gradcam_err = "Layer konvolusi 4D tidak ditemukan."

                    item = {
                        "file": up_file.name,
                        "arch": selected_arch,
                        "sim_lapangan": sim_lapangan,
                        "label": pred_label,
                        "nama": info.get("nama", pred_label.upper()),
                        "gejala": info.get("gejala", "-"),
                        "penanganan": info.get("penanganan", "-"),
                        "confidence": confidence,
                        "infer_ms": infer_ms,
                        "img_input": img_proc_u8,
                        "img_gradcam": gradcam_img,
                        "gradcam_err": gradcam_err,
                        "probs": {class_names[i]: float(preds[i]) * 100 for i in range(len(class_names))}
                    }
                    batch_results.append(item)
                    st.session_state.history.append({
                        "File": up_file.name,
                        "Model": selected_arch,
                        "Mode_Lapangan": "Ya" if sim_lapangan else "Tidak",
                        "Prediksi": pred_label,
                        "Confidence (%)": round(confidence, 2),
                        "Inferensi (ms)": round(infer_ms, 1)
                    })

                st.session_state.last_results = batch_results
                render_scan_status(right_placeholder, st.session_state.last_results)
        except Exception as e:
            st.error(f"Gagal memproses model atau foto: {e}")

    if st.session_state.last_results:
        for idx_r, res in enumerate(st.session_state.last_results):
            with st.container(border=True):
                st.markdown(f"<div class='card-title'>Hasil #{idx_r + 1} · <code>{res['file']}</code></div>", unsafe_allow_html=True)

                if res["confidence"] < 60:
                    st.warning("Keyakinan model < 60%. Pastikan foto benar-benar menampilkan daun pisang dengan fokus yang jelas.")

                ci1, ci2, cr = st.columns([1, 1, 1.35])
                with ci1:
                    st.image(res["img_input"], caption="Input (Simulasi)" if res["sim_lapangan"] else "Input (224×224)", width="stretch")
                with ci2:
                    if res["img_gradcam"] is not None:
                        st.image(res["img_gradcam"], caption=f"Grad-CAM ({res['arch']})", width="stretch")
                    else:
                        st.image(res["img_input"], caption="Grad-CAM tidak tersedia", width="stretch")
                        st.caption(f"Info: {res['gradcam_err']}")
                with cr:
                    st.success(f"**{res['nama']}** · `{res['confidence']:.2f}%` ({res['infer_ms']:.1f} ms)")
                    st.write(f"**Gejala:** {res['gejala']}")
                    st.info(f"**Saran:** {res['penanganan']}")

                    prob_df = pd.DataFrame({
                        "Kelas": [k.capitalize() for k in res["probs"].keys()],
                        "Probabilitas (%)": [round(v, 2) for v in res["probs"].values()]
                    }).sort_values("Probabilitas (%)", ascending=True)
                    fig_prob = px.bar(
                        prob_df, x="Probabilitas (%)", y="Kelas",
                        orientation="h", text_auto=".1f", height=200,
                        color_discrete_sequence=["#C6F45D"]
                    )
                    fig_prob.update_layout(
                        font=dict(color="#F2F7F4", family="Inter"),
                        plot_bgcolor="#131C18", paper_bgcolor="#131C18",
                        margin=dict(l=4, r=4, t=4, b=4),
                        xaxis=dict(range=[0, 108], gridcolor="#22322B")
                    )
                    st.plotly_chart(fig_prob, width="stretch")

    if st.session_state.history:
        with st.container(border=True):
            st.markdown("<div class='card-title' style='margin-bottom:8px'>Riwayat Scan Sesi Ini</div>", unsafe_allow_html=True)
            df_hist = pd.DataFrame(st.session_state.history)
            st.dataframe(df_hist, width="stretch", hide_index=True)
            h1, h2 = st.columns([1, 4])
            with h1:
                if st.button("Hapus Riwayat"):
                    st.session_state.history = []
                    st.session_state.last_results = []
                    st.rerun()
            with h2:
                st.download_button(
                    "Unduh Riwayat (.csv)",
                    data=df_hist.to_csv(index=False).encode("utf-8"),
                    file_name="riwayat_diagnosis_daun_pisang.csv",
                    mime="text/csv"
                )


# ==============================================================================
# 04 · RISET & METODOLOGI
# ==============================================================================
elif page == "riset":
    st.markdown("""
    <div class="bento-hero" style="padding:22px 26px;margin-bottom:14px;">
        <div class="hero-chip">04 / DOKUMENTASI SISTEM</div>
        <h1 class="hero-h1" style="font-size:1.8rem;">Metodologi & <span class="hero-accent">Dataset</span></h1>
        <p class="hero-p">Ringkasan alur eksperimen bebas data leakage dari dataset lapangan BananaLSD hingga interpretabilitas Grad-CAM.</p>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_stat_tile("▧ Citra Asli", "937", "OriginalSet BananaLSD")
    with k2:
        render_stat_tile("◈ Kategori", "4", "3 penyakit + 1 sehat")
    with k3:
        render_stat_tile("⬡ Arsitektur", "3", "MobileNetV2 · EfficientNetB0 · ResNet50")
    with k4:
        render_stat_tile("⚗ Eksperimen", "9", "3 arsitektur × 3 skenario")

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown("""
        <div class="glass-card">
            <div style="margin-bottom:10px;"><span class="pill-num">01</span><span class="card-title">Dataset BananaLSD</span></div>
            <p class="card-sub">Lolos cek integritas PIL & saring duplikat MD5 sebelum stratified split.</p>
            <div class="class-grid">
                <div class="class-box"><div class="class-num">473</div><div class="class-name">Sigatoka</div></div>
                <div class="class-box"><div class="class-num">173</div><div class="class-name">Pestalotiopsis</div></div>
                <div class="class-box"><div class="class-num">162</div><div class="class-name">Cordana</div></div>
                <div class="class-box"><div class="class-num">129</div><div class="class-name">Healthy</div></div>
            </div>
            <div class="split-bar">
                <div class="split-seg" style="width:70%;background:#C6F45D;color:#0B110E;">70% latih</div>
                <div class="split-seg" style="width:20%;background:#34D399;color:#0B110E;">20% val</div>
                <div class="split-seg" style="width:10%;background:#263A30;color:#F2F7F4;">10%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with r1c2:
        st.markdown("""
        <div class="glass-card">
            <div style="margin-bottom:10px;"><span class="pill-num">02</span><span class="card-title">Tiga Skenario Augmentasi</span></div>
            <div style="font-size:0.86rem;font-weight:700;color:#C6F45D;">S1 · Baseline</div>
            <p class="card-sub" style="margin-bottom:8px;">Data latih asli tanpa augmentasi.</p>
            <div style="font-size:0.86rem;font-weight:700;color:#C6F45D;">S2 · Geometris Standar</div>
            <p class="card-sub" style="margin-bottom:8px;">Rotasi, zoom, dan horizontal flip (2× per kelas).</p>
            <div style="font-size:0.86rem;font-weight:700;color:#C6F45D;">S3 · Lapangan + Balanced</div>
            <p class="card-sub" style="margin-bottom:4px;">Simulasi pencahayaan/blur + penyeimbangan seluruh kelas.</p>
            <span class="brand-badge">ZERO DATA LEAKAGE</span>
        </div>
        """, unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown("""
        <div class="glass-card">
            <div style="margin-bottom:10px;"><span class="pill-num">03</span><span class="card-title">3 Arsitektur CNN</span></div>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">MobileNetV2</div>
            <p class="card-sub" style="margin-bottom:8px;">Ringan dengan depthwise separable convolutions untuk perangkat mobile.</p>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">EfficientNetB0</div>
            <p class="card-sub" style="margin-bottom:8px;">Compound scaling untuk keseimbangan akurasi dan efisiensi.</p>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">ResNet50</div>
            <p class="card-sub" style="margin-bottom:0;">Residual network dalam untuk ekstraksi fitur tekstur bercak.</p>
        </div>
        """, unsafe_allow_html=True)

    with r2c2:
        st.markdown("""
        <div class="glass-card">
            <div style="margin-bottom:10px;"><span class="pill-num">04</span><span class="card-title">Protokol 2 Fase & Evaluasi</span></div>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">Fase 1 · Frozen Transfer Learning</div>
            <p class="card-sub" style="margin-bottom:8px;">Melatih classification head dengan backbone ImageNet dikunci.</p>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">Fase 2 · Progressive Fine-Tuning</div>
            <p class="card-sub" style="margin-bottom:8px;">Membuka 30% lapisan atas backbone dengan learning rate kecil.</p>
            <div style="font-size:0.86rem;font-weight:700;color:#34D399;">Uji Ganda + Grad-CAM</div>
            <p class="card-sub" style="margin-bottom:0;">Diukur pada test murni dan gangguan lapangan serta divalidasi heatmap Grad-CAM.</p>
        </div>
        """, unsafe_allow_html=True)