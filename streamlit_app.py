"""
Smart OCR MLOps — Application Web Streamlit Haute Performance
Interface moderne avec Glassmorphism, Sélection du Moteur (CRNN PyTorch / EasyOCR),
Visualisation des zones de texte et Tableau de bord MLOps.
"""

import time
import json
from pathlib import Path
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import torch

from src.predict import OCRPredictor

# ---------------------------------------------------------------------------
# Configuration de la page Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart OCR MLOps — Reconnaissance de Texte",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Styling CSS personnalisé : Theme Dark Glassmorphism, Google Fonts, Animations
# ---------------------------------------------------------------------------
STYLING_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Arrière-plan & Gradient */
.stApp {
    background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #1e1b4b 100%);
    color: #f3f4f6;
}

/* Hero Header Glassmorphic Card */
.hero-card {
    background: rgba(255, 255, 255, 0.03);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.4);
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    color: #9ca3af;
    font-size: 1.1rem;
    font-weight: 400;
    max-width: 700px;
    margin: 0 auto;
}

/* Badges MLOps */
.badge-container {
    display: flex;
    justify-content: center;
    gap: 0.6rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
}

.mlops-badge {
    background: rgba(167, 139, 250, 0.12);
    border: 1px solid rgba(167, 139, 250, 0.3);
    color: #c4b5fd;
    padding: 0.3rem 0.8rem;
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 600;
}

.mlops-badge.green {
    background: rgba(52, 211, 153, 0.12);
    border-color: rgba(52, 211, 153, 0.3);
    color: #6ee7b7;
}

.mlops-badge.blue {
    background: rgba(96, 165, 250, 0.12);
    border-color: rgba(96, 165, 250, 0.3);
    color: #93c5fd;
}

/* Cards & Containers */
.glass-panel {
    background: rgba(255, 255, 255, 0.025);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Metric Cards */
.metric-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    transition: transform 0.2s ease;
}

.metric-box:hover {
    transform: translateY(-2px);
    border-color: rgba(167, 139, 250, 0.4);
}

.metric-val {
    font-size: 1.8rem;
    font-weight: 700;
    color: #60a5fa;
}

.metric-lbl {
    font-size: 0.85rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Code Output Area */
.stTextArea textarea {
    font-family: 'JetBrains Mono', monospace !important;
    background: #090d16 !important;
    color: #34d399 !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    font-size: 1.05rem !important;
}

/* Custom Primary Button */
.stButton>button {
    background: linear-gradient(135deg, #7c3aed 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.8rem !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.4) !important;
    transition: all 0.3s ease !important;
    width: 100%;
}

.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 30px rgba(124, 58, 237, 0.6) !important;
}
</style>
"""

st.markdown(STYLING_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chargement optimisé du modèle via Cache Streamlit
# ---------------------------------------------------------------------------
# Clé de version du cache : à incrémenter dès que OCRPredictor / src.predict change,
# pour forcer Streamlit Cloud à recréer l'instance (évite de réutiliser un ancien
# objet sans le paramètre engine=... après un redéploiement).
PREDICTOR_CACHE_VERSION = "2026-12-30-alnum-v4"


@st.cache_resource(show_spinner="⚡ Initialisation du pipeline OCR & Modèles...")
def load_ocr_predictor(cache_version: str):
    return OCRPredictor()


predictor = load_ocr_predictor(PREDICTOR_CACHE_VERSION)


# ---------------------------------------------------------------------------
# Métriques et exemples chargés depuis les artefacts du modèle
# ---------------------------------------------------------------------------
def _load_json_artifact(path: str) -> dict:
    try:
        p = Path(path)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


MODEL_METRICS = _load_json_artifact("models/evaluation_metrics.json")
MODEL_METADATA = _load_json_artifact("models/model_metadata.json")

if MODEL_METRICS:
    CER_BADGE = f"CER Test : {MODEL_METRICS.get('cer', 0) * 100:.2f}%"
    ACC_TEST = f"{MODEL_METRICS.get('accuracy', 0) * 100:.2f}%"
    WER_TEST = f"{MODEL_METRICS.get('wer', 0) * 100:.2f}%"
    TEST_SAMPLES = MODEL_METRICS.get("samples_evaluated", 0)
else:
    CER_BADGE = "CER Test : N/A"
    ACC_TEST = "N/A"
    WER_TEST = "N/A"
    TEST_SAMPLES = 0
DATASET_VERSION = MODEL_METADATA.get("dataset", "Alphanumeric OCR (MNIST + EMNIST Letters + polices)")


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">✨ Smart OCR MLOps</div>
        <div class="hero-subtitle">
            Système intelligent de reconnaissance de texte manuscrit et imprimé.
            Moteur <b>CRNN (ResNet18 + BiLSTM + CTC)</b> entraîné sur un dataset
            <b>alphanumérique</b> (lettres, chiffres et ponctuation — MNIST + EMNIST Letters + polices)
            et moteur <b>EasyOCR</b> pour le texte libre.
        </div>
        <div class="badge-container">
            <span class="mlops-badge green">🟢 {CER_BADGE}</span>
            <span class="mlops-badge blue">⚡ Inférence PyTorch + CTC</span>
            <span class="mlops-badge">📦 DVC & MLflow Tracked</span>
            <span class="mlops-badge blue">🐳 Docker & GitHub Actions CI/CD</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------------------------
# Sidebar : Options MLOps et Paramètres
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/isometric/96/000000/brain.png", width=64)
    st.header("⚙️ Configuration Moteur")

    engine_choice = st.radio(
        "Moteur de Reconnaissance :",
        options=["🤖 CRNN Sur-Mesure (Alphanumérique)", "🌐 EasyOCR (Texte libre / Généraliste)"],
        index=0
    )
    st.warning(
        "⚠️ **CRNN : texte court imprimé/majuscules — utilisez EasyOCR pour les "
        "manuscrits cursifs.**\n\n"
        "Le CRNN sur-mesure est limité aux lignes courtes (≤ 16 caractères), sans accents "
        "ni écriture cursive liée. Sélectionnez **🌐 EasyOCR** pour les documents manuscrits "
        "cursifs ou multi-lignes.",
        icon="⚠️",
    )
    with st.expander("ℹ️ Pourquoi cette limite ?"):
        st.markdown(
            "- Le CRNN a été entraîné sur un dataset **synthétique de lignes courtes** "
            "(mots/codes, 71 caractères : a-z, A-Z, 0-9, ponctuation, sans accents).\n"
            "- Les glyphes manuscrits viennent d'EMNIST **majuscules** ; les minuscules "
            "cursives liées d'un paragraphe réel sont hors de sa distribution.\n"
            "- Une amélioration récente ajoute un fine-tuning sur des **mots manuscrits/cursifs** "
            "et une reconnaissance **mot par mot**, mais un paragraphe cursif complet reste "
            "du ressort d'EasyOCR.\n"
            "- Le CER affiché est mesuré sur le dataset de test synthétique, pas sur "
            "des documents manuscrits réels."
        )

    st.markdown("---")
    st.subheader("🎛️ Hyperparamètres")
    use_beam = st.toggle("Activer Beam Search (Décodage avancé)", value=False)
    beam_width = st.slider("Largeur Beam Search", min_value=2, max_value=10, value=5) if use_beam else 5
    contrast_boost = st.toggle("Prétraitement CLAHE (Amélioration du contraste)", value=True)

    st.markdown("---")
    st.subheader("📊 Métriques du Modèle")
    st.caption("**Modèle Actuel :** CRNN ResNet18 + 2xBiLSTM (alphanumérique + mots manuscrits)")
    st.caption("**Dataset CRNN :** alphanumérique (MNIST + EMNIST + polices) + mots manuscrits/cursifs")
    st.caption(f"**CER Test :** {CER_BADGE.replace('CER Test : ', '')} | **WER :** {WER_TEST} | **Accuracy :** {ACC_TEST}")
    st.caption(f"**Évaluation :** {TEST_SAMPLES} échantillons de test · {DATASET_VERSION}")
    st.caption("**Frameworks :** PyTorch · MLflow · DVC")


# ---------------------------------------------------------------------------
# Main Application Content
# ---------------------------------------------------------------------------
col_input, col_output = st.columns([1, 1], gap="large")

with col_input:
    st.markdown("### 📥 Document d'Entrée")

    uploaded_file = st.file_uploader(
        "Téléversez une image de document ou texte manuscrit",
        type=["png", "jpg", "jpeg", "webp", "bmp"]
    )

    # Exemples d'images pré-packagées pour test rapide (compatibles Cloud)
    st.caption("Ou essayez un exemple de test rapide :")
    example_cols = st.columns(3)

    example_dir = Path("assets/examples")
    examples = []
    try:
        manifest_path = example_dir / "manifest.json"
        if manifest_path.exists():
            examples = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Fallback : premiers exemples du split de test local si présents
        if not examples:
            test_labels_path = Path("data/splits/test/labels.json")
            test_images_dir = Path("data/splits/test/images")
            if test_labels_path.exists():
                labels = json.loads(test_labels_path.read_text(encoding="utf-8"))
                for fname in sorted(labels.keys())[:3]:
                    if (test_images_dir / fname).exists():
                        examples.append({
                            "file": str(test_images_dir / fname),
                            "label": labels[fname],
                        })
    except Exception:
        examples = []

    sample_img = None
    for idx, col in enumerate(example_cols):
        if idx >= len(examples):
            break
        ex = examples[idx]
        ex_file = Path(ex["file"])
        if not ex_file.is_absolute() and not ex_file.exists():
            ex_file = example_dir / ex["file"]
        short_label = (ex.get("label") or ex_file.stem)[:16]
        if col.button(f"📄 {short_label}", key=f"example_{idx}"):
            sample_img = str(ex_file)

    image_to_process = None

    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file).convert("RGB")
        st.image(image_to_process, caption="Document Téléversé", use_container_width=True)
    elif sample_img is not None:
        try:
            image_to_process = Image.open(sample_img).convert("RGB")
            st.image(image_to_process, caption=f"Exemple : {sample_img}", use_container_width=True)
        except Exception as e:
            st.warning("Exemple non disponible sur cette instance.")

with col_output:
    st.markdown("### 📝 Transcription & Résultats")

    if image_to_process is not None:
        img_np = np.array(image_to_process)

        if st.button("⚡ Lancer la Reconnaissance OCR", type="primary"):
            with st.spinner("Analyse neuronale et extraction du texte en cours..."):
                t_start = time.time()

                selected_engine = "easyocr" if "EasyOCR" in engine_choice else "crnn"
                res = predictor.predict_image(
                    img_np,
                    use_beam_search=use_beam,
                    beam_width=beam_width,
                    engine=selected_engine
                )

                final_text = res.get("text", "")
                if not final_text.strip():
                    final_text = "(Aucun texte détecté avec un seuil de confiance suffisant)"

                avg_conf = res.get("confidence", 0.0)
                elapsed_ms = res.get("latency_ms", (time.time() - t_start) * 1000)
                engine_used = res.get("engine", "Custom CRNN (PyTorch + CTC)")
                details = res.get("details", [])

                # Affichage des métriques clés
                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.markdown(
                    f"""<div class="metric-box">
                        <div class="metric-val">{avg_conf:.1f}%</div>
                        <div class="metric-lbl">Confiance</div>
                    </div>""", unsafe_allow_html=True
                )
                m_col2.markdown(
                    f"""<div class="metric-box">
                        <div class="metric-val">{elapsed_ms:.0f} ms</div>
                        <div class="metric-lbl">Temps de Réponse</div>
                    </div>""", unsafe_allow_html=True
                )
                m_col3.markdown(
                    f"""<div class="metric-box">
                        <div class="metric-val">{len(final_text)}</div>
                        <div class="metric-lbl">Caractères</div>
                    </div>""", unsafe_allow_html=True
                )

                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader("Texte Transcrit :")
                st.text_area(
                    label="Résultat de la transcription",
                    label_visibility="collapsed",
                    value=final_text,
                    height=180
                )

                st.caption(f"Moteur utilisé : **{engine_used}**")
                if selected_engine == "crnn":
                    st.warning(
                        "⚠️ **Limite CRNN** : texte court imprimé/majuscules — resultat peu fiable "
                        "sur un manuscrit cursif ou un document multi-lignes. Relancez avec "
                        "**🌐 EasyOCR** pour ce type d'image.",
                        icon="⚠️",
                    )

                # Téléchargement du résultat
                st.download_button(
                    label="📥 Télécharger la transcription (TXT)",
                    data=final_text,
                    file_name="transcription_ocr.txt",
                    mime="text/plain"
                )

                if details:
                    with st.expander("🔍 Détail des zones et confiances par mot"):
                        st.json(details)
    else:
        st.info("👈 Téléversez une image dans le panneau de gauche pour démarrer l'analyse.")


# ---------------------------------------------------------------------------
# Footer MLOps
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #6b7280; font-size: 0.88rem;">
        Projet <b>Smart OCR MLOps</b> • Conçu avec PyTorch, Streamlit, FastAPI, MLflow & DVC<br>
        Déploiement Continu via GitHub Actions & Docker Conteneurisé
    </div>
    """,
    unsafe_allow_html=True
)
