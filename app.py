"""
app.py — EmotiWave: Speech Emotion Recognition (Sunrise UI)
--------------------------------------------------------------
A warm, light-themed Streamlit UI on top of the CNN+LSTM model.
Run with:  streamlit run app.py
"""

import os
import sys
import time

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import librosa
import librosa.display
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_emotion, load_trained_model, EMOTION_EMOJIS, EMOTION_COLORS

st.set_page_config(
    page_title="EmotiWave | Speech Emotion Recognition",
    page_icon="🌅",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Quicksand', sans-serif;
}

.stApp {
    background: linear-gradient(160deg, #fff6ec 0%, #ffe8d6 40%, #ffd9c0 100%);
    color: #4a3728;
}

.hero {
    text-align: center;
    padding: 2.2rem 1rem 1rem 1rem;
}
.hero h1 {
    font-size: 2.7rem;
    font-weight: 700;
    background: linear-gradient(90deg, #ff7e5f, #feb47b, #ff9472);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero p { color: #8a6f5c; font-size: 1.02rem; }

.card {
    background: #fffaf3;
    border: 1px solid #ffd9b8;
    border-radius: 22px;
    padding: 1.7rem;
    box-shadow: 0 10px 30px rgba(255, 126, 95, 0.15);
    margin-bottom: 1.4rem;
}

.result-emoji { font-size: 5rem; text-align: center; animation: float 0.6s ease; }
@keyframes float {
    0% { transform: translateY(20px); opacity: 0; }
    100% { transform: translateY(0); opacity: 1; }
}
.result-label {
    text-align: center; font-size: 1.8rem; font-weight: 700; text-transform: capitalize;
    color: #d1552b;
}
.confidence-text { text-align: center; color: #8a6f5c; margin-bottom: 0.5rem; }

.stButton>button {
    background: linear-gradient(90deg, #ff7e5f, #feb47b);
    color: white; border: none; border-radius: 14px;
    padding: 0.6rem 1.6rem; font-weight: 700;
    box-shadow: 0 6px 16px rgba(255, 126, 95, 0.35);
    transition: 0.25s;
}
.stButton>button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(255, 126, 95, 0.5); }

footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🌅 EmotiWave</h1>
    <p>Upload a short voice clip and watch the model read the feeling behind it.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_trained_model()

model_path_exists = os.path.exists("models/emotion_model.h5")
if not model_path_exists:
    st.warning(
        "⚠️ No trained model found at `models/emotion_model.h5`.\n\n"
        "Train it first with:\n\n`python src/train_model.py --data_dir data/RAVDESS --epochs 60`",
        icon="⚠️",
    )

st.markdown('<div class="card">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Drop a .wav audio file here", type=["wav"])

if uploaded_file is not None:
    temp_path = "temp_audio.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.audio(uploaded_file, format="audio/wav")

    y, sr = librosa.load(temp_path, duration=3, offset=0.5)
    fig, ax = plt.subplots(figsize=(6, 1.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    librosa.display.waveshow(y, sr=sr, color="#ff7e5f", ax=ax)
    ax.axis("off")
    st.pyplot(fig)

    analyze = st.button("☀️ Reveal the Emotion", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze and model_path_exists:
        with st.spinner("Tuning in..."):
            model, classes = get_model()
            time.sleep(0.4)
            result = predict_emotion(temp_path, model=model, classes=classes)

        if result:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f'<div class="result-emoji">{result["emoji"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-label">{result["label"]}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="confidence-text">Confidence: {result["confidence"]*100:.1f}%</div>',
                unsafe_allow_html=True,
            )

            # Radial gauge instead of a bar chart -- distinct visual identity
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["confidence"] * 100,
                number={"suffix": "%", "font": {"color": "#4a3728", "size": 34}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8a6f5c"},
                    "bar": {"color": result["color"]},
                    "bgcolor": "#fff2e2",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 50], "color": "#ffe8d6"},
                        {"range": [50, 100], "color": "#ffd9c0"},
                    ],
                },
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", height=220,
                margin=dict(l=20, r=20, t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Small ranked list of all emotions (a lighter alternative to a full bar chart)
            sorted_probs = sorted(result["all_probs"].items(), key=lambda x: x[1], reverse=True)
            st.markdown('<div style="margin-top:0.5rem;">', unsafe_allow_html=True)
            for label, prob in sorted_probs:
                emoji = EMOTION_EMOJIS.get(label, "🎤")
                st.markdown(
                    f'<div style="display:flex; justify-content:space-between; padding:0.3rem 0.2rem; '
                    f'border-bottom:1px solid #ffe8d6;">'
                    f'<span>{emoji} {label.capitalize()}</span>'
                    f'<span style="color:#8a6f5c;">{prob*100:.1f}%</span></div>',
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
else:
    st.markdown('</div>', unsafe_allow_html=True)

