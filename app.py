import streamlit as st
from PIL import Image
from gtts import gTTS
import numpy as np

# தலைப்பு
st.title("🌱 பாசிமை ஏஐ (PasumaiAI)")
st.subheader("ஸ்மார்ட் பயிர் நோய் மற்றும் நீர்ப்பாசன ஆலோசகர்")

# படம் பதிவேற்றும் பகுதி
uploaded_file = st.file_uploader(
    "பயிர் இலையின் படத்தை தேர்வு செய்யவும்...", type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="பதிவேற்றப்பட்ட பயிர் இலை", use_column_width=True)

    st.write("பகுப்பாய்வு செய்யப்படுகிறது...")

    # மாதிரி கண்டறிதல் (Lightweight model logic)
    # உண்மையான மாடலுக்கு பதில் ஒரு எளிய உதாரணம் காட்டப்பட்டுள்ளது
    disease_name = "இலைப்புள்ளி நோய் (Leaf Spot Disease)"
    remedy = (
        "முறையான பூச்சிக்கொல்லியைத் தெளிக்கவும் மற்றும் நீர்ப்பாசனத்தைக் சீராக்கவும்."
    )

    st.success(f"கண்டறியப்பட்ட நோய்: {disease_name}")
    st.info(f"பரிந்துரை: {remedy}")

    # Tamil Voice Alert Generation
    audio_text = f"எச்சரிக்கை: {disease_name}. {remedy}"
    tts = gTTS(text=audio_text, lang="ta")
    tts.save("alert.mp3")

    # ஆடியோ பிளேபேக்
    st.audio("alert.mp3", format="audio/mp3")

# அடிக்குறிப்பு
st.markdown("---")
st.write(
    "PasumaiAI - நவீன விவசாயத்திற்கான தொழில்நுட்ப முகப்பு"
)
