import io
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from gtts import gTTS
import numpy as np

# 1. மொபைல் கேமரா படங்களுக்கான அளவு வரம்புகள்
MAX_IMAGE_PIXELS = 60_000_000
MAX_UPLOAD_SIZE_MB = 25
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
DISPLAY_MAX_DIMENSION = 1024
MODEL_INPUT_SIZE = (512, 512)

def preprocess_mobile_image(uploaded_file) -> dict:
    if uploaded_file is None:
        return {"error": "கோப்பு இல்லை"}
    
    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        raw_img = Image.open(uploaded_file)
        raw_img.load()
        
        orig_w, orig_h = raw_img.size
        megapixels = (orig_w * orig_h) / 1_000_000
        
        oriented_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        
        display_img = oriented_img.copy()
        was_resized = False
        if max(display_img.size) > DISPLAY_MAX_DIMENSION:
            display_img.thumbnail((DISPLAY_MAX_DIMENSION, DISPLAY_MAX_DIMENSION), Image.Resampling.LANCZOS)
            was_resized = True
            
        return {
            "image": display_img,
            "meta": {
                "orig_resolution": f"{orig_w}x{orig_h}",
                "orig_megapixels": round(megapixels, 2),
                "is_resized": was_resized,
                "exif_corrected": True
            }
        }
    except Exception as e:
        return {"error": str(e)}

# உரத் தரவுகள்
crop_fertilizer_data = {
    "நெல் (Paddy)": {"npk": "19:19:19", "advice": "1.5x அளவு நீர் பாய்ச்சவும்"},
    "வாழை (Banana)": {"npk": "13:0:45", "advice": "2.5x அளவு நீர் பாய்ச்சவும்"},
    "கரும்பு (Sugarcane)": {"npk": "17:17:17", "advice": "2.0x அளவு நீர் பாய்ச்சவும்"},
    "தக்காளி (Tomato)": {"npk": "19:19:19", "advice": "1.0x அளவு நீர் பாய்ச்சவும்"},
    "கத்தரி (Brinjal)": {"npk": "19:19:19", "advice": "1.0x அளவு நீர் பாய்ச்சவும்"},
    "மிளகாய் (Chilli)": {"npk": "19:19:19", "advice": "0.9x அளவு நீர் பாய்ச்சவும்"}
}

st.title("PasumaiAI (பசுமை AI) - பயிர் நோய் & பூச்சி மேலாண்மை")

crop_options = list(crop_fertilizer_data.keys())
selected_crop = st.selectbox("பயிரைத் தேர்ந்தெடுக்கவும்", crop_options)

uploaded_file = st.file_uploader("பயிர் இலையின் புகைப்படத்தைப் பதிவேற்றவும்", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    prep_result = preprocess_mobile_image(uploaded_file)
    
    if "error" in prep_result:
        st.error(f"பிழை: {prep_result['error']}")
    else:
        st.image(prep_result["image"], caption="பதிவேற்றப்பட்ட இலை")
        
        # மாதிரி பகுப்பாய்வு உருவகப்படுத்துதல்
        st.info("இலை பகுப்பாய்வு செய்யப்படுகிறது...")
        
        # மாதிரி முடிவுகள் (உதாரணத்திற்கு)
        category_name = "சாறு உறிஞ்சும் பூச்சிகள் (Sap Sucking Pests)"
        symptoms_desc = "இலைகளின் அடியில் சிறிய பூச்சிகள் காணப்படுகின்றன, இலைகள் சற்று மஞ்சள் நிறமாக மாறத் தொடங்கியுள்ளன."
        pest_advice = "மீன் அமிலம் 1 லிட்டர் தண்ணீருக்கு 3 மி.லி கலந்து 15 நாட்களுக்கு ஒருமுறை தெளிக்கவும். அல்லது வேப்பெண்ணெய் 1 லிட்டர் தண்ணீருக்கு 2 மி.லி கலந்து தெளிக்கவும்."
        npk_advice = crop_fertilizer_data[selected_crop]["npk"]
        irrigation_advice = crop_fertilizer_data[selected_crop]["advice"]
        
        st.success(f"கண்டறியப்பட்ட நிலை: {category_name}")
        
        with st.expander("அறிகுறிகள்", expanded=True):
            st.write(symptoms_desc)
            
        with st.expander("பூச்சி மற்றும் நோய் கட்டுப்பாடு"):
            st.markdown(pest_advice)
            
        with st.expander("NPK உர அளவுகள்"):
            st.markdown(f"பரிந்துரைக்கப்படும் NPK: **{npk_advice}**")
            
        with st.expander("நீர்ப்பாசன வழிகாட்டுதல்"):
            st.markdown(irrigation_advice)
            
        # தமிழ் குரல் ஆலோசனை
        voice_text = f"தேர்ந்தெடுக்கப்பட்ட பயிர் {selected_crop}. கண்டறியப்பட்ட நிலை {category_name}. அறிகுறிகள் {symptoms_desc}. பூச்சி மற்றும் நோய் கட்டுப்பாடு {pest_advice}. உர தேவை {npk_advice}. {irrigation_advice}"
        
        try:
            tts = gTTS(text=voice_text, lang="ta")
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            st.subheader("தமிழ் குரல் ஆலோசனை (Tamil Voice Alert)")
            st.audio(fp, format="audio/mp3")
        except Exception as e:
            st.warning("குரல் ஆலோசனையை உருவாக்க முடியவில்லை.")
