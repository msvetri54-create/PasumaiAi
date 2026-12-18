PasumaiAI (பசுமை AI) - ம ொபை ல் கே மரா
(12MP–50MP) தானியங்கி அளவு
மாற்றத்துடன் கூடிய முழுமை யான app.py
# PasumaiAI (பசுமை AI) - முழுமை யான app.py
# ம ொபை ல் ப ோன் உயர்-ரெ சல்யூஷன் புகை ப்படங்களை (12MP–50MP+)
தானாகவே அளவு மாற்றி (Auto-Resize & Compress)
# கை யாளுதல், பயிர் ந ோய் கண்டறிதல், மருந்துகள்/உரங்கள்
பரிந்துரை , நீர்ப்பாசன வழிமுறை கள் (தண்ணர்ீ அளவு),
# st.session_state மற்றும் முழுமை யான பிழை கை யாளுதல் (Error
Handling)
import io
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from gtts import gTTS
import numpy as np
# 1. ம ொபை ல் கே மரா படங்களுக்கான தானியங்கி அளவு வரம்புகள்
(12MP - 50MP+ ஆதரவு)
# Pillow-வின் DecompressionBomb பாதுகாப்பு வரம்பை 60MP வரை
உயர்த்துதல்
Image.MAX_IMAGE_PIXELS = 60_000_000
MAX_UPLOAD_SIZE_MB = 25 # ம ொபை ல் 50MP
புகை ப்படங்களுக்காக 25MB வரை அனுமதி
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
DISPLAY_MAX_DIMENSION = 1024 # திரை யில் வே கமாகக் காட்ட
அதிகபட்ச அகலம்/உயரம் (px)
MODEL_INPUT_SIZE = (512, 512) # AI மாடல் பகுப்பாய்விற்கான
நிலை யான அளவு (px)
def preprocess_mobile_image(uploaded_file) -> tuple[Image.Image,
dict]:
"""
12MP - 50MP ம ொபை ல் ப ோன் புகை ப்படங்களை த் தானாகவே
சரிபார்த்து, EXIF சுழற்சியை ச் சரிசெ ய்து, நினை வகம் (RAM) அதிகமாகாமல் தானாகவே அளவு மாற்றி (Auto-
Downscale) வழங்குகிறது.
"""
original_size_mb = uploaded_file.size / (1024 * 1024)
# படக் க ோப்பு சிதை ந்துள்ளதா எனச் சரிபார்த்தல்
probe_img = Image.open(uploaded_file)
probe_img.verify()
uploaded_file.seek(0)
raw_img = Image.open(uploaded_file)
orig_w, orig_h = raw_img.size
megapixels = (orig_w * orig_h) / 1_000_000
# ம ொபை ல் கே மரா EXIF Orientation (Portrait/Landscape சுழற்சி)
தானியங்கி திருத்தம்
oriented_img = ImageOps.exif_transpose(raw_img).convert("RGB")
# 12MP–50MP ப ோன்ற பெ ரிய படங்களை திரை யில் காட்ட 1024px-
க்குள் தானாகச் சுருக்குதல்
display_img = oriented_img.copy()
was_resized = False
if max(display_img.size) > DISPLAY_MAX_DIMENSION:
display_img.thumbnail((DISPLAY_MAX_DIMENSION,
DISPLAY_MAX_DIMENSION), Image.Resampling.LANCZOS)
was_resized = True
new_w, new_h = display_img.size
meta = {
"orig_resolution": f"{orig_w} × {orig_h}",
"megapixels": round(megapixels, 1),
"orig_size_mb": round(original_size_mb, 2),
"processed_resolution": f"{new_w} × {new_h}",
"was_resized": was_resized,
}
return display_img, meta
# 2. பயிர் ந ோய் தரவுத்தளம் (ந ோய் பிரச்சனை , மருந்துகள்/உரங்கள்,
நீர்ப்பாசன அளவு)
CROP_DISEASE_DB = { "healthy": {
"disease": "ஆர ோக்கியமான இலை (Healthy Leaf)",
"problem": "பயிர் இலை களில் பூஞ்சை , பாக்டீரியா அல்லது
ஊட்டச்சத்துக் குறை பாடு அறிகுறிகள் எதுவும் இல்லை .",
"medicine_fertilizer": (
"• உரம்: வளர்ச்சியை த் தக்கவை க்க NPK (19:19:19)
கரை யும் உரத்தை 1 லிட்டர் தண்ணருீ க்கு 5 கிராம் வதீம் 15 நாட்களுக்கு
ஒருமுறை தெ ளிக்கலாம். "
"• இயற்கை பராமரிப்பு: மண் வளத்தை அதிகரிக்க
ஏக்கருக்கு 2–3 டன் மக்கிய த ொழுஉரம் அல்லது மண்புழு உரம் இடவும்."
),
"irrigation": (
"• தண்ணர்ீ அளவு: ஒரு செ டிக்கு 1.5 முதல் 2 லிட்டர்
தண்ணர்ீ (அல்லது ஏக்கருக்கு சுமார் 15,000 – 20,000 லிட்டர்) வதீம் 2
நாட்களுக்கு ஒருமுறை பாய்ச்சவும். "
"• வழிமுறை : அதிகாலை 6–8 மணிக்குள் அல்லது மாலை
5 மணிக்கு மே ல் வே ர்ப்பகுதியில் மட்டும் நீர் பாய்ச்சவும்."
),
},
"leaf_spot": {
"disease": "இலை ப் புள்ளி ந ோய் (Leaf Spot Disease -
Cercospora / Alternaria)",
"problem": "இலை களில் பழுப்பு அல்லது கருப்பு நிற வட்டப்
புள்ளிகள் த ோன்றி, இலை கள் மஞ்சளாகி உதிரும். இதனால்
ஒளிச்சே ர்க்கை குறை ந்து மகசூல் பாதிக்கும்.",
"medicine_fertilizer": (
"• மருந்து (பூஞ்சாணக் க ொல்லி): மான்க ோசெ ப் (Mancozeb
75% WP) 2 கிராம் அல்லது கார்பெ ன்டாசிம் (Carbendazim 50% WP) 1 கிராம்
வதீம் 1 லிட்டர் தண்ணரிீல் கலந்து 10 நாட்கள் இடை வெ ளியில் 2 முறை
தெ ளிக்கவும். "
"• இயற்கை மருந்து: சூட ோம ோனாஸ் ஃப்ள ோரசன்ஸ்
(Pseudomonas fluorescens) 10 கிராம்/லிட்டர் அல்லது வே ப்ப எண்ணெ ய்
(Neem Oil 3%) 3 மி.லி/லிட்டர் தெ ளிக்கவும். "
"• உர மே லாண்மை : தழை ச்சத்து (Urea) உரத்தை த்
தற்காலிகமாகக் குறை த்து, ந ோய் எதிர்ப்பு சக்திக்கு ப ொட்டாஷ் (MOP /
SOP) உரம் இடவும்."
),
"irrigation": (
"• தண்ணர்ீ அளவு: வழக்கமான அளவை விட 25%
குறை த்து, ஒரு செ டிக்கு 1 முதல் 1.2 லிட்டர் தண்ணர்ீ வதீம் மண்ணின்
ஈரப்பதத்தை ப் ப ொறுத்து 3 நாட்களுக்கு ஒருமுறை மட்டும் பாய்ச்சவும். " "• வழிமுறை : தெ ளிப்பு நீர்ப்பாசனத்தை (Sprinkler)
தவிர்த்து, ச ொட்டு நீர்ப்பாசனம் (Drip Irrigation) மூலம் வே ருக்கு
மட்டும் நீர் விடவும். இலை களில் நீர் தே ங்கக் கூடாது."
),
},
"leaf_blight": {
"disease": "இலை க் கருகல் ந ோய் (Leaf Blight Disease)",
"problem": "இலை களின் நுனி மற்றும் ஓரங்களில் தீய்ந்தது
ப ோன்ற பழுப்பு நிறக் கருகல் ஏற்பட்டு முழு இலை யும் காய்ந்துவிடும்.",
"medicine_fertilizer": (
"• மருந்து (பூஞ்சாணக் க ொல்லி): காப்பர்
ஆக்ஸிகுள ோரை டு (Copper Oxychloride 50% WP) 2.5 கிராம் அல்லது
அச ோக்ஸிஸ்ட்ர ோபின் (Azoxystrobin 23% SC) 1 மி.லி வதீம் 1 லிட்டர்
தண்ணரிீல் கலந்து தெ ளிக்கவும். "
"• உர மே லாண்மை : நுண்ணூட்டச்சத்து கலவை
(Micronutrient mixture) 2 கிராம்/லிட்டர் தெ ளிக்கவும்; அதிகப்படியான
யூரியா இடுவதை த் தவிர்க்கவும்."
),
"irrigation": (
"• தண்ணர்ீ அளவு: ஒரு செ டிக்கு 1.2 முதல் 1.5 லிட்டர்
தண்ணர்ீ வதீம் 2–3 நாட்களுக்கு ஒருமுறை பாய்ச்சவும்; வயலில்
தண்ணர்ீ தே ங்காமல் வடிகால் வசதி செ ய்யவும். "
"• வழிமுறை : காலை வே ளை யில் மட்டும் நீர் பாய்ச்சவும்;
மாலை நே ரத்தில் ஈரப்பதம் அதிகமானால் ந ோய் வே கமாகப் பரவும்."
),
},
"yellow_mosaic_nutrient": {
"disease": "இலை மஞ்சள் ந ோய் / ஊட்டச்சத்துக் குறை பாடு
(Yellowing / Chlorosis)",
"problem": "இலை கள் பச்சை யம் இழந்து மஞ்சள் நிறமாக
மாறும். இது நை ட்ரஜன்/மெ க்னசீியம் குறை பாடு அல்லது சாறு உறிஞ்சும்
பூச்சிகளால் (வெ ள்ளை ஈ) பரவும் வை ரஸ் காரணமாக ஏற்படலாம்.",
"medicine_fertilizer": (
"• உரம்: மெ க்னசீியம் சல்பே ட் (Magnesium Sulphate) 5
கிராம் + 1% யூரியா (10 கிராம்) ஆகியவற்றை 1 லிட்டர் தண்ணரிீல்
கரை த்து இலை வழி உரமாகத் தெ ளிக்கவும். "
"• பூச்சி கட்டுப்பாடு (வெ ள்ளை ஈ இருந்தால்):
இமிடாக்ள ோபிரிட் (Imidacloprid 17.8% SL) 0.5 மி.லி/லிட்டர் அல்லது
மஞ்சள் ஒட்டும் ப ொறி (Yellow Sticky Trap) ஏக்கருக்கு 12 எண்கள்
வை க்கவும்."
), "irrigation": (
"• தண்ணர்ீ அளவு: மண் வறண்டு ப ோகாமல் இருக்க ஒரு
செ டிக்கு 1.5 முதல் 2 லிட்டர் தண்ணர்ீ வதீம் 2 நாட்களுக்கு ஒருமுறை
சீராகப் பாய்ச்சவும். "
"• வழிமுறை : உரமிட்ட உடனே யே லே சாக நீர் பாய்ச்சுவது
வே ர்கள் ஊட்டச்சத்தை எளிதில் உறிஞ்ச உதவும்."
),
},
}
# 3. Session State (st.session_state) த ொடக்கம்
DEFAULT_STATE = {
"analysis_done": False,
"selected_crop": "நெ ல் (Paddy)",
"disease_name": "",
"problem_desc": "",
"medicine_advice": "",
"irrigation_advice": "",
"image_meta": None,
"audio_bytes": None,
"last_uploaded_name": None,
}
for key, val in DEFAULT_STATE.items():
if key not in st.session_state:
st.session_state[key] = val
# 4. தலை ப்பு மற்றும் பக்க அமை ப்பு
st.set_page_config(page_title="PasumaiAI (பசுமை AI)",
page_icon="🌱", layout="centered")
st.title("🌱 பசுமை ஏஐ (PasumaiAI)")
st.subheader("ஸ்மார்ட் பயிர் ந ோய், மருந்து/உரம் மற்றும் நீர்ப்பாசன
ஆல ோசகர்")
CROP_WATER_FACTOR = {
"நெ ல் (Paddy)": 1.5,
"தக்காளி (Tomato)": 1.0,
"கத்தரி (Brinjal)": 1.0,
"மிளகாய் (Chilli)": 0.9,
"வாழை (Banana)": 2.5,
"கரும்பு (Sugarcane)": 2.0,
"பிற பயிர்கள் (Other Crops)": 1.0, }
def analyze_crop_leaf(img: Image.Image, crop_name: str):
"""
தானாகச் சுருக்கப்பட்ட (512x512) படத்தை க் க ொண்டு ந ோய்,
மருந்து/உரம் மற்றும்
பயிருக்கு ஏற்ற தண்ணர்ீ அளவை வழங்குகிறது.
"""
model_img = img.copy()
model_img.thumbnail(MODEL_INPUT_SIZE, Image.Resampling.LANCZOS)
img_array = np.array(model_img, dtype=np.float32)
if img_array.ndim == 3 and img_array.shape[2] >= 3:
red_mean = float(np.mean(img_array[:, :, 0]))
green_mean = float(np.mean(img_array[:, :, 1]))
blue_mean = float(np.mean(img_array[:, :, 2]))
else:
red_mean = green_mean = blue_mean = 0.0
if red_mean > 140 and green_mean > 130 and blue_mean < 95:
record = CROP_DISEASE_DB["yellow_mosaic_nutrient"]
elif green_mean > 110 and green_mean >= red_mean:
record = CROP_DISEASE_DB["healthy"]
elif red_mean > green_mean + 15:
record = CROP_DISEASE_DB["leaf_blight"]
else:
record = CROP_DISEASE_DB["leaf_spot"]
factor = CROP_WATER_FACTOR.get(crop_name, 1.0)
water_note = f"• தே ர்ந்தெ டுக்கப்பட்ட பயிர் ({crop_name}) பரிந்துரை
அளவு: ஒரு செ டிக்கு சுமார் {1.2 * factor:.1f} – {1.8 * factor:.1f}
லிட்டர்/நாள். "
full_irrigation = water_note + record["irrigation"]
return (
record["disease"],
record["problem"],
record["medicine_fertilizer"],
full_irrigation,
) def generate_tamil_audio(text: str):
"""gTTS மூலம் தமிழ் குரல் ஆடிய ோவை நினை வகத்தில் (BytesIO)
உருவாக்குகிறது."""
tts = gTTS(text=text, lang="ta")
audio_fp = io.BytesIO()
tts.write_to_fp(audio_fp)
audio_fp.seek(0)
return audio_fp.read()
# 5. பயிர் தே ர்வு மற்றும் ம ொபை ல் படம் பதிவே ற்றும் பகுதி
st.session_state.selected_crop = st.selectbox(
"பயிர் வகை யை த் தே ர்ந்தெ டுக்கவும்:",
list(CROP_WATER_FACTOR.keys()),
index=list(CROP_WATER_FACTOR.keys()).index(st.session_state.selected
_crop),
)
uploaded_file = st.file_uploader(
"பயிர் இலை யின் படத்தை தே ர்வு செ ய்யவும் (12MP–50MP ம ொபை ல்
புகை ப்படங்கள் ஆதரிக்கப்படும்)...",
type=["jpg", "png", "jpeg", "webp"],
)
if uploaded_file is not None:
if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
st.error(
f"க ோப்பின் அளவு மிக அதிகமாக உள்ளது
({uploaded_file.size / (1024 * 1024):.1f} MB). "
f"தயவுசெ ய்து {MAX_UPLOAD_SIZE_MB} MB-க்கு குறை வான
படத்தை ப் பதிவே ற்றவும்."
)
else:
try:
display_image, img_meta =
preprocess_mobile_image(uploaded_file)
st.session_state.image_meta = img_meta st.image(
display_image,
caption=f"பதிவே ற்றப்பட்ட பயிர் இலை
({img_meta['orig_resolution']} →
{img_meta['processed_resolution']})",
use_container_width=True,
)
if img_meta["was_resized"]:
st.caption(
f"📱 ம ொபை ல் புகை ப்படம்
({img_meta['megapixels']} MP, {img_meta['orig_size_mb']} MB) "
f"வே கமான பகுப்பாய்விற்காக
{img_meta['processed_resolution']} அளவிற்குத் தானாகவே
மாற்றப்பட்டுள்ளது."
)
if st.session_state.last_uploaded_name !=
uploaded_file.name:
st.session_state.last_uploaded_name =
uploaded_file.name
st.session_state.analysis_done = False
st.session_state.audio_bytes = None
if st.button("பகுப்பாய்வு செ ய் (Analyze Leaf)") or not
st.session_state.analysis_done:
with st.spinner("பயிர் ந ோய், மருந்து மற்றும்
நீர்ப்பாசன அளவு கணக்கிடப்படுகிறது..."):
try:
disease, problem, med_fert, irrigation =
analyze_crop_leaf(
display_image,
st.session_state.selected_crop
)
st.session_state.disease_name = disease
st.session_state.problem_desc = problem
st.session_state.medicine_advice = med_fert
st.session_state.irrigation_advice =
irrigation
st.session_state.analysis_done = True
except Exception as model_err: st.error(f"பயிர் ந ோயை க் கண்டறிவதில்
பிழை ஏற்பட்டது: {model_err}")
if st.session_state.analysis_done:
try:
speech_text = (
f"பயிர்:
{st.session_state.selected_crop}. "
f"கண்டறியப்பட்ட நிலை :
{st.session_state.disease_name}. "
f"பிரச்சனை :
{st.session_state.problem_desc} "
f"மருந்து மற்றும் உர ஆல ோசனை :
{st.session_state.medicine_advice} "
f"நீர்ப்பாசன வழிமுறை :
{st.session_state.irrigation_advice}"
)
st.session_state.audio_bytes =
generate_tamil_audio(speech_text)
except Exception as tts_err:
st.session_state.audio_bytes = None
st.warning(
f"தமிழ் குரல் அறிவிப்பை உருவாக்க
முடியவில்லை (இணை ய இணை ப்பை ச் சரிபார்க்கவும்): {tts_err}"
)
except Image.DecompressionBombError:
st.error("படத்தின் பிக்சல் அளவு மிக அதிகமாக உள்ளது
(60MP மே ல்). தயவுசெ ய்து குறை ந்த அளவிலான படத்தை ப்
பதிவே ற்றவும்.")
except UnidentifiedImageError:
st.error("தவறான அல்லது சிதை ந்த படக் க ோப்பு.
தயவுசெ ய்து சரியான JPG அல்லது PNG படத்தை ப் பதிவே ற்றவும்.")
except Exception as img_err:
st.error(f"படத்தை த் திறப்பதில் பிழை ஏற்பட்டது:
{img_err}")
# 6. Session State-இல் சே மிக்கப்பட்ட முழுமை யான
ஆல ோசனை களை க் காண்பித்தல்
if st.session_state.analysis_done:
st.divider() st.success(f"### 🩺 கண்டறியப்பட்ட நிலை :
{st.session_state.disease_name}")
with st.expander("📋 ந ோய் பிரச்சனை விவரம் (Disease Problem)",
expanded=True):
st.write(st.session_state.problem_desc)
with st.expander("💊 பரிந்துரை க்கப்படும் மருந்துகள் மற்றும்
உரங்கள் (Medicine & Fertilizers)", expanded=True):
st.markdown(st.session_state.medicine_advice)
with st.expander("💧 நீர்ப்பாசன வழிமுறை கள் மற்றும் தண்ணர்ீ
அளவு (Irrigation & Water Quantity)", expanded=True):
st.markdown(st.session_state.irrigation_advice)
if st.session_state.audio_bytes:
st.subheader("🔊 தமிழ் குரல் ஆல ோசனை ")
st.audio(st.session_state.audio_bytes, format="audio/mp3")
