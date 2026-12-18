# PasumaiAI (பசுமைAI) - முழுமையான app.py
# மொபைல் கேமரா (12MP–50MP+) படச் செயலாக்கம் (Pillow / EXIF Auto-Rotate &amp; Auto-Downscale),
# பூச்சிகள் (சாறு உறிஞ்சும் பூச்சிகள், இலை உண்ணும் புழுக்கள்) மற்றும் நோய்கள் (இலைப் புள்ளி, இலைக் கருகல், மஞ்சள் நோய்) கண்டறிதல்,
# NPK &amp; நுண்ணூட்டச்சத்து உர அளவுகள், பயிர் வாரியான துல்லியமான நீர்ப்பாசன வழிகாட்டுதல்,
# தமிழ் குரல் ஆலோசனை (gTTS) மற்றும் பிழைகளின்றி இயங்கும் st.session_state மேலாண்மை

import io
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from gtts import gTTS
import numpy as np

# 1. மொபைல் கேமரா படங்களுக்கான தானியங்கி அளவு வரம்புகள் (12MP - 50MP+ ஆதரவு)
Image.MAX_IMAGE_PIXELS = 60_000_000      # 60MP வரை DecompressionBomb பாதுகாப்பு வரம்பு
MAX_UPLOAD_SIZE_MB = 25                # 50MP மொபைல் புகைப்படங்களுக்காக 25 MB வரை அனுமதி
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
DISPLAY_MAX_DIMENSION = 1024           # திரையில் வேகமாகக் காட்ட அதிகபட்ச அகலம்/உயரம் (px)
MODEL_INPUT_SIZE = (512, 512)          # AI இலைப் பகுப்பாய்விற்கான நிலையான அளவு (px)


def preprocess_mobile_image(uploaded_file) -&gt; tuple[Image.Image, dict]:
    """
    12MP - 50MP மொபைல் போன் புகைப்படங்களைச் சரிபார்த்து, EXIF சுழற்சியைத் திருத்தி,
    நினைவகம் (RAM) அதிகமாகாமல் தானாகவே அளவு மாற்றி (Auto-Downscale) வழங்குகிறது.
    """
    original_size_mb = uploaded_file.size / (1024 * 1024)

    # கோப்பு சிதைந்துள்ளதா எனச் சரிபார்த்தல்
    probe_img = Image.open(uploaded_file)
    probe_img.verify()
    uploaded_file.seek(0)

    raw_img = Image.open(uploaded_file)
    orig_w, orig_h = raw_img.size
    megapixels = (orig_w * orig_h) / 1_000_000

    # மொபைல் கேமரா EXIF Orientation (Portrait/Landscape) தானியங்கி திருத்தம்
    oriented_img = ImageOps.exif_transpose(raw_img).convert("RGB")

    # 12MP–50MP படங்களை திரையில் காட்ட 1024px-க்குள் தானாகச் சுருக்குதல்
    display_img = oriented_img.copy()
    was_resized = False
    if max(display_img.size) &gt; DISPLAY_MAX_DIMENSION:
        display_img.thumbnail(
            (DISPLAY_MAX_DIMENSION, DISPLAY_MAX_DIMENSION),
            Image.Resampling.LANCZOS,
        )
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


# 2. பயிர் இலை ஆய்வு, பூச்சி கட்டுப்பாடு, NPK உரம் &amp; நீர்ப்பாசன வழிகாட்டி தரவுத்தளம்
CROP_ADVISORY_DB = {
    "healthy": {
        "category": "ஆரோக்கியமான இலை (Healthy Leaf)",
        "symptoms": "இலைகள் அடர் பச்சை நிறத்தில் புள்ளிகள், சுருள் அல்லது பூச்சி சேதமின்றி ஆரோக்கியமாக உள்ளன.",
        "pest_control": "• பூச்சித் தாக்குதல் இல்லை. முன்னெச்சரிக்கையாக 15 நாட்களுக்கு ஒருமுறை வேப்ப எண்ணெய் (Neem Oil 3%) 3 மி.லி/லிட்டர் தெளிக்கலாம்.",
        "npk_fertilizer": (
            "• NPK உர அளவு: வளர்ச்சியைத் தக்கவைக்க NPK (19:19:19) கரையும் உரத்தை 1 லிட்டர் தண்ணீருக்கு 5 கிராம் வீதம் "
            "15 நாட்களுக்கு ஒருமுறை இலைவழி உரமாகத் தெளிக்கவும்.\n"
            "• இயற்கை உரம்: மண் வளத்திற்கு ஏக்கருக்கு 2–3 டன் மக்கிய தொழுஉரம் அல்லது மண்புழு உரம் இடவும்."
        ),
        "irrigation_rule": (
            "• அடிப்படை அளவு: ஒரு செடிக்கு 1.5 – 2.0 லிட்டர் தண்ணீர் (ஏக்கருக்கு சுமார் 15,000 – 20,000 லிட்டர்) வீதம் "
            "2 நாட்களுக்கு ஒருமுறை பாய்ச்சவும்.\n"
            "• நேரம்: அதிகாலை 6–8 மணிக்குள் அல்லது மாலை 5 மணிக்கு மேல் வேர்ப்பகுதியில் மட்டும் பாய்ச்சவும்."
        ),
        "water_multiplier": 1.0,
    },
    "sucking_pests_chlorosis": {
        "category": "சாறு உறிஞ்சும் பூச்சிகள் &amp; இலை சுருள் / மஞ்சள் நோய் (Whitefly, Aphids, Thrips &amp; Chlorosis)",
        "symptoms": (
            "இலைகள் மஞ்சளாக மாறுதல், ஓரங்கள் மேல்நோக்கி அல்லது கீழ்நோக்கிச் சுருளுதல், "
            "இலையின் அடிப்பகுதியில் வெள்ளை ஈக்கள் (Whiteflies), அசுவினி (Aphids) அல்லது இலைப்பேன் (Thrips) காணப்படுதல்."
        ),
        "pest_control": (
            "• இயற்கை முறை: வேப்ப எண்ணெய் (Neem Oil 3%) 3 மி.லி + காதி சோப்பு கரைசல் 1 கிராம்/லிட்டர் தண்ணீரில் கலந்து தெளிக்கவும். "
            "ஏக்கருக்கு 12 மஞ்சள் ஒட்டும் பொறிகள் (Yellow Sticky Traps) மற்றும் 8 நீல ஒட்டும் பொறிகள் வைக்கவும்.\n"
            "• ரசாயன முறை: இமிடாக்ளோபிரிட் (Imidacloprid 17.8% SL) 0.5 மி.லி அல்லது தயோமெத்தாக்சம் (Thiamethoxam 25% WG) "
            "0.5 கிராம் வீதம் 1 லிட்டர் தண்ணீரில் கலந்து தெளிக்கவும்."
        ),
        "npk_fertilizer": (
            "• NPK &amp; நுண்ணூட்டச்சத்து அளவு: பச்சையம் அதிகரிக்க மெக்னீசியம் சல்பேட் (Magnesium Sulphate) 5 கிராம் + "
            "1% யூரியா (10 கிராம்) + NPK (13:0:45) 5 கிராம் ஆகியவற்றை 1 லிட்டர் தண்ணீரில் கரைத்து இலைவழி உரமாகத் தெளிக்கவும்."
        ),
        "irrigation_rule": (
            "• அடிப்படை அளவு: மண் வறண்டு போகாமல் ஒரு செடிக்கு 1.5 – 2.0 லிட்டர் தண்ணீர் வீதம் 2 நாட்களுக்கு ஒருமுறை சீராகப் பாய்ச்சவும்.\n"
            "• குறிப்பு: உரமிட்டவுடன் லேசாக நீர் பாய்ச்சுவது வேர்கள் ஊட்டச்சத்தை எளிதில் உறிஞ்ச உதவும்."
        ),
        "water_multiplier": 1.0,
    },
    "leaf_eating_caterpillars": {
        "category": "இலை உண்ணும் புழுக்கள் &amp; துளைப்பான்கள் (Leaf-Eating Caterpillars &amp; Borers)",
        "symptoms": "இலைகளில் ஒழுங்கற்ற துளைகள், இலை நரம்புகள் மட்டும் எஞ்சியிருத்தல் மற்றும் இலைகளில் புழுக்களின் எச்சம் காணப்படுதல்.",
        "pest_control": (
            "• இயற்கை முறை: பேசில்லஸ் துரிஞ்சியென்சிஸ் (Bacillus thuringiensis - Bt) 2 கிராம்/லிட்டர் அல்லது "
            "5% வேப்பங்கொட்டை சாறு (NSKE 5%) தெளிக்கவும். ஏக்கருக்கு 5 இனக்கவர்ச்சிப் பொறிகள் (Pheromone Traps) அமைக்கவும்.\n"
            "• ரசாயன முறை: எமாமெக்டின் பென்சோயேட் (Emamectin Benzoate 5% SG) 0.4 கிராம் அல்லது "
            "குளோரான்ட்ரானிலிப்ரோல் (Chlorantraniliprole 18.5% SC) 0.3 மி.லி வீதம் 1 லிட்டர் தண்ணீரில் கலந்து மாலை வேளையில் தெளிக்கவும்."
        ),
        "npk_fertilizer": (
            "• NPK &amp; மீட்பு உரம்: இலை சேதத்திலிருந்து பயிர் விரைவாக மீள NPK (19:19:19) 4 கிராம் + "
            "கடல்பாசி சாறு (Seaweed Extract) 2 மி.லி/லிட்டர் தண்ணீரில் கலந்து தெளிக்கவும்."
        ),
        "irrigation_rule": (
            "• அடிப்படை அளவு: வழக்கமான அளவில் (செடிக்கு 1.5 லிட்டர்) சொட்டு நீர்ப்பாசனம் (Drip Irrigation) மூலம் வேருக்கு மட்டும் நீர் விடவும்."
        ),
        "water_multiplier": 1.0,
    },
    "leaf_spot": {
        "category": "இலைப் புள்ளி நோய் (Leaf Spot Disease - Cercospora / Alternaria)",
        "symptoms": "இலைகளில் பழுப்பு அல்லது கருப்பு நிற வட்டப் புள்ளிகள் தோன்றி, இலைகள் மஞ்சளாகி உதிர்தல்.",
        "pest_control": (
            "• பூஞ்சாணக் கொல்லி: மான்கோசெப் (Mancozeb 75% WP) 2 கிராம் அல்லது கார்பென்டாசிம் (Carbendazim 50% WP) "
            "1 கிராம் வீதம் 1 லிட்டர் தண்ணீரில் கலந்து 10 நாட்கள் இடைவெளியில் 2 முறை தெளிக்கவும்.\n"
            "• இயற்கை மருந்து: சூடோமோனாஸ் ஃப்ளோரசன்ஸ் (Pseudomonas fluorescens) 10 கிராம்/லிட்டர் தெளிக்கவும்."
        ),
        "npk_fertilizer": (
            "• NPK உர மாற்றம்: தழைச்சத்து (Urea / அதிக N) உரத்தைத் தற்காலிகமாக நிறுத்தி, "
            "நோய் எதிர்ப்பு சக்திக்கு பொட்டாஷ் (MOP / SOP அல்லது NPK 0:0:50) 5 கிராம்/லிட்டர் தெளிக்கவும்."
        ),
        "irrigation_rule": (
            "• அடிப்படை அளவு: வழக்கமான அளவை விட 25% குறைத்து, ஒரு செடிக்கு 1.0 – 1.2 லிட்டர் தண்ணீர் வீதம் "
            "3 நாட்களுக்கு ஒருமுறை சொட்டு நீர்ப்பாசனம் மூலம் மட்டும் விடவும்.\n"
            "• எச்சரிக்கை: தெளிப்பு நீர்ப்பாசனத்தை (Sprinkler) தவிர்க்கவும்; இலைகளில் நீர் தேங்கக் கூடாது."
        ),
        "water_multiplier": 0.75,
    },
    "leaf_blight": {
        "category": "இலைக் கருகல் நோய் (Leaf Blight Disease)",
        "symptoms": "இலைகளின் நுனி மற்றும் ஓரங்களில் தீய்ந்தது போன்ற பழுப்பு நிறக் கருகல் ஏற்பட்டு இலை காய்ந்துவிடுதல்.",
        "pest_control": (
            "• பூஞ்சாணக் கொல்லி: காப்பர் ஆக்ஸிகுளோரைடு (Copper Oxychloride 50% WP) 2.5 கிராம் அல்லது "
            "அசோக்ஸிஸ்ட்ரோபின் (Azoxystrobin 23% SC) 1 மி.லி வீதம் 1 லிட்டர் தண்ணீரில் கலந்து தெளிக்கவும்."
        ),
        "npk_fertilizer": (
            "• NPK &amp; நுண்ணூட்டச்சத்து: அதிகப்படியான யூரியா (N) இடுவதைத் தவிர்த்து, "
            "பொட்டாஷ் கலந்த NPK (0:52:34) 4 கிராம் + நுண்ணூட்டச்சத்து கலவை (Micronutrient Mixture) 2 கிராம்/லிட்டர் தெளிக்கவும்."
        ),
        "irrigation_rule": (
            "• அடிப்படை அளவு: செடிக்கு 1.2 – 1.5 லிட்டர் தண்ணீர் வீதம் 2–3 நாட்களுக்கு ஒருமுறை காலை வேளையில் மட்டும் பாய்ச்சவும்.\n"
            "• வடிகால்: வயலில் தண்ணீர் தேங்காமல் வடிகால் வசதி செய்யவும்."
        ),
        "water_multiplier": 0.85,
    },
}

# 3. பயிர் வாரியான நீர்ப்பாசனக் காரணி (Crop Water Factor)
CROP_WATER_FACTOR = {
    "நெல் (Paddy)": 1.5,
    "வாழை (Banana)": 2.5,
    "கரும்பு (Sugarcane)": 2.0,
    "தக்காளி (Tomato)": 1.0,
    "கத்தரி (Brinjal)": 1.0,
    "மிளகாய் (Chilli)": 0.9,
}

# 4. Session State (st.session_state) பிழைகளின்றி நிர்வகித்தல்
DEFAULT_STATE = {
    "analysis_done": False,
    "selected_crop": "நெல் (Paddy)",
    "category_name": "",
    "symptoms_desc": "",
    "pest_advice": "",
    "npk_advice": "",
    "irrigation_advice": "",
    "image_meta": None,
    "audio_bytes": None,
    "last_file_signature": None,
}

for key, default_val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


def analyze_leaf_image(img: Image.Image, crop_name: str) -&gt; dict:
    """
    512x512 அளவிற்கு மாற்றப்பட்ட இலையின் RGB நிறமாலை மற்றும் துளை/புள்ளி பண்புகளை ஆய்வு செய்து
    நோய்/பூச்சி, NPK உரம் மற்றும் பயிர் வாரியான நீர்ப்பாசன அளவைக் கணக்கிடுகிறது.
    """
    model_img = img.copy()
    model_img.thumbnail(MODEL_INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = np.array(model_img, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[2] &gt;= 3:
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]

        red_mean = float(np.mean(r))
        green_mean = float(np.mean(g))
        blue_mean = float(np.mean(b))

        # இலைத் துளைகள் / மிக பிரகாசமான பின்னணி புள்ளிகள் விகிதம் (Caterpillar holes indicator)
        bright_hole_ratio = float(np.mean((r &gt; 215) &amp; (g &gt; 215) &amp; (b &gt; 215)))
        # அடர் பழுப்பு/கருப்பு புள்ளிகள் விகிதம் (Leaf spot indicator)
        dark_spot_ratio = float(np.mean((r &lt; 75) &amp; (g &lt; 75) &amp; (b &lt; 75)))
    else:
        red_mean = green_mean = blue_mean = 0.0
        bright_hole_ratio = dark_spot_ratio = 0.0

    # வகைப்பாடு தர்க்கம் (Classification Logic)
    if bright_hole_ratio &gt; 0.18 and green_mean &gt; 95:
        record = CROP_ADVISORY_DB["leaf_eating_caterpillars"]
    elif red_mean &gt; 140 and green_mean &gt; 130 and blue_mean &lt; 95:
        record = CROP_ADVISORY_DB["sucking_pests_chlorosis"]
    elif red_mean &gt; green_mean + 15:
        record = CROP_ADVISORY_DB["leaf_blight"]
    elif dark_spot_ratio &gt; 0.14 or green_mean &lt;= 110:
        record = CROP_ADVISORY_DB["leaf_spot"]
    else:
        record = CROP_ADVISORY_DB["healthy"]

    crop_factor = CROP_WATER_FACTOR.get(crop_name, 1.0)
    disease_mult = record["water_multiplier"]
    min_water = 1.5 * crop_factor * disease_mult
    max_water = 2.0 * crop_factor * disease_mult

    crop_specific_water = (
        f"• **{crop_name} (காரணி {crop_factor}x) துல்லியமான தண்ணீர் அளவு:** "
        f"ஒரு செடிக்கு **{min_water:.2f} – {max_water:.2f} லிட்டர்** வீதம் பாய்ச்சவும்.\n"
        f"{record['irrigation_rule']}"
    )

    return {
        "category": record["category"],
        "symptoms": record["symptoms"],
        "pest_control": record["pest_control"],
        "npk_fertilizer": record["npk_fertilizer"],
        "irrigation": crop_specific_water,
    }


def generate_tamil_audio(text: str) -&gt; bytes:
    """gTTS மூலம் தமிழ் குரல் ஆடியோவை MP3 பைட்டுகளாக உருவாக்குகிறது."""
    clean_text = text.replace("*", "").replace("•", "")
    tts = gTTS(text=clean_text, lang="ta")
    audio_fp = io.BytesIO()
    tts.write_to_fp(audio_fp)
    audio_fp.seek(0)
    return audio_fp.read()


# 5. Streamlit பயனர் இடைமுகம் (UI Layout)
st.set_page_config(page_title="PasumaiAI (பசுமைAI)", page_icon="🌱", layout="centered")
st.title("🌱 பசுமை ஏஐ (PasumaiAI)")
st.subheader("பயிர் இலை ஆய்வு, பூச்சி கட்டுப்பாடு, NPK உரம் &amp; நீர்ப்பாசன வழிகாட்டி")

crop_options = list(CROP_WATER_FACTOR.keys())
current_crop_idx = (
    crop_options.index(st.session_state["selected_crop"])
    if st.session_state["selected_crop"] in crop_options
    else 0
)

selected_crop = st.selectbox(
    "பயிர் வகையைத் தேர்ந்தெடுக்கவும் (Select Crop):",
    crop_options,
    index=current_crop_idx,
)

# பயிர் மாற்றப்பட்டால் முந்தைய முடிவைப் புதுப்பிக்கத் தயாராக்குதல்
if selected_crop != st.session_state["selected_crop"]:
    st.session_state["selected_crop"] = selected_crop
    st.session_state["analysis_done"] = False
    st.session_state["audio_bytes"] = None

uploaded_file = st.file_uploader(
    "பயிர் இலையின் புகைப்படத்தைத் தேர்வு செய்யவும் (12MP–50MP மொபைல் படங்கள் ஆதரிக்கப்படும்):",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    if uploaded_file.size &gt; MAX_UPLOAD_SIZE_BYTES:
        st.error(
            f"கோப்பின் அளவு மிக அதிகமாக உள்ளது ({uploaded_file.size / (1024 * 1024):.1f} MB). "
            f"தயவுசெய்து {MAX_UPLOAD_SIZE_MB} MB-க்கு குறைவான படத்தைப் பதிவேற்றவும்."
        )
    else:
        try:
            display_image, img_meta = preprocess_mobile_image(uploaded_file)
            st.session_state["image_meta"] = img_meta

            st.image(
                display_image,
                caption=f"பதிவேற்றப்பட்ட பயிர் இலை ({img_meta['orig_resolution']} → {img_meta['processed_resolution']})",
                use_container_width=True,
            )

            if img_meta["was_resized"]:
                st.caption(
                    f"📱 மொபைல் கேமரா புகைப்படம் ({img_meta['megapixels']} MP, {img_meta['orig_size_mb']} MB) "
                    f"EXIF சுழற்சி சரிசெய்யப்பட்டு {img_meta['processed_resolution']} அளவிற்கு மாற்றப்பட்டுள்ளது."
                )

            file_signature = f"{uploaded_file.name}_{uploaded_file.size}_{selected_crop}"
            if st.session_state["last_file_signature"] != file_signature:
                st.session_state["last_file_signature"] = file_signature
                st.session_state["analysis_done"] = False
                st.session_state["audio_bytes"] = None

            if st.button("🔍 இலையைப் பகுப்பாய்வு செய் (Analyze Leaf)") or not st.session_state["analysis_done"]:
                with st.spinner("இலை ஆய்வு, பூச்சி/நோய் கண்டறிதல், NPK உரம் &amp; நீர்ப்பாசன அளவு கணக்கிடப்படுகிறது..."):
                    try:
                        result = analyze_leaf_image(display_image, selected_crop)
                        st.session_state["category_name"] = result["category"]
                        st.session_state["symptoms_desc"] = result["symptoms"]
                        st.session_state["pest_advice"] = result["pest_control"]
                        st.session_state["npk_advice"] = result["npk_fertilizer"]
                        st.session_state["irrigation_advice"] = result["irrigation"]
                        st.session_state["analysis_done"] = True
                    except Exception as model_err:
                        st.session_state["analysis_done"] = False
                        st.error(f"இலைப் பகுப்பாய்வில் பிழை ஏற்பட்டது: {model_err}")

                if st.session_state["analysis_done"]:
                    try:
                        speech_text = (
                            f"தேர்ந்தெடுக்கப்பட்ட பயிர்: {st.session_state['selected_crop']}. "
                            f"கண்டறியப்பட்ட நிலை: {st.session_state['category_name']}. "
                            f"அறிகுறி: {st.session_state['symptoms_desc']} "
                            f"பூச்சி மற்றும் நோய் கட்டுப்பாடு: {st.session_state['pest_advice']} "
                            f"உரத் தேவை: {st.session_state['npk_advice']} "
                            f"நீர்ப்பாசன வழிகாட்டுதல்: {st.session_state['irrigation_advice']}"
                        )
                        st.session_state["audio_bytes"] = generate_tamil_audio(speech_text)
                    except Exception as tts_err:
                        st.session_state["audio_bytes"] = None
                        st.warning(f"தமிழ் குரல் ஆடியோவை உருவாக்க முடியவில்லை (இணைய இணைப்பைச் சரிபார்க்கவும்): {tts_err}")

        except Image.DecompressionBombError:
            st.error("படத்தின் பிக்சல் அளவு மிக அதிகமாக உள்ளது (60MP மேல்). தயவுசெய்து குறைந்த அளவிலான படத்தைப் பதிவேற்றவும்.")
        except UnidentifiedImageError:
            st.error("தவறான அல்லது சிதைந்த படக் கோப்பு. தயவுசெய்து சரியான JPG, PNG அல்லது WEBP படத்தைப் பதிவேற்றவும்.")
        except Exception as img_err:
            st.error(f"படத்தைத் திறப்பதில் பிழை ஏற்பட்டது: {img_err}")

# 6. Session State-இல் சேமிக்கப்பட்ட முடிவுகளைக் காண்பித்தல்
if st.session_state["analysis_done"]:
    st.divider()
    st.success(f"### 🩺 கண்டறியப்பட்ட நிலை: {st.session_state['category_name']}")

    with st.expander("📋 அறிகுறிகள் (Symptoms)", expanded=True):
        st.write(st.session_state["symptoms_desc"])

    with st.expander("🐛 பூச்சி &amp; நோய் கட்டுப்பாடு (Pest &amp; Disease Control)", expanded=True):
        st.markdown(st.session_state["pest_advice"])

    with st.expander("🧪 NPK &amp; நுண்ணூட்டச்சத்து உர அளவுகள் (NPK &amp; Fertilizer Dosage)", expanded=True):
        st.markdown(st.session_state["npk_advice"])

    with st.expander("💧 பயிர் வாரியான நீர்ப்பாசன வழிகாட்டுதல் (Crop-Specific Irrigation)", expanded=True):
        st.markdown(st.session_state["irrigation_advice"])

    if st.session_state["audio_bytes"]:
        st.subheader("🔊 தமிழ் குரல் ஆலோசனை (Tamil Voice Alert)")
        st.audio(st.session_state["audio_bytes"], format="audio/mp3")

    st.warning(
        "⚠️ **முக்கியப் பாதுகாப்பு எச்சரிக்கைகள்:**\n"
        "- பூச்சிக்கொல்லி மற்றும் பூஞ்சாணக் கொல்லிகளைப் பரிந்துரைக்கப்பட்ட அளவில் மட்டுமே காலை அல்லது மாலை வேளைகளில் தெளிக்கவும்.\n"
        "- மருந்து தெளிக்கும்போது முகக்கவசம் மற்றும் கையுறைகளை அணிவது அவசியம்.\n"
        "- அறுவடைக்கு 7–10 நாட்களுக்கு முன்பு ரசாயன மருந்துகள் தெளிப்பதைத் தவிர்க்கவும்."
    )
