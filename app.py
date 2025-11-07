import streamlit as st
from PIL import Image
import utils
import config

# Session state
if 'results' not in st.session_state:
    st.session_state.results = None

# UI
st.set_page_config(page_title="SLR",page_icon= ":loudspeaker:", layout="wide")

st.title("Multilingual Sign Language Translator :loudspeaker:")
st.write("This app recognizes a sequence of fingerspelled letters, combines them into a word, and translates it into a spoken language of your choice.")

# Load all models into cache
models, label_encoders = utils.load_sign_models(config.LANGUAGES)

# Sidebar
with st.sidebar:
    st.header("Controls")
    
    selected_lang_name = st.selectbox(
        "1. Select the sign language of the images:",
        config.LANGUAGES.keys()
    )
    
    selected_trans_lang_name = st.selectbox(
        "2. Select the target language for translation:",
        config.TRANSLATION_MODELS.keys()
    )
    
    uploaded_files = st.file_uploader(
        "3. Upload all images for the word you want to translate:", 
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if st.button("Translate Word", type="primary", use_container_width=True):
        if uploaded_files and models:
            with st.spinner('Analyzing... Please wait.'):
                lang_code = config.LANGUAGES[selected_lang_name]
                recognized_letters = []
                
                for uploaded_file in uploaded_files:
                    image = Image.open(uploaded_file)
                    image_modalities = utils.process_image(image)
                    predicted_sign = utils.get_prediction(models[lang_code], label_encoders[lang_code], image_modalities)
                    recognized_letters.append(predicted_sign)
                
                recognized_word = "".join(recognized_letters)
                
                # Translation
                trans_model_info = config.TRANSLATION_MODELS[selected_trans_lang_name]
                tokenizer, translation_model = utils.load_translation_model(trans_model_info["model_name"])
                
                if tokenizer and translation_model:
                    translated_text = utils.translate_text(recognized_word, tokenizer, translation_model)
                    audio_file_path = utils.text_to_audio(translated_text, lang=trans_model_info["code"])
                else:
                    translated_text = "Translation model not available."
                    audio_file_path = None

                # Store all results in session state
                st.session_state.results = {
                    "images": [Image.open(f) for f in uploaded_files],
                    "letters": recognized_letters,
                    "word": recognized_word,
                    "translated_word": translated_text,
                    "audio_file": audio_file_path,
                    "lang_name": selected_lang_name,
                    "trans_lang_name": selected_trans_lang_name
                }
        else:
            st.warning("Please upload one or more images first.")

# Results from session state
if st.session_state.results:
    st.subheader("Recognition and Translation")
    
    results = st.session_state.results
    cols = st.columns(len(results["images"]))
    
    for i, image in enumerate(results["images"]):
        with cols[i]:
            st.image(image, caption=f"Input Image {i+1}", use_container_width=True)
            st.info(f"Letter: **{results['letters'][i]}**")
            
    st.markdown("---")
    st.success(f"Recognized Word ({results['lang_name']}): **{results['word']}**")
    st.info(f"Translated to {results['trans_lang_name']}: **{results['translated_word']}**")

    if results["audio_file"]:
        st.audio(results["audio_file"], format="audio/mp3")