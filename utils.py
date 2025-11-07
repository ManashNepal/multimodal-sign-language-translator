import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from skimage.feature import hog
from skimage import exposure
import joblib
from transformers import MarianMTModel, MarianTokenizer
from PIL import Image
from gtts import gTTS
import os

# Cache Models
@st.cache_resource
def load_sign_models(languages):
    models = {}
    label_encoders = {}
    try:
        for lang_name, lang_code in languages.items():
            models[lang_code] = {
                'rgb': tf.keras.models.load_model(f'models/model_rgb_{lang_code}.h5'),
                'lab': tf.keras.models.load_model(f'models/model_lab_{lang_code}.h5'),
                'hog': tf.keras.models.load_model(f'models/model_hog_{lang_code}.h5')
            }
            label_encoders[lang_code] = joblib.load(f'models/label_encoder_{lang_code}.pkl')
        print("Sign recognition models loaded successfully.")
        return models, label_encoders
    except Exception as e:
        st.error(f"Error loading sign models: {e}")
        return None, None

@st.cache_resource
def load_translation_model(model_name):
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        print(f"Translation model '{model_name}' loaded.")
        return tokenizer, model
    except Exception as e:
        st.error(f"Could not load translation model '{model_name}': {e}")
        return None, None

# Functions 

def text_to_audio(text, lang='en'):
    """Converts text to an audio file using gTTS and returns the file path."""
    try:
        tts = gTTS(text=text, lang=lang)
        audio_file = "translation_audio.mp3"
        tts.save(audio_file)
        return audio_file
    except Exception as e:
        st.error(f"Failed to generate audio: {e}")
        return None

def process_image(image):
    """Preprocesses an uploaded image and extracts the three modalities."""
    frame = np.array(image)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) # Convert PIL image to OpenCV format
    
    resized_roi = cv2.resize(frame, (64, 64))
    rgb_roi = cv2.cvtColor(resized_roi, cv2.COLOR_BGR2RGB)
    normalized_roi = rgb_roi / 255.0
    
    rgb_input = np.expand_dims(normalized_roi, axis=0)
    frame_uint8 = (normalized_roi * 255).astype(np.uint8)
    
    lab_frame = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2LAB)
    a_star_channel = lab_frame[:, :, 1]
    a_star_input = np.expand_dims(np.stack([a_star_channel]*3, axis=-1), axis=0)
    
    gray_frame = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)
    _, hog_image = hog(gray_frame, orientations=12, pixels_per_cell=(2, 2),
                       cells_per_block=(2, 2), visualize=True)
    hog_image = exposure.rescale_intensity(hog_image, in_range='image')
    hog_input = np.expand_dims(np.stack([hog_image]*3, axis=-1), axis=0)

    return rgb_input, a_star_input, hog_input

def get_prediction(models, label_encoder, image_modalities):
    """Performs ensemble prediction on the processed image modalities."""
    rgb, lab, hog_features = image_modalities
    
    pred_rgb = models['rgb'].predict(rgb, verbose=0)
    pred_lab = models['lab'].predict(lab, verbose=0)
    pred_hog = models['hog'].predict(hog_features, verbose=0)
    
    soft_vote_pred = (pred_rgb + pred_lab + pred_hog) / 3.0
    predicted_label_int = np.argmax(soft_vote_pred)
    
    predicted_sign = label_encoder.inverse_transform([predicted_label_int])[0]
    return predicted_sign

def translate_text(text, tokenizer, model):
    """Translates the given text using the loaded MarianMT model."""
    text_to_translate = text.lower()

    tokenized_text = tokenizer.prepare_seq2seq_batch([text_to_translate], return_tensors="pt")
    translation = model.generate(**tokenized_text)
    translated_text = tokenizer.batch_decode(translation, skip_special_tokens=True)[0]
    
    return translated_text