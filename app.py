import streamlit as st
from gtts import gTTS
import os
from tempfile import NamedTemporaryFile
import whisper
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# Initialize models at startup
@st.cache_resource
def load_whisper_model():
    st.write("Debug: Loading Whisper model...")
    return whisper.load_model("base")

@st.cache_resource
def load_translation_model(model_name):
    st.write(f"Debug: Loading translation model {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        st.write("Debug: Translation model loaded successfully")
        return tokenizer, model
    except Exception as e:
        st.write(f"Debug: Error loading translation model: {str(e)}")
        return None, None

# Load models
try:
    WHISPER_MODEL = load_whisper_model()
    st.write("Debug: Whisper model loaded successfully")
except Exception as e:
    st.error(f"Error loading Whisper model: {str(e)}")
    st.stop()

# Dictionary mapping languages to their translation model names
LANGUAGE_MODELS = {
    "Hindi": "Helsinki-NLP/opus-mt-en-hi",
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "Spanish": "Helsinki-NLP/opus-mt-en-es",
    "German": "Helsinki-NLP/opus-mt-en-de",
    "Italian": "Helsinki-NLP/opus-mt-en-it",
    "Japanese": "Helsinki-NLP/opus-mt-en-jap"
}

def transcribe_audio(audio_path):
    """
    Transcribe the uploaded audio file to English text using local Whisper model
    """
    try:
        st.write(f"Debug: Transcribing audio file: {audio_path}")
        
        # Verify file exists
        if not os.path.exists(audio_path):
            return None, f"Audio file not found: {audio_path}"
        
        # Get the absolute path and verify again
        abs_path = os.path.abspath(audio_path)
        st.write(f"Debug: Absolute path: {abs_path}")
        
        # Verify file is readable
        try:
            with open(abs_path, 'rb') as f:
                f.read(1024)
            st.write("Debug: File is readable")
        except Exception as e:
            st.write(f"Debug: File read test failed: {str(e)}")
            return None, f"File is not readable: {str(e)}"
        
        try:
            # Load and process audio using whisper
            st.write("Debug: Starting transcription with local Whisper model...")
            
            # Print ffmpeg version for debugging
            import subprocess
            try:
                result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
                st.write(f"Debug: ffmpeg version: {result.stdout.split()[2]}")
            except Exception as e:
                st.write(f"Debug: ffmpeg check failed: {str(e)}")
            
            # Transcribe
            result = WHISPER_MODEL.transcribe(
                str(abs_path),
                language="en",
                fp16=False
            )
            st.write("Debug: Transcription completed successfully")
            
            return result["text"], None
                
        except Exception as e:
            st.write(f"Debug: Detailed error: {str(e)}")
            import sys
            st.write(f"Debug: Python executable: {sys.executable}")
            st.write(f"Debug: Current working directory: {os.getcwd()}")
            return None, f"Error processing audio: {str(e)}"
            
    except Exception as e:
        return None, f"Error in transcription: {str(e)}\nFile path: {audio_path}"

@st.cache_resource
def get_translation_model(target_language):
    """Get the appropriate translation model for the target language"""
    if target_language not in LANGUAGE_MODELS:
        st.write(f"Debug: No translation model available for {target_language}")
        return None, None
    
    model_name = LANGUAGE_MODELS[target_language]
    st.write(f"Debug: Using translation model: {model_name}")
    return load_translation_model(model_name)

def translate_text(text, target_language):
    """
    Translate the English text to target language using Hugging Face models
    """
    try:
        # Load the appropriate model and tokenizer
        tokenizer, model = get_translation_model(target_language)
        if tokenizer is None or model is None:
            return None, f"Translation model not available for {target_language}"
        
        # Tokenize and translate
        st.write("Debug: Tokenizing text...")
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        st.write("Debug: Generating translation...")
        outputs = model.generate(**inputs, max_length=512)
        
        # Decode the translation
        translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.write("Debug: Translation completed successfully")
        
        return translated_text, None
    except Exception as e:
        return None, f"Error in translation: {str(e)}"

def text_to_speech(text, language_code):
    """
    Convert translated text to speech using gTTS
    """
    try:
        # Create a temporary file to store the audio
        with NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts = gTTS(text=text, lang=language_code)
            tts.save(fp.name)
            return fp.name, None
    except Exception as e:
        return None, f"Error in text-to-speech conversion: {str(e)}"

def main():
    st.title("Voice-to-Voice Translator")
    
    # Dictionary of supported languages with their codes
    LANGUAGES = {
        "Hindi": "hi",
        "French": "fr",
        "Spanish": "es",
        "German": "de",
        "Italian": "it",
        "Japanese": "ja"
    }
    
    # File uploader
    uploaded_file = st.file_uploader("Upload an audio file (WAV or MP3)", type=["wav", "mp3"])
    
    # Language selector
    target_language = st.selectbox("Select target language", list(LANGUAGES.keys()))
    
    if uploaded_file and target_language:
        if st.button("Translate"):
            # Show processing message
            with st.spinner("Processing audio..."):
                try:
                    # Debug information
                    st.write("Debug: Starting file processing...")
                    st.write(f"Debug: Uploaded file name: {uploaded_file.name}")
                    
                    # Create temp directory if it doesn't exist
                    temp_dir = os.path.join(os.getcwd(), "temp")
                    os.makedirs(temp_dir, exist_ok=True)
                    st.write(f"Debug: Temp directory created at: {temp_dir}")
                    
                    # Save uploaded file temporarily
                    temp_file_path = os.path.join(temp_dir, f"temp_audio_{os.getpid()}.mp3")
                    
                    # Save the file
                    with open(temp_file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    st.write(f"Debug: Saved audio file to: {temp_file_path}")
                    
                    # Double check file exists and is readable
                    if not os.path.exists(temp_file_path):
                        st.error(f"Failed to save audio file at: {temp_file_path}")
                        return
                    
                    # Verify file size
                    file_size = os.path.getsize(temp_file_path)
                    st.write(f"Debug: Saved file size: {file_size} bytes")
                    
                    if file_size == 0:
                        st.error("The saved audio file is empty")
                        return
                    
                    audio_path = temp_file_path
                    
                except Exception as e:
                    st.error(f"Error saving audio file: {str(e)}")
                    return

                # Step 1: Transcribe audio to English text
                english_text, trans_error = transcribe_audio(audio_path)
                if trans_error:
                    st.error(trans_error)
                    return

                # Display original text
                st.subheader("Original Text (English)")
                st.write(english_text)

                # Step 2: Translate English text to target language
                translated_text, trans_error = translate_text(english_text, target_language)
                if trans_error:
                    st.error(trans_error)
                    return

                # Display translated text
                st.subheader(f"Translated Text ({target_language})")
                st.write(translated_text)

                # Step 3: Convert translated text to speech
                audio_file, tts_error = text_to_speech(translated_text, LANGUAGES[target_language])
                if tts_error:
                    st.error(tts_error)
                    return

                # Play translated audio
                st.subheader("Translated Audio")
                with open(audio_file, "rb") as f:
                    audio_bytes = f.read()
                    st.audio(audio_bytes, format="audio/mp3")

                # Clean up temporary files
                try:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                        st.write("Debug: Cleaned up temporary audio file")
                except Exception as e:
                    st.write(f"Debug: Error cleaning up files: {str(e)}")

if __name__ == "__main__":
    main()
