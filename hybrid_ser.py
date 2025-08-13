import os
import numpy as np
import librosa
import sounddevice as sd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
import google.generativeai as genai
import threading
import time
from pydub import AudioSegment
import queue

# --- Configuration ---
# --- MUST MATCH THE TRAINING SCRIPT ---
SAMPLE_RATE = 44100
N_MFCC = 40
MAX_PAD_LENGTH = 174
EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
# Confidence threshold to trigger the LLM agent
LLM_CONFIDENCE_THRESHOLD = 0.65 

# --- API Configuration ---
gemini_api_key = os.environ.get("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")
genai.configure(api_key=gemini_api_key)

try:
    gemini_model = genai.GenerativeModel('gemini-1.5-pro')
except Exception as e:
    raise RuntimeError(f"Failed to initialize Gemini model: {e}")

try:
    local_model = tf.keras.models.load_model('ser_model.h5')
    le = LabelEncoder()
    le.fit(EMOTIONS)
    print("✅ Local SER model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading local model: {e}")
    exit()

# --- Shared State ---
emotion_lock = threading.Lock()
current_emotion = "listening..."
llm_emotion = None

def get_llm_emotion_worker(audio_data):
    """
    Worker function to run in a separate thread for the LLM.
    """
    global current_emotion
    global llm_emotion
    
    # Save the audio to a temporary file
    temp_audio_path = "temp_audio.mp3"
    audio_segment = AudioSegment(audio_data.tobytes(), frame_rate=SAMPLE_RATE, sample_width=2, channels=1)
    audio_segment.export(temp_audio_path, format="mp3")

    try:
        print("🧠 LLM agent activated...")
        prompt = "You are a professional speech emotion analyst. Identify the primary emotion from this audio clip, focusing on tone, pitch, and energy. Choose from: angry, sad, happy, neutral, fearful, surprised, disgust. Output only the single, lowercase word."
        
        audio_file = genai.upload_file(path=temp_audio_path)
        response = gemini_model.generate_content([prompt, audio_file])
        
        predicted_emotion = "unknown"
        if response and response.parts:
            emotion_text = response.text.strip().lower()
            valid_emotions = ['angry', 'sad', 'happy', 'neutral', 'fearful', 'surprised', 'disgust']
            for emo in valid_emotions:
                if emo in emotion_text:
                    predicted_emotion = emo
                    break
        
        genai.delete_file(name=audio_file.name)
        
        with emotion_lock:
            llm_emotion = predicted_emotion
            
    except Exception as e:
        print(f"\n[LLM API Error] {e}")
        with emotion_lock:
            llm_emotion = "error"
    finally:
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

def realtime_hybrid_ser():
    """Captures audio and makes real-time predictions with hybrid model."""
    global current_emotion
    global llm_emotion
    
    print("🚀 Starting Hybrid SER. Press Ctrl+C to quit.")
    
    while True:
        try:
            print("🎙️ SPEAK NOW...")
            audio_data = sd.rec(int(2 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            print("Processing...")
            
            mfccs = librosa.feature.mfcc(y=audio_data.flatten(), sr=SAMPLE_RATE, n_mfcc=N_MFCC)
            if mfccs.shape[1] > MAX_PAD_LENGTH:
                mfccs = mfccs[:, :MAX_PAD_LENGTH]
            else:
                padding_width = MAX_PAD_LENGTH - mfccs.shape[1]
                mfccs = np.pad(mfccs, pad_width=((0, 0), (0, padding_width)), mode='constant')

            mfccs = mfccs.reshape(1, mfccs.shape[0], mfccs.shape[1], 1)
            prediction_probs = local_model.predict(mfccs, verbose=0)
            predicted_class_index = np.argmax(prediction_probs)
            confidence = prediction_probs[0][predicted_class_index]
            
            local_prediction = f"local: {le.inverse_transform([predicted_class_index])[0]} ({confidence:.2f})"
            
            if confidence < LLM_CONFIDENCE_THRESHOLD:
                print("💡 Low confidence detected. Activating LLM agent...")
                threading.Thread(target=get_llm_emotion_worker, args=(audio_data.flatten(),)).start()
            
            if llm_emotion:
                llm_prediction_text = f"✨ LLM Prediction: {llm_emotion}"
                print(f"{local_prediction} | {llm_prediction_text}")
                llm_emotion = None
            else:
                print(local_prediction)
                
            print("---") # Add a separator for clarity

        except KeyboardInterrupt:
            print("\n✅ Hybrid SER stopped.")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")
            break

if __name__ == "__main__":
    realtime_hybrid_ser()