import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from glob import glob
import re

# --- Configuration (must match training script) ---
DATASET_PATH = "/Users/mahi/custom_ser/ravdess_ser"
EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
SAMPLE_RATE = 44100
N_MFCC = 40
MAX_PAD_LENGTH = 174

# --- Feature Extraction Function ---
def extract_features(file_path, n_mfcc=N_MFCC):
    """Extracts MFCC features from an audio file."""
    try:
        audio, sample_rate = librosa.load(file_path, sr=SAMPLE_RATE)
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
        
        if mfccs.shape[1] > MAX_PAD_LENGTH:
            mfccs = mfccs[:, :MAX_PAD_LENGTH]
        else:
            padding_width = MAX_PAD_LENGTH - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, padding_width)), mode='constant')
        return mfccs

    except Exception as e:
        print(f"Error encountered while processing file: {file_path}, {e}")
        return None

# --- Main Prediction Script ---
def predict_on_dataset():
    """Loads model and predicts emotions on the dataset."""
    
    # 1. Load the trained model
    print("🧠 Loading the trained model from ser_model.h5...")
    model = tf.keras.models.load_model('ser_model.h5')
    print("✅ Model loaded successfully.")
    
    # 2. Prepare the label encoder
    le = LabelEncoder()
    le.fit(EMOTIONS)
    
    # 3. Process each audio file and make predictions
    print("🚀 Starting predictions on the dataset...")
    
    correct_predictions = 0
    total_predictions = 0

    emotions_map = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', 
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }
    
    audio_files = glob(os.path.join(DATASET_PATH, '**', '*.wav'), recursive=True)
    
    for audio_path in audio_files:
        filename = os.path.basename(audio_path)
        match = re.match(r'\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}\.wav', filename)
        if match:
            # Get the ground-truth emotion from the filename
            emotion_code = match.group(1)
            ground_truth = emotions_map.get(emotion_code, 'unknown')

            # Extract features for the new audio file
            mfccs = extract_features(audio_path)

            if mfccs is not None:
                # Reshape for the model
                mfccs = mfccs.reshape(1, mfccs.shape[0], mfccs.shape[1], 1)
                
                # Make the prediction
                prediction_probs = model.predict(mfccs, verbose=0)
                predicted_class_index = np.argmax(prediction_probs)
                
                # Decode the prediction
                predicted_emotion = le.inverse_transform([predicted_class_index])[0]

                total_predictions += 1
                if predicted_emotion == ground_truth:
                    correct_predictions += 1
                    print(f"✅ Correct: {filename} - Ground Truth: {ground_truth}, Predicted: {predicted_emotion}")
                else:
                    print(f"❌ Incorrect: {filename} - Ground Truth: {ground_truth}, Predicted: {predicted_emotion}")
                    
    accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0
    print("\n" + "=" * 30)
    print(f"📊 Overall Accuracy on Dataset: {accuracy:.2f}%")
    print("=" * 30)

if __name__ == "__main__":
    # Ensure you are in the virtual environment
    if 'VIRTUAL_ENV' not in os.environ:
        print("Warning: You are not in a virtual environment. Please activate it.")
    
    predict_on_dataset()