import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from glob import glob
import re

# --- Configuration ---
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

# --- Data Loading and Pre-processing ---
def load_data():
    """Loads all audio files, extracts features, and labels."""
    features = []
    labels = []
    
    emotions_map = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', 
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }
    
    print("🚀 Starting data loading and feature extraction...")
    
    audio_files = glob(os.path.join(DATASET_PATH, '**', '*.wav'), recursive=True)

    if not audio_files:
        print(f"❌ Error: No audio files found in the specified dataset path: {DATASET_PATH}")
        return None, None, None

    for audio_path in audio_files:
        filename = os.path.basename(audio_path)
        match = re.match(r'\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}\.wav', filename)
        if match:
            emotion_code = match.group(1)
            emotion_label = emotions_map.get(emotion_code)
            
            if emotion_label:
                mfccs = extract_features(audio_path)
                if mfccs is not None:
                    features.append(mfccs)
                    labels.append(emotion_label)

    print(f"✅ Finished feature extraction for {len(features)} files.")
    
    features = np.array(features)
    labels = np.array(labels)
    
    le = LabelEncoder()
    le.fit(EMOTIONS)
    encoded_labels = le.transform(labels)

    return features, encoded_labels, le.classes_

# --- Model Building and Training ---
def train_model(X, y, num_classes):
    """Builds and trains the neural network model with a balanced architecture."""
    
    X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    model = Sequential([
        tf.keras.layers.Input(shape=(X.shape[1], X.shape[2], 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.2), 
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("🧠 Starting model training...")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))
    
    print("✅ Training finished.")
    
    loss, accuracy = model.evaluate(X_test, y_test)
    print("\n" + "=" * 30)
    print(f"📊 Final Model Accuracy: {accuracy*100:.2f}%")
    print("=" * 30)
    
    model.save('ser_model.h5')
    print("✅ Model saved to ser_model.h5")

if __name__ == "__main__":
    features, labels, classes = load_data()
    if features is not None and labels is not None:
        train_model(features, labels, len(classes))