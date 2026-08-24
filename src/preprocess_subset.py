import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# Configuration
CSV_PATH = os.path.join('data', 'train.csv')
DATA_DIR = 'data'
NUM_CLASSES = 5   # Let's start with 5 words
MAX_FRAMES = 30   # Standardize every video to exactly 30 frames

print("Loading train.csv...")
df = pd.read_csv(CSV_PATH)

# 1. Dynamically pick the 5 most frequent signs in the dataset
target_signs = df['sign'].value_counts().head(NUM_CLASSES).index.tolist()
print(f"\nSelected {NUM_CLASSES} signs for training: {target_signs}")
df_subset = df[df['sign'].isin(target_signs)].copy()

# 2. Extraction Function
def load_relevant_data_subset(pq_path):
    data = pd.read_parquet(pq_path)
    data = data[data['type'] != 'face'] # Drop face points to save memory
    frames = data['frame'].unique()
    
    sequence_data = []
    for frame in frames:
        frame_data = data[data['frame'] == frame]
        # 75 landmarks * 3 coordinates (x,y,z) = 225 values
        coords = frame_data[['x', 'y', 'z']].fillna(0.0).values.flatten()
        sequence_data.append(coords)
        
    return np.array(sequence_data)

# 3. Process, Pad, and Truncate
X = []
y = []

print("\nExtracting features and standardizing frame lengths...")
print("This might take a couple of minutes depending on your CPU...")

for index, row in df_subset.iterrows():
    pq_path = os.path.join(DATA_DIR, row['path'])
    sign_label = row['sign']
    
    try:
        sequence = load_relevant_data_subset(pq_path)
    except Exception as e:
        continue # Skip corrupted files if any exist
        
    # Standardize length to MAX_FRAMES (30)
    if sequence.shape[0] < MAX_FRAMES:
        # Pad short videos with zeros at the end
        pad_length = MAX_FRAMES - sequence.shape[0]
        padding = np.zeros((pad_length, 225)) 
        sequence = np.vstack((sequence, padding))
    else:
        # Truncate long videos to the first 30 frames
        sequence = sequence[:MAX_FRAMES, :]
        
    X.append(sequence)
    y.append(sign_label)

X = np.array(X)
y = np.array(y)

print(f"\nFinal X shape (Features): {X.shape}")

# 4. Convert Text Labels to Categorical Numbers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded).astype(int)

print(f"Final y shape (Labels): {y_categorical.shape}")

# 5. Save everything to disk
np.save(os.path.join('data', 'X.npy'), X)
np.save(os.path.join('data', 'y.npy'), y_categorical)
np.save(os.path.join('data', 'classes.npy'), label_encoder.classes_)

print("\nSUCCESS! Dataset is processed and saved in the 'data' folder.")