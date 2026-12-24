import pandas as pd
import numpy as np
import os

# Paths to your Kaggle data inside your project directory
CSV_PATH = os.path.join('data', 'train.csv')
DATA_DIR = 'data'

print("Loading train.csv...")
if not os.path.exists(CSV_PATH):
    print(f"Error: Could not find {CSV_PATH}. Please make sure your train.csv is inside the 'data' folder.")
    exit()

df = pd.read_csv(CSV_PATH)

def load_relevant_data_subset(pq_path):
    """
    Reads the parquet file and extracts only Pose, Left Hand, and Right Hand.
    Ignores Face landmarks (468 points) to save memory and processing time.
    """
    data = pd.read_parquet(pq_path)
    
    # Filter out face landmarks
    data = data[data['type'] != 'face']
    
    frames = data['frame'].unique()
    sequence_data = []
    
    for frame in frames:
        frame_data = data[data['frame'] == frame]
        # 33 Pose + 21 Left Hand + 21 Right Hand = 75 landmarks * 3 (x,y,z) = 225 numbers
        coords = frame_data[['x', 'y', 'z']].fillna(0.0).values.flatten()
        sequence_data.append(coords)
        
    return np.array(sequence_data)

# Test with the first sample
test_row = df.iloc[0]
test_path = os.path.join(DATA_DIR, test_row['path'])
test_sign = test_row['sign']

print(f"\nTesting extraction for sign: '{test_sign}'")
print(f"Reading file: {test_path}")

if not os.path.exists(test_path):
    print(f"Error: File not found at {test_path}. Make sure 'train_landmark_files' is inside your 'data' folder.")
    exit()

test_sequence = load_relevant_data_subset(test_path)

print(f"\nSuccess! Extracted sequence shape: {test_sequence.shape}")
print(f"(Frames: {test_sequence.shape[0]}, Data Points per frame: {test_sequence.shape[1]})")