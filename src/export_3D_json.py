import pandas as pd
import numpy as np
import json
import os

# Load Kaggle Index
csv_path = os.path.join('data', 'train.csv')
df = pd.read_csv(csv_path)

def get_word_mocap(word):
    """Finds the 3D data for a word and extracts just the hand coordinates."""
    try:
        # Find the first file for this word
        file_path = df[df['sign'] == word]['path'].iloc[0]
        pq_path = os.path.join('data', file_path)
        
        data = pd.read_parquet(pq_path)
        # Only keep the hands for our 3D model
        hands_data = data[data['type'].isin(['left_hand', 'right_hand'])]
        
        frames = hands_data['frame'].unique()
        sequence = []
        
        for frame in frames:
            frame_data = hands_data[hands_data['frame'] == frame]
            # Replace NaNs with 0s so our 3D engine doesn't crash
            frame_data = frame_data.fillna(0.0)
            
            # Extract x, y, z for this frame
            joints = []
            for _, row in frame_data.iterrows():
                joints.append({
                    "type": row['type'],
                    "landmark_index": row['landmark_index'],
                    "x": row['x'],
                    "y": row['y'],
                    "z": row['z']
                })
            sequence.append(joints)
            
        return sequence
    except Exception as e:
        print(f"Could not load 3D data for '{word}': {e}")
        return []

# Our NLP output
gloss_sequence = ['look', 'donkey'] # Skipping 'at' since we don't have Kaggle data for it yet
print(f"Exporting 3D sequence for: {gloss_sequence}")

final_animation = []

# Stitch the math together
for word in gloss_sequence:
    word_frames = get_word_mocap(word)
    final_animation.extend(word_frames)
    
# Save the math for the 3D Engine
output_file = 'translation_mocap.json'
with open(output_file, 'w') as f:
    json.dump(final_animation, f)

print(f"SUCCESS! Created '{output_file}'. Total frames: {len(final_animation)}")
print("This JSON file is ready to be loaded into a 3D Engine!")