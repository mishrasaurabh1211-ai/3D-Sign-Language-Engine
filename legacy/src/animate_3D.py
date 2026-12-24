import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

# 1. Grab a real 3D file for "donkey"
# (We are hardcoding one specific file from the dataset just to test the 3D engine)
csv_path = os.path.join('data', 'train.csv')
df = pd.read_csv(csv_path)
donkey_file = df[df['sign'] == 'donkey']['path'].iloc[0]
pq_path = os.path.join('data', donkey_file)

print(f"Loading 3D MoCap data from: {pq_path}")
data = pd.read_parquet(pq_path)

# Filter out the face to just focus on the hands and body
data = data[data['type'].isin(['left_hand', 'right_hand'])]
frames = data['frame'].unique()

# 2. Setup the 3D Canvas
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

# MediaPipe puts Y=0 at the top, so we invert it for normal viewing
ax.set_xlim([0, 1])
ax.set_ylim([1, 0])  # Inverted Y axis
ax.set_zlim([-0.5, 0.5]) # Depth (Z)
ax.set_title("3D Sign Language MoCap: 'Donkey'")
ax.set_xlabel('X (Left/Right)')
ax.set_ylabel('Y (Up/Down)')
ax.set_zlabel('Z (Depth)')

# 3. Create the empty 3D scatter plot
scatter = ax.scatter([], [], [], c='blue', s=20)

# 4. The Animation Logic
def update(frame):
    frame_data = data[data['frame'] == frame]
    
    # Drop missing landmarks (NaNs)
    frame_data = frame_data.dropna(subset=['x', 'y', 'z'])
    
    if not frame_data.empty:
        xs = frame_data['x'].values
        ys = frame_data['y'].values
        zs = frame_data['z'].values
        
        # Update 3D coordinates
        scatter._offsets3d = (xs, ys, zs)
        
    return scatter,

print("Generating 3D Animation...")
# Run the animation loop
ani = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)

plt.show()