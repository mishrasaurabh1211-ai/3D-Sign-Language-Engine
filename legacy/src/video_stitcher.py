import cv2
import os
import numpy as np
from moviepy import VideoFileClip, concatenate_videoclips

# 1. Create a dictionary folder to store our sign videos
os.makedirs(os.path.join('assets', 'videos'), exist_ok=True)

def create_dummy_video(word):
    """Generates a temporary 2-second video for a word if one doesn't exist."""
    path = os.path.join('assets', 'videos', f"{word}.mp4")
    if os.path.exists(path): 
        return path
    
    print(f"Generating placeholder video for: '{word}'")
    width, height, fps, duration = 640, 480, 24, 2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    
    for _ in range(fps * duration):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Center the text loosely on the screen
        cv2.putText(frame, word.upper(), (150, 250), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
        out.write(frame)
        
    out.release()
    return path

# 2. Our test sentence from the NLP script
gloss_sequence = ['look', 'at', 'donkey']
print(f"\nProcessing sentence: {gloss_sequence}")

# 3. Gather the video clips
clips = []
for word in gloss_sequence:
    vid_path = create_dummy_video(word)
    clips.append(VideoFileClip(vid_path))

# 4. Stitch them into a single continuous video
print("\nStitching videos together. This takes a few seconds...")
final_clip = concatenate_videoclips(clips)

# Save the final output to the main project folder
output_path = "final_translation.mp4"
final_clip.write_videofile(output_path, fps=24, logger=None)

# Clean up memory
for clip in clips:
    clip.close()

print(f"\nSUCCESS! Open '{output_path}' in your project folder to see the translation!")