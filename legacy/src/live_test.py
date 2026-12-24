import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. Load the AI Brain and Classes
print("Loading model...")
model = load_model(os.path.join('models', 'sign_model.h5'))
classes = np.load(os.path.join('data', 'classes.npy'), allow_pickle=True)

# 2. Setup MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(results):
    """Extracts and flattens landmarks into our 225-value format."""
    # 33 Pose * 4 (x,y,z,visibility) = 132... wait, our dataset dropped face and visibility!
    # Let's match the exact format of the Kaggle Parquet files: x,y,z only.
    # 33 Pose + 21 Left Hand + 21 Right Hand = 75 landmarks * 3 = 225 values
    
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    
    return np.concatenate([lh, pose, rh])

# 3. Live Variables
sequence = []
sentence = []
threshold = 0.85 # Only show prediction if AI is 85% confident

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    print("\nCAMERA ON - Press 'q' to quit.")
    print(f"Try signing: {classes}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Process Image
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw Landmarks for visual feedback
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # 4. Prediction Logic (UPDATED: The Hand Detection Lock)
        # Only record and predict IF at least one hand is visible on screen
        if results.left_hand_landmarks or results.right_hand_landmarks:
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:] # Keep only the last 30 frames

            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                
                # --- NEW: Print exactly what the AI is thinking to the terminal ---
                best_guess = classes[np.argmax(res)]
                confidence = res[np.argmax(res)]
                print(f"AI sees: {best_guess} ({confidence*100:.1f}%)")
                # -----------------------------------------------------------------

                if res[np.argmax(res)] > threshold:
                    predicted_word = classes[np.argmax(res)]
                    if len(sentence) > 0:
                        if predicted_word != sentence[-1]:
                            sentence.append(predicted_word)
                    else:
                        sentence.append(predicted_word)

                if len(sentence) > 5:
                    sentence = sentence[-5:]
        else:
            # If you put your hands down, clear the sequence memory 
            # so the next sign doesn't accidentally mix with the old one
            sequence = []

        # 5. Display on Screen
        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3,30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imshow('Live Sign Translation', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()