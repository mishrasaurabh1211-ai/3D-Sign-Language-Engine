import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Load the processed data
print("Loading data...")
X = np.load(os.path.join('data', 'X.npy'))
y = np.load(os.path.join('data', 'y.npy'))
classes = np.load(os.path.join('data', 'classes.npy'), allow_pickle=True)

print(f"Training to recognize: {classes}")

# 2. Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Build the LSTM Neural Network
model = Sequential()

# Layer 1: LSTM looking at 30 frames, 225 points each
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2)) # Drops random connections to prevent memorizing (overfitting)

# Layer 2: Deeper understanding
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.2))

# Layer 3: Final temporal processing
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dropout(0.2))

# Layer 4: Standard decision making
model.add(Dense(64, activation='relu'))

# Layer 5: Final output (probabilities for our 5 signs)
model.add(Dense(y.shape[1], activation='softmax'))

# 4. Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 5. Setup safety nets
os.makedirs('models', exist_ok=True)

# Saves the best version of the model automatically
checkpoint = ModelCheckpoint(os.path.join('models', 'sign_model.h5'), monitor='val_accuracy', save_best_only=True, mode='max')

# Stops training early if the AI stops improving
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

# 6. Train!
print("\n--- STARTING TRAINING ---")
history = model.fit(X_train, y_train, 
                    validation_data=(X_test, y_test), 
                    epochs=100, 
                    callbacks=[checkpoint, early_stopping])

print("\n--- TRAINING COMPLETE ---")
print("Your AI is saved inside the 'models' folder!")