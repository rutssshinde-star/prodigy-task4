# Task-04: Hand Gesture Recognition Model

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# -----------------------------
# Parameters
# -----------------------------
DATASET_PATH = "leapGestRecog"
IMG_SIZE = 64
EPOCHS = 10
BATCH_SIZE = 32

# -----------------------------
# Load Dataset
# -----------------------------
X = []
y = []
label_map = {}
label_count = 0

for subject in os.listdir(DATASET_PATH):
    subject_path = os.path.join(DATASET_PATH, subject)
    
    if os.path.isdir(subject_path):
        for gesture in os.listdir(subject_path):
            gesture_path = os.path.join(subject_path, gesture)

            if os.path.isdir(gesture_path):
                if gesture not in label_map:
                    label_map[gesture] = label_count
                    label_count += 1

                for img_file in os.listdir(gesture_path):
                    img_path = os.path.join(gesture_path, img_file)

                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                    X.append(img)
                    y.append(label_map[gesture])

# -----------------------------
# Preprocessing
# -----------------------------
X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
X = X / 255.0
y = np.array(y)

y_cat = to_categorical(y, num_classes=len(label_map))

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42
)

# -----------------------------
# CNN Model
# -----------------------------
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(label_map), activation='softmax'))

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Train Model
# -----------------------------
model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test)
)

# -----------------------------
# Evaluate Model
# -----------------------------
loss, acc = model.evaluate(X_test, y_test)
print("\nModel Accuracy:", acc)

# -----------------------------
# Save Model
# -----------------------------
model.save("hand_gesture_model.h5")

print("\nModel saved as hand_gesture_model.h5")
print("\nGesture Labels:", label_map)