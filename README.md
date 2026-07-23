# Rock Paper Scissors AI

A real-time Rock Paper Scissors game powered by computer vision and a TensorFlow machine learning model. This project demonstrates integrating a live webcam feed with a gesture classification model to drive interactive game logic.

---

## 🚀 Overview

The application captures hand gestures via a webcam, processes the video frames, and runs them through a trained machine learning model to classify the gesture. The classification output is then synchronized with game logic to play a standard game of Rock Paper Scissors against a randomized computer opponent.

---

## ✨ Features

- Processes live video frames using OpenCV.
- Classifies user hand gestures (Rock, Paper, Scissors, or Nothing) using a pre-trained TensorFlow model.
- Maintains interactive game state, displaying the AI's prediction, the computer's move, and the game result on the video feed.
- Gracefully handles headless environments by catching missing webcam hardware.

---

## 🛠️ Technical Implementation

The core of the project is the computer vision inference pipeline operating inside an infinite video capture loop. 

Each frame captured by OpenCV is:
1. Resized to `224x224` to match the exact input tensor shape expected by the model.
2. Normalized to a `[0, 1]` float range to prevent vanishing/exploding gradients during inference.
3. Reshaped into a NumPy array matching the `(1, 224, 224, 3)` batch format.

The normalized tensor is passed to `model.predict()`, which returns an array of classification probabilities. `np.argmax()` determines the highest probability index, mapping the prediction to a specific gesture. The game loop listens for a keyboard event to lock in the prediction and evaluate it against the computer's randomized move.

---

## 🧠 Design Decisions & Challenges

- **Handling the 'Nothing' State:** A specific classification label was added for when no hand is in the frame. Without this, the model would confidently guess "Rock" or "Paper" on an empty background, causing the game to play itself. The game logic filters out the 'Nothing' state so rounds can only be initiated when a valid gesture is detected.
- **Dependency Management for Legacy Models:** The `.h5` model was originally exported using Keras 2. Because TensorFlow 2.16+ defaults to Keras 3 (which strictly rejects older `.h5` layer configs like `groups: 1`), the `requirements.txt` strictly bounds `tensorflow<2.16.0`. This ensures backward compatibility and prevents deserialization crashes without requiring the user to manually set legacy environment variables.

---

## 📁 Project Structure

```
├── main.py              # Entry point containing the CV pipeline and game logic
├── models/              
│   ├── model.h5         # Pre-trained TensorFlow model weights and architecture
│   └── labels.txt       # Class label mappings
└── requirements.txt     # Pinned Python dependencies
```

---

## ▶️ Running the Project

**Requirements:** Python 3.9 - 3.11, a connected webcam.

1. Clone the repository and navigate to the project directory:
   ```bash
   cd rps-machine
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python3 main.py
   ```
   *Show your hand to the camera and press `g` to play a round.*

---

## 🔮 Future Improvements

- Collecting a custom dataset to train a more robust model with varying lighting conditions and backgrounds.
- Extracting the game logic and CV pipeline into separate classes for better modularity and testing.

---

## ⭐ Technical Highlights

- **Inference Pipeline:** Successfully mapping raw webcam pixel data to a structured tensor format for real-time ML inference.
- **Hardware Integration:** Binding machine learning outputs to user input events (`cv2.waitKey`) to create synchronized, interactive software.

---

## Author

Mahit Pulavarthi — [github.com/MahitP](https://github.com/MahitP)

