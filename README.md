# Rock Paper Scissors AI

An interactive Rock Paper Scissors game played against the computer, driven by real-time computer vision and machine learning.

## Overview

This project uses a webcam to capture the player's hand gestures in real-time. The video frames are processed using OpenCV and passed through a pre-trained TensorFlow model to classify the gesture as Rock, Paper, or Scissors. The classification output is then integrated into the game logic to determine the winner.

## Features

- **Real-Time Webcam Processing:** Captures and displays a live video feed using OpenCV.
- **Gesture Classification:** Uses a TensorFlow model (trained via Teachable Machine) to infer user hand gestures.
- **Game State Integration:** Maps the predicted gesture to game mechanics, allowing the user to play rounds interactively.
- **On-Screen Display:** Renders the AI's prediction, the computer's randomized move, and the game result directly on the video feed.

## Technologies Used

- **Python**
- **OpenCV (`cv2`):** For webcam interfacing, frame resizing, and drawing on-screen text.
- **TensorFlow / Keras:** For running inference on the pre-trained `.h5` model.
- **NumPy:** For matrix manipulation and frame normalization.

## Installation

1. Clone the repository and navigate to the directory:
   ```bash
   cd rock-paper-scissors-ai
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Ensure you have a connected and functioning webcam.
2. Run the main script:
   ```bash
   python main.py
   ```
3. Show your gesture (Rock, Paper, or Scissors) to the camera.
4. Press the **`g`** key to lock in your move and play a round against the computer.
5. Press the **`q`** key to quit the application.

## Technical Details

The core of this project is the computer vision pipeline. The `cv2.VideoCapture` stream continuously reads frames. To prepare the frame for inference:
1. The image is resized to `224x224` pixels to match the input shape expected by the model.
2. The pixel values are normalized to a `[0, 1]` range by dividing by 255.0.
3. The normalized frame is reshaped into a NumPy array matching the model's tensor format.

Once the frame is pre-processed, `model.predict()` evaluates it and returns an array of probabilities. `np.argmax()` extracts the index of the highest probability, which maps to a specific gesture. This prediction is bound to a keyboard event listener (`g`), allowing the player to synchronize their move with the game logic.

## Author

Mahit
