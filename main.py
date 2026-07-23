import cv2
import tensorflow as tf 
import numpy as np 
import random

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
print("Loading model...")
model = tf.keras.models.load_model("models/model.h5", compile=False)

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam. Please ensure a camera is connected.")
    exit(1)

options = ['Rock', 'Paper', 'Scissors']

# State variables to persist on screen
computer_move = ""
result = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Resize and normalize the image to match the model's expected input shape
    # (assuming Teachable Machine default of 224x224)
    resized_frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    image_np = np.asarray(resized_frame, dtype=np.float32).reshape(1, 224, 224, 3)
    image_np = image_np / 255.0

    # Process frame and run prediction
    prediction = model.predict(image_np, verbose=0)
    
    index = np.argmax(prediction)
    
    if index == 0:
        user_move = "Rock"
    elif index == 1:
        user_move = "Paper"
    elif index == 2:
        user_move = "Scissors"
    else:
        user_move = "Nothing" # Added to handle index 3

    # Listen for key press
    key = cv2.waitKey(1) & 0xFF
    
    # Press 'g' to play a round (only if a valid move is shown)
    if key == ord('g') and user_move != "Nothing":
        computer_move = random.choice(options)
    
        print(f"AI Sees: {user_move}")
        print(f"Computer Picked: {computer_move}")

        if user_move == computer_move:
            result = "It's a Tie!"
        elif (user_move == 'Rock' and computer_move == 'Scissors') or \
             (user_move == 'Paper' and computer_move == 'Rock') or \
             (user_move == 'Scissors' and computer_move == 'Paper'):
            result = "You Win!"
        else:
            result = "AI Wins!"
            
        print(result)
        
    # Press 'q' to quit
    elif key == ord('q'):
        break

    # Draw text information on the frame
    cv2.putText(frame, f"AI Sees: {user_move}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if computer_move:
        cv2.putText(frame, f"Computer: {computer_move}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Result: {result}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # 2. Show the frame so the user can see it and cv2.waitKey() works
    cv2.imshow("Rock Paper Scissors", frame)

# Release resources
cap.release()
cv2.destroyAllWindows()
