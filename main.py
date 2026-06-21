import os
import tempfile

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model

app = FastAPI(title="realistic-action-recognition")

MODEL_PATH = "action_model.keras"
NUM_FRAMES = 20
FRAME_SIZE = (64, 64)

# Class names in the exact same order used during training
CLASS_NAMES = [
    "BaseballPitch", "Basketball", "BenchPress", "Biking", "Billiards",
    "BreastStroke", "CleanAndJerk", "Diving", "Drumming", "Fencing",
    "GolfSwing", "HighJump", "HorseRace", "HorseRiding", "HulaHoop",
    "JavelinThrow", "JugglingBalls", "JumpRope", "JumpingJack", "Kayaking",
    "Lunges", "MilitaryParade", "Mixing", "Nunchucks", "PizzaTossing",
    "PlayingGuitar", "PlayingPiano", "PlayingTabla", "PlayingViolin", "PoleVault",
    "PommelHorse", "PullUps", "Punch", "PushUps", "RockClimbingIndoor",
    "RopeClimbing", "Rowing", "SalsaSpin", "SkateBoarding", "Skiing",
    "Skijet", "SoccerJuggling", "Swing", "TaiChi", "TennisSwing",
    "ThrowDiscus", "TrampolineJumping", "VolleyballSpiking", "WalkingWithDog", "YoYo"
]  # Replace with real class names from your dataset (same training order)

# Load trained Keras model
model = load_model(MODEL_PATH)


def extract_frames(video_path: str, num_frames: int = NUM_FRAMES) -> np.ndarray:
    """
    Extract fixed number of frames from a video file.
    This function must match the same preprocessing used during training.
    """

    frames = []

    # Open video using OpenCV
    cap = cv2.VideoCapture(video_path)

    # Total number of frames in the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Interval between frames to sample evenly
    frame_interval = max(total_frames // num_frames, 1)

    count = 0

    # Read video frame by frame
    while len(frames) < num_frames and cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        # Pick frames at equal intervals
        if count % frame_interval == 0:

            # Resize frame to model input size
            frame = cv2.resize(frame, FRAME_SIZE)

            # Normalize pixel values to [0, 1]
            frame = frame / 255.0

            frames.append(frame)

        count += 1

    cap.release()

    # If video is too short, repeat last frame to match required length
    while len(frames) < num_frames:
        frames.append(frames[-1])

    return np.array(frames)


@app.get("/")
def read_root():
    """Simple health check endpoint"""
    return {"Message": "Welcome to Api"}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Receive a video file, extract frames, and predict action class using trained model.
    """

    tmp_path = None

    try:
        # Save uploaded video to a temporary file (OpenCV needs file path)
        suffix = os.path.splitext(file.filename)[1] or ".mp4"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Extract frames from video
        frames = extract_frames(tmp_path, NUM_FRAMES)

        # Validate shape of extracted frames
        if frames.shape != (NUM_FRAMES, FRAME_SIZE[0], FRAME_SIZE[1], 3):
            return JSONResponse(
                status_code=400,
                content={"error": f"Couldn't extract a valid clip, got shape {frames.shape}"},
            )

        # Add batch dimension: (1, 20, 64, 64, 3)
        input_data = np.expand_dims(frames, axis=0)

        # Run prediction
        predictions = model.predict(input_data)

        # Get class with highest probability
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_index])

        # Return structured response
        return {
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(confidence, 4),

            # Return probabilities for all classes
            "all_probabilities": {
                CLASS_NAMES[i]: round(float(p), 4)
                for i, p in enumerate(predictions[0])
            },
        }

    except Exception as e:
        # Return error if anything fails
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        # Always delete temporary file after processing
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)