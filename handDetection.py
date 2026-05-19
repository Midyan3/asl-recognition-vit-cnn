import mediapipe as mp
from mediapipe.tasks.python import vision
import cv2

class HandDetector:

    def __init__(self):
        baseOptions = mp.tasks.BaseOptions(
            model_asset_path='hand_landmarker.task'
        )
        options = vision.HandLandmarkerOptions(
            base_options=baseOptions,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def getCrop(self, frame):
        rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbFrame)
        res = self.detector.detect(mpImage)

        if not res.hand_landmarks:
            return None

        height, width = frame.shape[:2]
        landmarks = res.hand_landmarks[0]

        xCoords = [lm.x * width for lm in landmarks]
        yCoords = [lm.y * height for lm in landmarks]

        padding = 30
        x1 = max(0, int(min(xCoords)) - padding)
        y1 = max(0, int(min(yCoords)) - padding)
        x2 = min(width, int(max(xCoords)) + padding)
        y2 = min(height, int(max(yCoords)) + padding)

        crop = frame[y1:y2, x1:x2]
        return crop