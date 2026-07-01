"""
hand_tracking_module.py
------------------------
Reusable HandDetector class built on the modern MediaPipe Tasks API
(HandLandmarker), replacing the deprecated mp.solutions.hands API
that was removed in recent MediaPipe releases (0.10.30+).

Requires a downloaded model file: hand_landmarker.task
Download from:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class HandDetector:
    def __init__(self, model_path="hand_landmarker.task", max_hands=1,
                 detection_con=0.7, track_con=0.7):
        self.max_hands = max_hands

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_tracking_confidence=track_con,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        # Landmark IDs for fingertip points (thumb, index, middle, ring, pinky)
        self.tip_ids = [4, 8, 12, 16, 20]
        self.result = None
        self.lm_list = []
        self._frame_timestamp_ms = 0

    def findHands(self, img, draw=True):
        """Detect hands in the BGR frame and optionally draw landmarks."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        self._frame_timestamp_ms += 33  # ~30 FPS increment
        self.result = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        if self.result.hand_landmarks and draw:
            h, w, _ = img.shape
            for hand_landmarks in self.result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
                    (0, 5), (5, 6), (6, 7), (7, 8),        # index
                    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
                    (0, 13), (13, 14), (14, 15), (15, 16), # ring
                    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
                    (5, 9), (9, 13), (13, 17)               # palm
                ]
                for a, b in connections:
                    cv2.line(img, points[a], points[b], (0, 255, 0), 2)
                for p in points:
                    cv2.circle(img, p, 5, (255, 0, 255), cv2.FILLED)

        return img

    def findPosition(self, img, hand_no=0):
        """Return list of [id, x, y] landmark positions for the given hand."""
        self.lm_list = []
        if self.result and self.result.hand_landmarks:
            if hand_no < len(self.result.hand_landmarks):
                h, w, _ = img.shape
                hand_landmarks = self.result.hand_landmarks[hand_no]
                for lm_id, lm in enumerate(hand_landmarks):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lm_list.append([lm_id, cx, cy])
        return self.lm_list

    def fingersUp(self):
        """
        Determine which fingers are up.
        Returns a list of 5 values (1 = up, 0 = down):
        [thumb, index, middle, ring, pinky]
        """
        fingers = []
        if not self.lm_list:
            return [0, 0, 0, 0, 0]

        # Thumb: compare x-coordinates (works for right hand facing camera)
        if self.lm_list[self.tip_ids[0]][1] > self.lm_list[self.tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Other 4 fingers: compare y-coordinates (tip above the joint below it = up)
        for finger_id in range(1, 5):
            tip_y = self.lm_list[self.tip_ids[finger_id]][2]
            pip_y = self.lm_list[self.tip_ids[finger_id] - 2][2]
            if tip_y < pip_y:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def close(self):
        """Release the landmarker resources."""
        self.landmarker.close()
