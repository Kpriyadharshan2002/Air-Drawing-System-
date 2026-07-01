"""
main.py
-------
AI-Powered Air Drawing System
Draw in the air using your index finger. Uses MediaPipe Hands for
real-time hand tracking and OpenCV for the virtual canvas.

Controls (gestures):
    - Index finger only up      -> Draw
    - Index + Middle finger up  -> Selection mode (hover over top bar to pick color/eraser)
    - All other combinations    -> No drawing

Keyboard:
    - 's' -> save current canvas as PNG
    - 'c' -> clear canvas
    - 'q' -> quit
"""

import cv2
import numpy as np
import time
from hand_tracking_module import HandDetector

# ---------------------------
# Config
# ---------------------------
CAM_WIDTH, CAM_HEIGHT = 1280, 720
BRUSH_THICKNESS = 12
ERASER_THICKNESS = 60

# Colors (BGR) for the palette + their screen positions in the top bar
COLORS = {
    "Red":    (0, 0, 255),
    "Green":  (0, 255, 0),
    "Blue":   (255, 0, 0),
    "Yellow": (0, 255, 255),
    "Eraser": (0, 0, 0),  # black acts as eraser
}
COLOR_NAMES = list(COLORS.keys())
BAR_HEIGHT = 100


def draw_color_bar(img, selected_color_name):
    """Draw the top selection bar with color swatches."""
    num = len(COLOR_NAMES)
    section_w = CAM_WIDTH // num
    for i, name in enumerate(COLOR_NAMES):
        x1, x2 = i * section_w, (i + 1) * section_w
        color = COLORS[name] if name != "Eraser" else (50, 50, 50)
        cv2.rectangle(img, (x1, 0), (x2, BAR_HEIGHT), color, cv2.FILLED)
        cv2.putText(img, name, (x1 + 10, BAR_HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255) if name != "Yellow" else (0, 0, 0), 2)
        # Highlight the currently selected color
        if name == selected_color_name:
            cv2.rectangle(img, (x1, 0), (x2, BAR_HEIGHT), (255, 255, 255), 4)
    return img, section_w


def get_color_from_x(x, section_w):
    idx = x // section_w
    idx = max(0, min(idx, len(COLOR_NAMES) - 1))
    return COLOR_NAMES[idx]


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, CAM_WIDTH)
    cap.set(4, CAM_HEIGHT)

    detector = HandDetector(max_hands=1, detection_con=0.75)

    canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), np.uint8)

    selected_color_name = "Red"
    draw_color = COLORS[selected_color_name]
    xp, yp = 0, 0  # previous point

    prev_time = 0

    while True:
        success, img = cap.read()
        if not success:
            print("Camera not found / failed to read frame.")
            break

        img = cv2.flip(img, 1)  # mirror for natural drawing
        img = detector.findHands(img, draw=False)
        lm_list = detector.findPosition(img)

        img, section_w = draw_color_bar(img, selected_color_name)

        if len(lm_list) != 0:
            x1, y1 = lm_list[8][1], lm_list[8][2]   # index finger tip
            x2, y2 = lm_list[12][1], lm_list[12][2]  # middle finger tip

            fingers = detector.fingersUp()

            # Selection mode: index + middle up
            if fingers[1] == 1 and fingers[2] == 1:
                xp, yp = 0, 0
                if y1 < BAR_HEIGHT:
                    selected_color_name = get_color_from_x(x1, section_w)
                    draw_color = COLORS[selected_color_name]
                cv2.rectangle(img, (x1, y1 - 15), (x2, y2 + 15), draw_color, cv2.FILLED)

            # Draw mode: index up only
            elif fingers[1] == 1 and fingers[2] == 0:
                cv2.circle(img, (x1, y1), 10, draw_color, cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                thickness = ERASER_THICKNESS if selected_color_name == "Eraser" else BRUSH_THICKNESS
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, thickness)
                xp, yp = x1, y1

            else:
                xp, yp = 0, 0

        # Merge canvas with webcam feed
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, img_inv)
        img = cv2.bitwise_or(img, canvas)

        # FPS counter
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(img, f"FPS: {int(fps)}", (CAM_WIDTH - 150, CAM_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Air Drawing System", img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), np.uint8)
        elif key == ord('s'):
            filename = f"drawing_{int(time.time())}.png"
            cv2.imwrite(filename, canvas)
            print(f"Saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
