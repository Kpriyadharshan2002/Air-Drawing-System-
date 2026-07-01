# AI-Powered Air Drawing System

Draw in the air using just your index finger — a touchless drawing app powered by
real-time hand tracking (MediaPipe Hands) and OpenCV.

## Features
- Real-time hand landmark detection (21 points) via webcam
- Draw mode: raise only your index finger
- Selection mode: raise index + middle finger, hover the top bar to pick a color or eraser
- Multiple colors + eraser
- Save your drawing as a PNG
- Clear canvas anytime
- Live FPS counter

## Requirements
- Python 3.8 – 3.11
- A webcam

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Controls
| Gesture / Key            | Action                          |
|---------------------------|----------------------------------|
| Index finger only up      | Draw                            |
| Index + Middle finger up  | Selection mode (pick color bar) |
| `c`                        | Clear canvas                    |
| `s`                        | Save drawing as PNG             |
| `q`                        | Quit                             |

## Project Structure
```
air_drawing/
├── main.py                   # Main application loop
├── hand_tracking_module.py   # Reusable HandDetector class (MediaPipe wrapper)
├── requirements.txt
└── README.md
```

## How It Works
1. **Hand Detection** – MediaPipe Hands processes each webcam frame and returns 21 landmarks per detected hand.
2. **Landmark Tracking** – The index fingertip (landmark #8) position is tracked frame to frame.
3. **Gesture Detection** – `fingersUp()` checks the y-position of each fingertip relative to its lower joint to determine which fingers are raised, deciding Draw vs Selection vs Idle mode.
4. **Virtual Canvas** – A blank NumPy array (same size as the webcam frame) accumulates drawn strokes using `cv2.line()` between consecutive finger positions.
5. **Merging** – The canvas is masked and overlaid onto the live webcam feed using `cv2.bitwise_and` / `cv2.bitwise_or`, so strokes appear directly on the video.

## Possible Extensions
- Add gesture to change brush thickness
- Add shape recognition (circle, square) from drawn strokes
- Two-hand support (one hand draws, other picks color)
- Export drawing as SVG/vector path instead of raster
