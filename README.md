# Hand Drawing App with MediaPipe and OpenCV

A real-time hand tracking drawing application that lets you draw on a transparent canvas using hand gestures detected via MediaPipe.

## Features

- **Real-time hand tracking** using MediaPipe
- **Drawing mode**: Use your index finger to draw
- **Eraser mode**: Pinch (thumb + index finger close) to erase with a larger brush
- **Color selection**: Index + middle finger up to enter color selection mode, move your hand across the top color bar
- **Clear canvas**: Make a fist and hold for ~30 frames to clear the entire canvas
- **Save drawings**: Press 's' to save your canvas as a PNG file
- **8 color options**: Blue, Green, Red, Cyan, Magenta, Yellow, White, Black

## Installation

1. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

1. **Run the application**:
```bash
python hand_drawing.py
```

2. **Hand Gestures**:
   - **Index finger only**: Drawing mode - move your index finger to draw
   - **Pinch (thumb + index close)**: Eraser mode - larger brush that erases
   - **Index + Middle finger up**: Color selection mode - move hand over the top color bar to select a color
   - **Fist (no fingers up)**: Hold for ~30 frames to clear the entire canvas

3. **Keyboard Shortcuts**:
   - **s**: Save the current canvas as a PNG file
   - **q** or **Esc**: Quit the application

## How It Works

1. **Hand Detection**: MediaPipe Hands detects hand landmarks in real-time
2. **Gesture Recognition**: The app counts fingers and detects specific gestures:
   - Finger counting determines which mode to activate
   - Distance between thumb and index finger detects pinch
3. **Drawing**: Index finger tip position is tracked and used to draw on a transparent canvas
4. **Canvas Overlay**: The drawing canvas is overlaid on the webcam feed

## Requirements

- Python 3.7+
- Webcam
- Good lighting for better hand detection

## Tips for Best Results

- Ensure good lighting conditions
- Keep your hand clearly visible to the camera
- Use deliberate gestures for mode switching
- The color bar is at the top of the screen - move your hand there in color selection mode
- Hold the fist gesture steady for the full duration to clear the canvas

## Troubleshooting

- **Webcam not detected**: Make sure your webcam is connected and not being used by another application
- **Poor hand tracking**: Improve lighting or adjust `min_detection_confidence` in the code
- **Gestures not recognized**: Make sure gestures are clear and deliberate

## Project Structure

```
OpenCV/
├── hand_drawing.py      # Main application file
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## License

This project is open source and available for educational purposes.
