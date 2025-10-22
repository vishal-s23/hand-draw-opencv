import cv2
import mediapipe as mp
import numpy as np
from collections import deque

class HandDrawingApp:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Drawing settings
        self.canvas = None
        self.drawing_color = (255, 0, 0)  # Blue (BGR)
        self.brush_thickness = 5
        self.eraser_thickness = 30
        
        # Color palette for selection
        self.colors = [
            (255, 0, 0),      # Blue
            (0, 255, 0),      # Green
            (0, 0, 255),      # Red
            (255, 255, 0),    # Cyan
            (255, 0, 255),    # Magenta
            (0, 255, 255),    # Yellow
            (255, 255, 255),  # White
            (0, 0, 0),        # Black
        ]
        
        # State tracking
        self.prev_x, self.prev_y = None, None
        self.mode = "draw"  # draw, erase, color_select
        self.fist_counter = 0
        self.fist_threshold = 30
        
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def count_fingers(self, landmarks, hand_label):
        """Count number of fingers up"""
        fingers = []
        
        # Thumb
        if hand_label == "Right":
            if landmarks[4][0] < landmarks[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if landmarks[4][0] > landmarks[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)
        
        # Other fingers
        tip_ids = [8, 12, 16, 20]
        for tip_id in tip_ids:
            if landmarks[tip_id][1] < landmarks[tip_id - 2][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers
    
    def draw_color_palette(self, frame):
        """Draw color selection bar at the top"""
        bar_height = 60
        color_width = frame.shape[1] // len(self.colors)
        
        for i, color in enumerate(self.colors):
            x1 = i * color_width
            x2 = (i + 1) * color_width
            cv2.rectangle(frame, (x1, 0), (x2, bar_height), color, -1)
            
            # Highlight selected color
            if color == self.drawing_color:
                cv2.rectangle(frame, (x1, 0), (x2, bar_height), (255, 255, 255), 3)
        
        return bar_height
    
    def detect_pinch(self, landmarks):
        """Detect pinch gesture (thumb and index finger close)"""
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = self.calculate_distance(thumb_tip, index_tip)
        return distance < 40
    
    def process_frame(self, frame):
        """Process each frame for hand detection and drawing"""
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Initialize canvas if needed
        if self.canvas is None:
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        # Draw color palette
        bar_height = self.draw_color_palette(frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                
                # Get hand label
                hand_label = hand_handedness.classification[0].label
                
                # Extract landmark coordinates
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append((int(lm.x * w), int(lm.y * h)))
                
                # Count fingers
                fingers = self.count_fingers(landmarks, hand_label)
                fingers_up = sum(fingers)
                
                # Get index finger tip position
                index_tip = landmarks[8]
                
                # Gesture detection
                # 1. Fist (no fingers) - Clear canvas
                if fingers_up == 0:
                    self.fist_counter += 1
                    if self.fist_counter >= self.fist_threshold:
                        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
                        self.fist_counter = 0
                        cv2.putText(frame, "Canvas Cleared!", (w//2 - 100, h//2),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    self.fist_counter = 0
                
                # 2. Index + Middle finger up - Color selection mode
                if fingers == [0, 1, 1, 0, 0]:
                    self.mode = "color_select"
                    if index_tip[1] < bar_height:
                        color_idx = min(index_tip[0] // (w // len(self.colors)), len(self.colors) - 1)
                        self.drawing_color = self.colors[color_idx]
                    self.prev_x, self.prev_y = None, None
                
                # 3. Pinch - Eraser mode
                elif self.detect_pinch(landmarks):
                    self.mode = "erase"
                    if self.prev_x is not None and self.prev_y is not None:
                        cv2.line(self.canvas, (self.prev_x, self.prev_y),
                               (index_tip[0], index_tip[1]), (0, 0, 0), self.eraser_thickness)
                    self.prev_x, self.prev_y = index_tip[0], index_tip[1]
                
                # 4. Index finger only - Drawing mode
                elif fingers == [0, 1, 0, 0, 0]:
                    self.mode = "draw"
                    if index_tip[1] > bar_height:  # Don't draw on color bar
                        if self.prev_x is not None and self.prev_y is not None:
                            cv2.line(self.canvas, (self.prev_x, self.prev_y),
                                   (index_tip[0], index_tip[1]), self.drawing_color, self.brush_thickness)
                        self.prev_x, self.prev_y = index_tip[0], index_tip[1]
                    else:
                        self.prev_x, self.prev_y = None, None
                
                else:
                    self.prev_x, self.prev_y = None, None
                
                # Display mode and finger count
                cv2.putText(frame, f"Mode: {self.mode.upper()}", (10, h - 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Fingers: {fingers_up}", (10, h - 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show fist counter progress
                if fingers_up == 0 and self.fist_counter > 0:
                    progress = int((self.fist_counter / self.fist_threshold) * 100)
                    cv2.putText(frame, f"Clear: {progress}%", (10, h - 90),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            self.prev_x, self.prev_y = None, None
            self.fist_counter = 0
        
        # Merge canvas with frame
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        
        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        frame = cv2.add(frame_bg, canvas_fg)
        
        # Display instructions
        cv2.putText(frame, "s: Save | q/Esc: Quit", (10, 30),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Hand Drawing App Started!")
        print("=" * 50)
        print("GESTURES:")
        print("  - Index finger only: Draw")
        print("  - Pinch (thumb + index): Eraser")
        print("  - Index + Middle up: Color selection (move over top bar)")
        print("  - Fist (hold ~30 frames): Clear canvas")
        print("\nKEYBOARD:")
        print("  - 's': Save canvas")
        print("  - 'q' or 'Esc': Quit")
        print("=" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Display
            cv2.imshow("Hand Drawing App", processed_frame)
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # q or Esc
                break
            elif key == ord('s'):  # Save canvas
                filename = f"drawing_{cv2.getTickCount()}.png"
                cv2.imwrite(filename, self.canvas)
                print(f"Canvas saved as {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()

if __name__ == "__main__":
    app = HandDrawingApp()
    app.run()
