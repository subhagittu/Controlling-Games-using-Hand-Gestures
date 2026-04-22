import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe.tasks.python.components.containers import NormalizedLandmark
import time
import numpy as np
import math
from control_key_file import right_pressed, left_pressed, up_pressed, down_pressed
from control_key_file import KeyOn, KeyOff

# ── Key aliases ─────────────────────────────────────────────────────────────
left_key_pressed  = left_pressed
right_key_pressed = right_pressed
up_key_pressed    = up_pressed
down_key_pressed  = down_pressed

time.sleep(2.0)
current_key_pressed = set()

# ── Landmark indices (same as the old mp_hand.HandLandmark) ─────────────────
tipIds = [4, 8, 12, 16, 20]       # Thumb, Index, Middle, Ring, Pinky tips

# ── Connection pairs for drawing (mirrors HAND_CONNECTIONS) ──────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # Thumb
    (0,5),(5,6),(6,7),(7,8),          # Index
    (9,10),(10,11),(11,12),           # Middle
    (0,9),(5,9),(9,13),(13,14),       # Palm / Middle base
    (13,14),(14,15),(15,16),          # Ring
    (0,17),(13,17),(17,18),(18,19),(19,20),  # Pinky
]

# ── Build the HandLandmarker ──────────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ── Helper: draw landmarks & connections on the BGR frame ────────────────────
def draw_hand(image, landmarks_px):
    for cx, cy in landmarks_px:
        cv2.circle(image, (cx, cy), 4, (0, 255, 0), cv2.FILLED)
    for start, end in HAND_CONNECTIONS:
        cv2.line(image, landmarks_px[start], landmarks_px[end], (255, 0, 0), 2)


# ── Helper: draw HUD text box ────────────────────────────────────────────────
def draw_hud(image, label, color):
    h, w, _ = image.shape
    box_w, box_h = 250, 100
    tl = (w - box_w - 20, 20)
    br = (w - 20, 20 + box_h)
    cv2.rectangle(image, tl, br, (0, 0, 0), cv2.FILLED)
    font_scale, thickness = 2, 5
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_TRIPLEX, font_scale, thickness)
    tx = tl[0] + (box_w - tw) // 2
    ty = tl[1] + (box_h + th) // 2
    cv2.putText(image, label, (tx, ty), cv2.FONT_HERSHEY_TRIPLEX, font_scale, color, thickness)


# ── Video capture ─────────────────────────────────────────────────────────────
video = cv2.VideoCapture(0)

while True:
    keyPressed       = False
    key_count        = 0
    key_pressed_val  = 0

    ret, bgr_frame = video.read()
    if not ret:
        break

    h, w, _ = bgr_frame.shape

    # MediaPipe Tasks expects RGB
    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = landmarker.detect(mp_image)

    lmList = []   # [[id, cx, cy], ...]
    text   = ""   # "Left" | "Right" | ""

    if result.hand_landmarks:
        # ── Handedness label (first detected hand) ───────────────────────────
        if result.handedness:
            text = result.handedness[0][0].display_name   # "Left" or "Right"

        for hand_lms in result.hand_landmarks:
            # Convert normalised → pixel coords
            px_coords = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            draw_hand(bgr_frame, px_coords)

            # Build lmList from the first hand only (matches original behaviour)
            if not lmList:
                for idx, (cx, cy) in enumerate(px_coords):
                    lmList.append([idx, cx, cy])

    # ── Finger counting ───────────────────────────────────────────────────────
    fingers = []
    if lmList:
        # ── Thumb: use left/right comparison based on hand orientation ────────
        # Determine hand side geometrically:
        #   Wrist = lm[0], Pinky-MCP = lm[17], Index-MCP = lm[5]
        #   If pinky_x < index_x  → user's LEFT hand (in normal/mirrored view)
        #   If pinky_x > index_x  → user's RIGHT hand
        wrist_x   = lmList[0][1]
        index_mcp_x = lmList[5][1]
        pinky_mcp_x = lmList[17][1]
        # is_left_hand: pinky MCP is to the left of index MCP in screen coords
        is_left_hand = pinky_mcp_x < index_mcp_x

        if is_left_hand:
            # Left hand: thumb tip to the RIGHT of IP joint means extended
            if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            # Right hand: thumb tip to the LEFT of IP joint means extended
            if lmList[tipIds[0]][1] < lmList[tipIds[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        # Other four fingers (vertical comparison — same for both hands)
        for i in range(1, 5):
            if lmList[tipIds[i]][2] < lmList[tipIds[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        total = fingers.count(1)

        # ── Flat/open hand detection (4 or 5 fingers up) ──────────────────────
        # Check that all four main fingers (index–pinky) are extended
        four_fingers_up = all(fingers[i] == 1 for i in range(1, 5))

        # ── Gesture → key mapping ─────────────────────────────────────────────
        # LEFT gesture:  user places FLAT LEFT HAND (open palm, left hand)
        # RIGHT gesture: user places FLAT RIGHT HAND (open palm, right hand)
        if four_fingers_up and is_left_hand:
            draw_hud(bgr_frame, "LEFT", (255, 255, 0))
            KeyOn(left_key_pressed)
            current_key_pressed.add(left_key_pressed)
            key_pressed_val = left_key_pressed
            keyPressed = True
            key_count += 1

        elif four_fingers_up and not is_left_hand:
            draw_hud(bgr_frame, "RIGHT", (255, 182, 193))
            KeyOn(right_key_pressed)
            current_key_pressed.add(right_key_pressed)
            key_pressed_val = right_key_pressed
            keyPressed = True
            key_count += 1

        elif total == 1:
            draw_hud(bgr_frame, "UP", (255, 255, 255))
            KeyOn(up_key_pressed)
            current_key_pressed.add(up_key_pressed)
            key_pressed_val = up_key_pressed
            keyPressed = True
            key_count += 1

        elif total == 0:
            draw_hud(bgr_frame, "Down", (0, 255, 255))
            KeyOn(down_key_pressed)
            current_key_pressed.add(down_key_pressed)
            key_pressed_val = down_key_pressed
            keyPressed = True
            key_count += 1

    # ── Release keys when no gesture is active ────────────────────────────────
    if not keyPressed and current_key_pressed:
        for key in current_key_pressed:
            KeyOff(key)
        current_key_pressed = set()
    elif key_count == 1 and len(current_key_pressed) == 2:
        for key in current_key_pressed:
            if key_pressed_val != key:
                KeyOff(key)
        current_key_pressed = set()

    cv2.imshow("Frame", bgr_frame)
    if cv2.waitKey(1) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
landmarker.close()
