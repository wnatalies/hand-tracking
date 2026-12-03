# Right hand drawing (2 colors), erasing
# Left hand filters 1, 2, 3, 4, 5
# Snapshot feature (doesn't work well yet)


import cv2
import numpy as np
import time
import math
import mediapipe as mp

from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw


# ============================================================
# SETTINGS
# ============================================================

MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7

FIST_HOLD_DURATION = 0.7       # Faster wipe than the previous 1.5 seconds
MAX_DRAWING_POINTS = 5000
MAX_SPARKLES = 500

CYAN = (255, 255, 0)            # OpenCV uses BGR, not RGB
PINK = (255, 0, 255)
SPARKLE_PINK = (255, 0, 255)

# Controls are intentionally swapped from the previous version:
# RIGHT hand = filters; LEFT hand = drawing / wipe / finger-heart.
SWAP_HAND_LABELS = True

FILTER_NAMES = {
    1: "RED",
    2: "YELLOW",
    3: "GREEN",
    4: "BLUE",
    5: "MONOCHROME",
}


# ============================================================
# INITIALIZE MEDIAPIPE
# ============================================================

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)


# ============================================================
# STATE
# ============================================================

# Each drawing entry is None or ((x, y), color).
drawing_points = []
sparkles = []

fist_start_time = None
active_filter = 0

last_heart_time = 0.0
HEART_COOLDOWN = 0.12

# Screenshot camera-frame gesture retained from the previous version.
snapshot_img = None
last_snapshot_time = 0.0
SNAPSHOT_COOLDOWN = 1.5


# ============================================================
# HELPERS
# ============================================================

# ============================================================
# RAINBOW TRAIL
# ============================================================

def rainbow_color(position, current_time):
    """Return a changing rainbow color in OpenCV's BGR format."""
    hue = int((position * 0.35 + current_time * 55) % 180)

    hsv_pixel = np.uint8([[[hue, 255, 255]]])
    bgr_pixel = cv2.cvtColor(
        hsv_pixel, cv2.COLOR_HSV2BGR
    )[0, 0]

    return tuple(int(value) for value in bgr_pixel)



def get_distance(p1, p2, w, h):
    x1, y1 = int(p1.x * w), int(p1.y * h)
    x2, y2 = int(p2.x * w), int(p2.y * h)
    return math.hypot(x2 - x1, y2 - y1), (x1, y1), (x2, y2)


def add_drawing_point(point, color):
    if len(drawing_points) >= MAX_DRAWING_POINTS:
        drawing_points.pop(0)
    drawing_points.append((point, color))


def break_drawing_trail():
    if not drawing_points or drawing_points[-1] is not None:
        drawing_points.append(None)


def count_extended_fingers(landmarks):
    """
    Count all five fingers, including the thumb.
    Works best with the palm facing the camera; unusual hand
    rotations can still confuse this simple landmark heuristic.
    """
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    # Thumb extension estimated by distance from thumb tip to index MCP.
    # This avoids relying on a left/right-specific x direction.
    thumb_distance = math.hypot(
        landmarks[4].x - landmarks[5].x,
        landmarks[4].y - landmarks[5].y
    )
    thumb_up = thumb_distance > 0.12

    flags = {
        "thumb": thumb_up,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up
    }
    return sum(flags.values()), flags


def apply_color_filter(image, filter_number):
    """Apply a colored overlay or monochrome filter."""
    if filter_number == 0:
        return image

    if filter_number == 5:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # BGR tint colors.
    tint_colors = {
        1: (30, 30, 235),     # Red
        2: (30, 220, 255),     # Yellow
        3: (40, 190, 40),      # Green
        4: (235, 90, 35),      # Blue
    }

    tint = np.full_like(image, tint_colors[filter_number])
    return cv2.addWeighted(image, 0.58, tint, 0.42, 0)


def detect_camera_frame(hand_landmarks, width, height):
    """Simple two-hand screenshot gesture approximation."""
    if len(hand_landmarks) != 2:
        return False

    lm1 = hand_landmarks[0].landmark
    lm2 = hand_landmarks[1].landmark

    index1_up = lm1[8].y < lm1[5].y
    index2_up = lm2[8].y < lm2[5].y
    if not (index1_up and index2_up):
        return False

    index_distance, _, _ = get_distance(lm1[8], lm2[8], width, height)
    thumb_distance, _, _ = get_distance(lm1[4], lm2[4], width, height)
    return index_distance < 220 and thumb_distance < 220


def add_pink_sparkles(cx, cy):
    """Add a burst of small pink sparkles around a finger-heart."""
    for _ in range(7):
        if len(sparkles) >= MAX_SPARKLES:
            sparkles.pop(0)

        sparkles.append({
            "x": float(cx + np.random.uniform(-22, 22)),
            "y": float(cy + np.random.uniform(-22, 22)),
            "vx": float(np.random.uniform(-2.8, 2.8)),
            "vy": float(np.random.uniform(-3.5, -0.5)),
            "life": int(np.random.randint(18, 32)),
            "max_life": 32,
            "size": int(np.random.randint(3, 7)),
        })


def render_sparkles(image):
    remaining = []

    for particle in sparkles:
        particle["x"] += particle["vx"]
        particle["y"] += particle["vy"]
        particle["vy"] += 0.08
        particle["life"] -= 1

        if particle["life"] <= 0:
            continue

        fade = particle["life"] / particle["max_life"]
        radius = max(1, int(particle["size"] * fade))
        x, y = int(particle["x"]), int(particle["y"])

        # Four-point sparkle: a small cross plus a glowing center.
        cv2.line(image, (x - radius * 2, y), (x + radius * 2, y),
                 SPARKLE_PINK, 1, cv2.LINE_AA)
        cv2.line(image, (x, y - radius * 2), (x, y + radius * 2),
                 SPARKLE_PINK, 1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius, (255, 180, 255), -1,
                   cv2.LINE_AA)

        remaining.append(particle)

    sparkles[:] = remaining


def is_finger_heart(landmarks, width, height):
    """
    Finger-heart gesture: touch/pinch the thumb tip and index tip
    together while the hand is visible. This is a practical
    approximation and may need threshold tuning for your camera.
    """
    distance, thumb, index = get_distance(
        landmarks[4], landmarks[8], width, height
    )
    palm_width, _, _ = get_distance(
        landmarks[5], landmarks[17], width, height
    )

    # Scale the threshold to hand size, with a sensible minimum.
    threshold = max(25, palm_width * 0.32)
    is_heart = distance < threshold
    center = (
        (thumb[0] + index[0]) // 2,
        (thumb[1] + index[1]) // 2
    )
    return is_heart, center


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    hands.close()
    raise RuntimeError(
        "Could not open the camera. Check macOS camera permissions "
        "and make sure another app isn't using it."
    )

print("Launching Gesture Studio!")

print("RIGHT hand: 2 fingers = rainbow; 3 fingers = cyan; 4 fingers = pink.")
print("LEFT hand: color filters (1-5 fingers).")

print("RIGHT hand: thumb + index fingertips touching = pink sparkles.")
print("Hold a fist for 0.7 seconds to wipe. Press C to clear, Q to quit.")

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Could not read a camera frame.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        right_hand_gesture = "NOT DETECTED"
        left_hand_gesture = "NOT DETECTED"
        fist_detected_this_frame = False

        detected_hands = results.multi_hand_landmarks or []
        camera_frame_detected = detect_camera_frame(
            detected_hands, width, height
        )

        # Screenshot: capture only once until the gesture is released
        # or the screenshot is cleared.
        current_time = time.time()
        if (camera_frame_detected and snapshot_img is None
                and current_time - last_snapshot_time >= SNAPSHOT_COOLDOWN):
            snapshot_img = cv2.resize(frame.copy(), (160, 120))
            last_snapshot_time = current_time
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1),
                          (255, 255, 255), 10)

        for idx, hand_lms in enumerate(detected_hands):
            mp_draw.draw_landmarks(
                frame, hand_lms, mp_hands.HAND_CONNECTIONS
            )

            lm = hand_lms.landmark
            raw_label = (
                results.multi_handedness[idx].classification[0].label
                if results.multi_handedness
                else "Right"
            )

            # Keep the previous mirrored-label option.
            if SWAP_HAND_LABELS:
                hand_type = "Left" if raw_label == "Right" else "Right"
            else:
                hand_type = raw_label

            fingers_up, flags = count_extended_fingers(lm)
            # Drawing gestures count index/middle/ring/pinky only;
            # filter gestures use the total count including the thumb.
            non_thumb_count = sum(
                flags[name] for name in ("index", "middle", "ring", "pinky")
            )
            cx, cy = int(lm[9].x * width), int(lm[9].y * height)
            idx_x, idx_y = int(lm[8].x * width), int(lm[8].y * height)

            # ------------------------------------------------
            # RIGHT HAND: DRAW / WIPE / FINGER-HEART SPARKLES
            # ------------------------------------------------
            if hand_type == "Right":
                if fingers_up in FILTER_NAMES:
                    active_filter = fingers_up
                    right_hand_gesture = (
                        f"FILTER: {FILTER_NAMES[fingers_up]}"
                    )
                else:
                    active_filter = 0
                    right_hand_gesture = "FILTER: NORMAL"

            # ------------------------------------------------
            # LEFT HAND: FILTERS
            # ------------------------------------------------
            elif hand_type == "Left":
                heart_detected, heart_center = is_finger_heart(
                    lm, width, height
                )

                # Finger heart: thumb tip touches index fingertip.
                if heart_detected:
                    left_hand_gesture = "FINGER HEART!"
                    break_drawing_trail()

                    if current_time - last_heart_time >= HEART_COOLDOWN:
                        add_pink_sparkles(*heart_center)
                        last_heart_time = current_time

                # Fist: the four non-thumb fingers are folded.
                elif (not flags["index"] and not flags["middle"]
                      and not flags["ring"] and not flags["pinky"]):
                    fist_detected_this_frame = True
                    left_hand_gesture = "HOLD FIST TO WIPE"
                    break_drawing_trail()

                # Two fingers: index + middle = rainbow.
                elif (non_thumb_count == 2 and flags["index"]
                      and flags["middle"] and not flags["ring"]
                      and not flags["pinky"]):
                    left_hand_gesture = "RAINBOW BRUSH"
                    color = rainbow_color(idx_x, current_time)

                    cv2.circle(frame, (idx_x, idx_y), 8, color, -1,
                               cv2.LINE_AA)
                    add_drawing_point((idx_x, idx_y), color)

                # Three fingers: index + middle + ring = cyan.
                elif (non_thumb_count == 3 and flags["index"]
                      and flags["middle"] and flags["ring"]
                      and not flags["pinky"]):
                    left_hand_gesture = "CYAN BRUSH"
                    cv2.circle(frame, (idx_x, idx_y), 8, CYAN, -1,
                               cv2.LINE_AA)
                    add_drawing_point((idx_x, idx_y), CYAN)

                # Four fingers: index + middle + ring + pinky = pink.
                elif (non_thumb_count == 4 and flags["index"]
                      and flags["middle"] and flags["ring"]
                      and flags["pinky"]):
                    left_hand_gesture = "PINK BRUSH"
                    cv2.circle(frame, (idx_x, idx_y), 8, PINK, -1,
                               cv2.LINE_AA)
                    add_drawing_point((idx_x, idx_y), PINK)

                else:
                    left_hand_gesture = "IDLE"
                    break_drawing_trail()

        if not detected_hands:
            break_drawing_trail()

        # ----------------------------------------------------
        # FIST WIPE TIMER
        # ----------------------------------------------------
        if fist_detected_this_frame:
            if fist_start_time is None:
                fist_start_time = time.time()

            elapsed = time.time() - fist_start_time
            countdown = max(0.0, FIST_HOLD_DURATION - elapsed)

            if countdown > 0:
                cv2.putText(
                    frame, f"WIPING IN: {countdown:.1f}s",
                    (max(10, width // 2 - 120), height // 2),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.9, (0, 0, 255), 2,
                    cv2.LINE_AA
                )
            else:
                drawing_points.clear()
                sparkles.clear()
                snapshot_img = None
                fist_start_time = None
        else:
            fist_start_time = None

        # ----------------------------------------------------
        # DRAW TRAILS
        # ----------------------------------------------------
        for i in range(1, len(drawing_points)):
            previous = drawing_points[i - 1]
            current = drawing_points[i]
            if previous is None or current is None:
                continue

            previous_point, _ = previous
            current_point, current_color = current
            cv2.line(frame, previous_point, current_point, current_color,
                     5, cv2.LINE_AA)

        # ----------------------------------------------------
        # PINK SPARKLES
        # ----------------------------------------------------
        sparkle_layer = frame.copy()
        render_sparkles(sparkle_layer)
        frame = cv2.addWeighted(frame, 0.45, sparkle_layer, 0.55, 0)

        # ----------------------------------------------------
        # FILTERS
        # ----------------------------------------------------
        frame = apply_color_filter(frame, active_filter)

        # ----------------------------------------------------
        # SCREENSHOT THUMBNAIL
        # ----------------------------------------------------
        if snapshot_img is not None:
            x1, y1 = 20, height - 140
            x2, y2 = x1 + 160, y1 + 120
            if x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height:
                frame[y1:y2, x1:x2] = snapshot_img
                cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2),
                              (0, 255, 255), 2)

        # ----------------------------------------------------
        # HUD
        # ----------------------------------------------------
        cv2.rectangle(frame, (0, 0), (width, 68), (20, 20, 20), -1)
        cv2.putText(frame, f"RIGHT (FILTER): {right_hand_gesture}",
                    (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"LEFT (PEN): {left_hand_gesture}",
                    (15, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (255, 200, 0), 2, cv2.LINE_AA)

        cv2.imshow("Advanced AI Gesture Sandbox", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            drawing_points.clear()
            sparkles.clear()
            snapshot_img = None
            fist_start_time = None
        elif key == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()




