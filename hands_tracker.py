import pyOSC3 as OSC
import cv2
import time
import mediapipe as mp
import numpy as np
import threading

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

c = OSC.OSCClient()
c.connect(('localhost', 9999))

def send_osc(address, args):
    msg = OSC.OSCMessage()
    msg.setAddress(address)
    msg.append(args)
    c.send(msg)

# Shared state
latest_frame = None
latest_result = None
lock = threading.Lock()

mp_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_landmarks_style = mp.tasks.vision.drawing_styles.get_default_hand_landmarks_style()
mp_drawing_connections_style = mp.tasks.vision.drawing_styles.get_default_hand_connections_style()

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def find_closest_hand_idx(hand_landmarks_list):
    min_dist = 1e9
    closest_idx = -1
    
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        # z_coordinates = [landmark.z for landmark in hand_landmarks]
        tmp_min_dist = min([landmark.z for landmark in hand_landmarks])

        if tmp_min_dist < min_dist:
            min_dist = tmp_min_dist
            closest_idx = idx

    return closest_idx


def compute_orientation_from_landmarks(hand_landmarks):
    # we get the joints of highest interest to compute hand orientation
    wrist = hand_landmarks[0]
    middlefinger = hand_landmarks[9]
    
    # we compute the orientation from them, assuming the camera is capturing from below
    distx = middlefinger.x - wrist.x
    disty = middlefinger.y - wrist.y
    distz = middlefinger.z - wrist.z
    azi = np.arctan2(disty, distx)
    xydist = np.sqrt(distx * distx + disty * disty)
    ele = np.arctan2(xydist, distz)

    print(f"azi : {azi}")
    print(f"ele : {ele}")
    print(f"z   : {wrist.z}")

    return float(azi), float(ele)

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    closest_idx = find_closest_hand_idx(hand_landmarks_list)

    # Loop through the detected hands to visualize.
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # only draw closest hand
        if idx != closest_idx:
            continue

        # Draw the hand landmarks.
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_connections,
            mp_drawing_landmarks_style,
            mp_drawing_connections_style)
            # mp_drawing_styles.get_default_hand_landmarks_style(),
            # mp_drawing_styles.get_default_hand_connections_style())

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # Draw handedness (left or right hand) on the image.
        cv2.putText(annotated_image, f"{handedness[0].category_name}",
                    (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                    FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

    return annotated_image

# thread-safe mediapipe detection callback -------------------------------------
# todo : optimize and pass thread-safe bounding boxes and handednesses
def on_mp_result(result: vision.HandLandmarkerResult,
                 output_image: mp.Image,
                 timestamp_ms: int):
    global latest_result
    with lock:
        latest_result = result

    if result.hand_landmarks:
        hand_landmarks_list = result.hand_landmarks
        handedness_list = result.handedness

        idx = find_closest_hand_idx(hand_landmarks_list)
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]
        
        azi, ele = compute_orientation_from_landmarks(hand_landmarks)
        send_osc('/hand', (azi, ele))
        return

        for idx in range(len(hand_landmarks_list)):
            hand_landmarks = hand_landmarks_list[idx]
            handedness = handedness_list[idx]
            # print(handedness[0])
            # height, width, _ = output_image.shape
            x_coordinates = [landmark.x for landmark in hand_landmarks]
            y_coordinates = [landmark.y for landmark in hand_landmarks]
            z_coordinates = [landmark.z for landmark in hand_landmarks]
            center_x = min(x_coordinates) + max(x_coordinates) * 0.5
            center_y = min(y_coordinates) + max(y_coordinates) * 0.5
            center_z = min(z_coordinates) + max(z_coordinates) * 0.5
            send_osc('/' + handedness[0].category_name, (center_x, center_y, center_z))
    else:
        # print("no hands ...")
        pass

# initialisation of mediapipe detector -----------------------------------------
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='models/hand_landmarker.task'),
    num_hands=2,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=on_mp_result
)
detector = vision.HandLandmarker.create_from_options(options)

# start video capture with opencv ----------------------------------------------
cap = cv2.VideoCapture(0)


# MAIN =========================================================================
def main():
    while cap.isOpened():
        # get new camera frame -------------------------------------------------
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        if not ret:
            break

        # store latest frame + get latest result -------------------------------
        with lock:
            latest_frame = frame.copy()
            result = latest_result

        # send to MediaPipe ----------------------------------------------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = int(time.time() * 1000)
        detector.detect_async(mp_image, timestamp_ms)

        # Draw + display -------------------------------------------------------
        display = frame.copy()
        if result and result.hand_landmarks:
            display = draw_landmarks_on_image(display, result)

        cv2.imshow("frame", display)

        if cv2.waitKey(1) & 0xFF == 27: # ord('q')
            break

    cap.release() 
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
