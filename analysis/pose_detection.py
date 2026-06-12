import cv2
import mediapipe as mp
import os

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def analyze_video(video_path):

    cap = cv2.VideoCapture(video_path)

    success, frame = cap.read()

    if not success:
        return None

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(
        static_image_mode=True,
        min_detection_confidence=0.5
    ) as pose:

        results = pose.process(rgb_frame)

        if results.pose_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            output_path = video_path + "_pose.jpg"

            cv2.imwrite(output_path, frame)

            return output_path

    return None