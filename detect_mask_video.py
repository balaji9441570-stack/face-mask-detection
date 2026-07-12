"""
detect_mask_video.py
---------------------
Real-time face mask detection from a webcam feed.

Usage:
    python detect_mask_video.py \
        --face face_detector \
        --model mask_detector.h5 \
        --confidence 0.5

Press 'q' to quit the video window.
"""

import argparse
import os
import time

import cv2
import imutils
import numpy as np
from imutils.video import VideoStream
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--face", type=str, default="face_detector",
                    help="path to folder containing face detector model (deploy.prototxt + .caffemodel)")
    ap.add_argument("-m", "--model", type=str, default="mask_detector.h5",
                    help="path to trained face mask detector model")
    ap.add_argument("-c", "--confidence", type=float, default=0.5,
                    help="minimum probability to filter weak face detections")
    return ap.parse_args()


def detect_and_predict_mask(frame, face_net, mask_net, confidence_threshold):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))

    face_net.setInput(blob)
    detections = face_net.forward()

    faces, locs, preds = [], [], []

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (start_x, start_y, end_x, end_y) = box.astype("int")

            # clamp to frame bounds
            (start_x, start_y) = (max(0, start_x), max(0, start_y))
            (end_x, end_y) = (min(w - 1, end_x), min(h - 1, end_y))

            face = frame[start_y:end_y, start_x:end_x]
            if face.size == 0:
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            locs.append((start_x, start_y, end_x, end_y))

    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = mask_net.predict(faces, batch_size=32)

    return (locs, preds)


def main():
    args = parse_args()

    print("[INFO] loading face detector model...")
    prototxt_path = os.path.join(args.face, "deploy.prototxt")
    weights_path = os.path.join(args.face, "res10_300x300_ssd_iter_140000.caffemodel")
    face_net = cv2.dnn.readNet(prototxt_path, weights_path)

    print("[INFO] loading face mask detector model...")
    mask_net = load_model(args.model)

    print("[INFO] starting video stream...")
    vs = VideoStream(src=0).start()
    time.sleep(2.0)

    while True:
        frame = vs.read()
        frame = imutils.resize(frame, width=600)

        (locs, preds) = detect_and_predict_mask(frame, face_net, mask_net, args.confidence)

        for (box, pred) in zip(locs, preds):
            (start_x, start_y, end_x, end_y) = box
            (mask, without_mask) = pred

            label = "Mask" if mask > without_mask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

            label_text = f"{label}: {max(mask, without_mask) * 100:.2f}%"

            cv2.putText(frame, label_text, (start_x, start_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), color, 2)

        cv2.imshow("Face Mask Detector", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    vs.stop()


if __name__ == "__main__":
    main()
