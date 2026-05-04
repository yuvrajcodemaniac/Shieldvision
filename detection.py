from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")


def detect_objects(frame):

    frame_small = cv2.resize(frame, (640, 384))

    results = model(frame_small)

    annotated_small = results[0].plot()

    annotated_frame = cv2.resize(
        annotated_small,
        (frame.shape[1], frame.shape[0])
    )

    boxes = results[0].boxes

    person_count = 0
    vehicle_count = 0

    if boxes is not None:

        for cls in boxes.cls:

            cls = int(cls)

            if cls == 0:
                person_count += 1

            if cls in [2, 3, 5, 7]:
                vehicle_count += 1

    person_detected = person_count > 0

    return (
        annotated_frame,
        person_detected,
        person_count,
        vehicle_count
    )