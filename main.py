import cv2
import datetime

from detection import detect_objects
from motion import detect_motion
from alerts import handle_alert
from logger import log_event


cap = cv2.VideoCapture("video.mp4")

frame_skip = 2
frame_count = 0

ret, frame1 = cap.read()
ret, frame2 = cap.read()


while ret:

    frame_count += 1

    if frame_count % frame_skip != 0:

        frame1 = frame2
        ret, frame2 = cap.read()
        continue


    (
        annotated_frame,
        person_detected,
        person_count,
        vehicle_count
    ) = detect_objects(frame1)


    annotated_frame, motion_detected, motion_area = detect_motion(
        frame1,
        frame2,
        annotated_frame
    )


    alert_text = handle_alert(
        annotated_frame,
        person_detected,
        motion_detected,
        motion_area
    )


    if alert_text:

        print(alert_text)

        log_event(alert_text)

        cv2.putText(
            annotated_frame,
            alert_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )


    # Dashboard counters

    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Vehicles: {vehicle_count}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Total Objects: {person_count + vehicle_count}",
        (20, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )


    # Crowd detection alert

    if person_count >= 4:

        cv2.putText(
            annotated_frame,
            "CROWD ALERT DETECTED",
            (350, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )


    # Timestamp overlay

    timestamp = datetime.datetime.now().strftime(
        "%d %b %Y %H:%M:%S"
    )

    cv2.putText(
        annotated_frame,
        timestamp,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # Status text

    cv2.putText(
        annotated_frame,
        "ShieldVision Monitoring Active",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )


    cv2.imshow(
        "ShieldVision AI Monitoring Console",
        annotated_frame
    )


    frame1 = frame2
    ret, frame2 = cap.read()


    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()