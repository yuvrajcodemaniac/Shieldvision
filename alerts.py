import cv2
import time
import os

# ---------------- CREATE EVIDENCE FOLDER ----------------

if not os.path.exists("evidence"):
    os.makedirs("evidence")


last_saved_time = 0
save_interval = 5


# ---------------- SUSPICIOUS ACTIVITY VARIABLES ----------------

person_start_time = None
loitering_threshold = 5

entry_counter = 0
entry_threshold = 3

motion_spike_threshold = 15000


def handle_alert(
    annotated_frame,
    person_detected,
    motion_detected,
    motion_area=0
):

    global last_saved_time
    global person_start_time
    global entry_counter

    current_time = time.time()

    alert_text = None


    # ---------------- LOITERING DETECTION ----------------

    if person_detected:

        if person_start_time is None:
            person_start_time = current_time

        elif current_time - person_start_time > loitering_threshold:

            alert_text = "SUSPICIOUS: Loitering detected"

    else:
        person_start_time = None


    # ---------------- REPEATED ENTRY DETECTION ----------------

    if person_detected:

        entry_counter += 1

        if entry_counter > entry_threshold:

            alert_text = "SUSPICIOUS: Repeated entry detected"


    # ---------------- UNKNOWN MOTION DETECTION ----------------

    if motion_detected and not person_detected:

        alert_text = "SUSPICIOUS: Unknown motion detected"


    # ---------------- SUDDEN MOTION SPIKE ----------------

    if motion_area > motion_spike_threshold:

        alert_text = "SUSPICIOUS: Sudden movement detected"


    # ---------------- NORMAL ALERT FALLBACK ----------------

    if alert_text is None:

        if person_detected:
            alert_text = "Person detected"

        elif motion_detected:
            alert_text = "Motion detected"


    # ---------------- SAVE EVIDENCE ----------------

    if alert_text and current_time - last_saved_time > save_interval:

        filename = f"evidence/alert_{int(current_time)}.jpg"

        cv2.imwrite(filename, annotated_frame)

        last_saved_time = current_time

        return alert_text

    return None