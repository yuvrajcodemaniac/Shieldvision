import time


def log_event(alert_text):

    if alert_text is None:
        return

    with open("log.txt", "a") as file:

        file.write(
            f"{time.ctime()} - {alert_text}\n"
        )