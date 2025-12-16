"""RDK X5 controller integration stub.

Replace with real RDK X5 SDK calls for movement, image capture and telemetry.
"""
from typing import Any
from PIL import Image


class RDKX5Controller:
    def __init__(self, connection_str: str = None):
        self.connection_str = connection_str
        self.connected = False

    def connect(self) -> bool:
        # TODO: use official SDK to connect to the robot
        self.connected = True
        return True

    def move_to(self, waypoint: str) -> bool:
        # TODO: implement real movement commands
        print(f"[robot] moving to {waypoint}")
        return True

    def capture_image(self) -> Image.Image:
        # TODO: capture from device camera; here we load a placeholder if available
        try:
            return Image.open("data/point_1.jpg").convert("RGB")
        except Exception:
            # create a blank image as fallback
            from PIL import Image as PILImage

            return PILImage.new("RGB", (640, 480), (128, 128, 128))

    def send_alert(self, payload: dict) -> bool:
        # TODO: send structured alert to central server via network stack
        print("[robot] ALERT ->", payload)
        return True


if __name__ == "__main__":
    r = RDKX5Controller()
    r.connect()
    r.move_to("point_1")
    img = r.capture_image()
    print(type(img))
