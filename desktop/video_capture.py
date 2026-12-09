import os
from threading import Condition, Event, Thread

import cv2
import numpy as np


BUILT_IN_SOURCE = "built-in"
BUILT_IN_CAMERA_NAME = "LGE Camera"
REALSENSE_SOURCE = "realsense"


def open_capture(source):
    if source == BUILT_IN_SOURCE:
        return open_built_in_camera()
    if source == REALSENSE_SOURCE:
        from cv2_enumerate_cameras import enumerate_cameras

        for device in enumerate_cameras(cv2.CAP_DSHOW):
            name = device.name.lower()
            if "realsense" in name and name.endswith("rgb"):
                capture = cv2.VideoCapture(device.index, cv2.CAP_DSHOW)
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                if capture.isOpened() and capture.read()[0]:
                    return capture
                capture.release()
        return RealSenseCapture()
    return cv2.VideoCapture(source)


def open_built_in_camera():
    """Keep the original LG camera preference, allow an explicit OpenCV index."""
    configured = os.environ.get("PPODDEUK_CAMERA")
    cap = None
    if configured is None and os.name == "nt":
        try:
            from cv2_enumerate_cameras import enumerate_cameras
            for device in enumerate_cameras(cv2.CAP_DSHOW):
                if device.name == BUILT_IN_CAMERA_NAME and (device.vid, device.pid) == (0x30C9, 0x005C):
                    cap = cv2.VideoCapture(device.index, device.backend)
                    break
        except ImportError:
            pass
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        cap = cv2.VideoCapture(int(configured or "0"))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Check webcam permissions and PPODDEUK_CAMERA (default 0).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


class RealSenseCapture:
    def __init__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise RuntimeError(f"pyrealsense2 import failed: {error}") from error

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.pipeline.start(config)
        self.opened = True

    def isOpened(self):
        return self.opened

    def read(self):
        color_frame = self.pipeline.wait_for_frames().get_color_frame()
        if not color_frame:
            return False, None
        return True, np.asanyarray(color_frame.get_data()).copy()

    def release(self):
        if self.opened:
            self.opened = False
            self.pipeline.stop()


class LatestCameraFrames:
    """Keep one unprocessed camera frame while the model works."""

    def __init__(self, capture, preview):
        self.capture = capture
        self.preview = preview
        self.condition = Condition()
        self.stop = Event()
        self.thread = Thread(target=self._read_frames, name="camera-preview", daemon=True)
        self.frame = None
        self.sequence = 0
        self.consumed = 0
        self.finished = False
        self.error = None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def _read_frames(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self.condition:
                    self.frame = frame
                    self.sequence += 1
                    self.condition.notify()
                if not self.stop.is_set():
                    self.preview(frame)
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.finished = True
                self.condition.notify()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != self.consumed or self.finished)
            if self.sequence != self.consumed:
                self.consumed = self.sequence
                return True, self.frame
            if self.error is not None:
                raise RuntimeError("Camera frame acquisition failed") from self.error
            return False, None
