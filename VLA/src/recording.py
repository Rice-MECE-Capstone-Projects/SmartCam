"""Bounded, ordered evidence writes outside the motion loop."""
import queue
import threading

import cv2

from common import append_event


class FrameWriter:
    def __init__(self, directory):
        self.directory = directory
        (directory / "rgb").mkdir()
        self.jobs = queue.Queue(maxsize=16)
        self.error = None
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def check(self):
        if self.error:
            raise RuntimeError("frame recorder failed") from self.error

    def submit(self, pixels, decision, sensors):
        self.check()
        try:
            self.jobs.put_nowait((pixels, decision, sensors))
        except queue.Full as exc:
            raise RuntimeError("frame recorder backlog") from exc

    def write(self):
        try:
            while not self.closed.is_set() or not self.jobs.empty():
                try:
                    pixels, decision, sensors = self.jobs.get(timeout=.1)
                except queue.Empty:
                    continue
                if not cv2.imwrite(str(self.directory / decision["image"]), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError("RGB frame write failed")
                append_event(self.directory / "sensor_samples.jsonl", sensors)
                append_event(self.directory / "decisions.jsonl", decision)
        except Exception as exc:
            self.error = exc

    def close(self):
        self.closed.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("frame recorder flush timed out")
        self.check()
