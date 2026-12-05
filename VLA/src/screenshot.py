"""Capture only the X11 window owned by this episode's Gazebo client."""
import os
import re
import subprocess
import time


WINDOW = re.compile(r"0x[0-9a-fA-F]+")
OWNER = re.compile(r"=\s*(\d+)\s*$")
DIMENSIONS = re.compile(r"(\d+)x(\d+)[+-]\d+[+-]\d+")


def find_gazebo_window(pid, display):
    # Xvfb has no window manager, so enumerate normal windows with XQueryTree.
    root = subprocess.run(["xwininfo", "-display", display, "-root", "-tree"],
                          capture_output=True, text=True, timeout=2, check=True).stdout
    candidates = []
    for line in root.splitlines():
        window = WINDOW.search(line)
        geometry = DIMENSIONS.search(line)
        if not window or not geometry or not re.search(r"gazebo|gzclient", line, re.IGNORECASE):
            continue
        width, height = map(int, geometry.groups())
        if min(width, height) < 100:
            continue
        owner = subprocess.run(["xprop", "-display", display, "-id", window[0], "_NET_WM_PID"],
                               capture_output=True, text=True, timeout=2)
        match = OWNER.search(owner.stdout)
        if owner.returncode == 0 and match and int(match[1]) == pid:
            candidates.append((width * height, window[0]))
    return max(candidates)[1] if candidates else None


def capture_gazebo(pid, output):
    display = os.environ.get("DISPLAY")
    if not display:
        raise RuntimeError("DISPLAY is required for the Gazebo screenshot")
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        window = find_gazebo_window(pid, display)
        if window:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "x11grab",
                            "-window_id", str(int(window, 16)), "-i", display, "-frames:v", "1",
                            "-threads", "1", str(output)], capture_output=True, timeout=5, check=True)
            return {"window": window, "gazebo_client_pid": pid}
        time.sleep(.25)
    raise RuntimeError("this episode's Gazebo client window was not found")
