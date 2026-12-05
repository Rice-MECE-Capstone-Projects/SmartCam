"""Make recording copies whose only SDF difference is the viewer camera pose."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from common import ROOT
from world import write_scene


def main():
    worlds = ROOT / "worlds"
    primary = worlds / "indoor"
    entries = json.loads((primary / "manifest.json").read_text())
    for entry in entries:
        if (entry["seed"] in (30000, 30001)
                or entry["seed"] == 20000 and entry["target_category"] == "chair"):
            name = entry["scene"]
            old = primary / name
            scene = json.loads((old / "scene.json").read_text())
            scene["recording_view"] = True
            destination = worlds / "indoor_video_view" / name
            write_scene(destination, scene)
            original, copy = (ET.parse(p / "room.world").getroot() for p in (old, destination))
            world = copy.find("world")
            world.remove(world.find("gui"))
            ET.indent(copy)
            if ET.tostring(original) != ET.tostring(copy):
                raise RuntimeError(f"unexpected motion-world difference for {name}")


if __name__ == "__main__":
    main()
