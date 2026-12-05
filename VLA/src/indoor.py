"""Generate split-disjoint, paired-language rooms from original primitive geometry."""
import hashlib
import math
import random

from common import CFG, ROOT, atomic_json, canonical, wrap
from world import Grid, box, distance_to_piece, furniture, write_scene


NAMES = ("chair", "table", "sofa", "trash bin")
TRAIN = ("Move to the {}.", "Go to the {}.", "Approach the {}.")
VALIDATION = ("Head for the {}.",)
TEST = ("Navigate to the {}.", "Stop in front of the {}.")
ROOMS = ("living_room", "office", "mixed_indoor")


def category_pieces(name, prefix, x, y, rng, color):
    if name == "sofa":
        return [
            box(prefix + "_base", x, y, .16, .61, .80, .32, color),
            box(prefix + "_back", x + .25, y, .39, .11, .80, .27, color),
            *[box(prefix + f"_arm_{i}", x, y + side * .365, .36, .58, .09, .16, color)
              for i, side in enumerate((-1, 1))],
        ]
    parts = furniture("bin" if name == "trash bin" else name, prefix, x, y, rng, color)
    if name == "trash bin":
        parts[0]["color"] = color
        parts.append(box(prefix + "_rim", x, y, .445, .39, .39, .04, (.14, .16, .18), "cylinder"))
    elif name == "table":
        parts[0]["color"] = color
    return parts


def make_layout(seed, split):
    rng = random.Random(seed)
    kind = ROOMS[seed % len(ROOMS)]
    walls = [(0, -3, 6, .10), (0, 3, 6, .10), (-3, 0, .10, 6), (3, 0, .10, 6)]
    pieces = [box("floor", 0, 0, -.075, 6, 6, .15, (.55, .51, .44))]
    walls_color = ((.72, .65, .52), (.54, .65, .70), (.64, .69, .58))[seed % 3]
    pieces.extend(box(f"wall_{i}", x, y, .9, sx, sy, 1.8, walls_color)
                  for i, (x, y, sx, sy) in enumerate(walls))
    if kind == "living_room":
        pieces.extend(furniture("cabinet", "distractor", .8, -2.35, rng, (.42, .33, .23)))
    elif kind == "office":
        pieces.extend(furniture("table", "distractor", .8, 2.25, rng, (.43, .38, .32)))
    else:
        pieces.extend(furniture("tote", "distractor", .90, -2.40, rng, (.38, .39, .45)))

    spawn = [-1.38 + rng.uniform(-.13, .13), rng.uniform(-.12, .12), rng.uniform(-.22, .22)]
    order = list(NAMES)
    rng.shuffle(order)
    targets = {}
    for slot, name in enumerate(order):
        x = rng.uniform(-.04, .26) + (.28 if slot in (1, 2) else 0)
        y = (slot - 1.5) * 1.23 + rng.uniform(-.13, .13)
        color = tuple(rng.uniform(.2, .72) for _ in range(3))
        body = category_pieces(name, f"object_{slot}", x, y, rng, color)
        pieces.extend(body)
        targets[name] = {"center": [x, y], "parts": body}
    grid = Grid(pieces)
    layout = f"{kind}_{seed}"
    geometry = hashlib.sha256(canonical({"spawn": spawn, "pieces": pieces})).hexdigest()
    light = rng.uniform(.55, .86)
    for name in NAMES:
        target = targets[name]
        x, y = target["center"]
        bearing = math.atan2(y - spawn[1], x - spawn[0])
        face = (math.cos(bearing), math.sin(bearing))
        # Horizontal collision surface clearance from the measured robot footprint.
        offset = .45
        stop = [x - offset * face[0], y - offset * face[1]]
        while min(distance_to_piece(stop, part) for part in target["parts"]) < .45 + CFG["footprint_radius_m"]:
            offset += .01
            stop = [x - offset * face[0], y - offset * face[1]]
        phrases = {"train": TRAIN, "validation": VALIDATION, "test": TEST}[split]
        task = (TRAIN[0] if split == "test" and seed == 30000
                else phrases[seed % len(phrases)]).format(name)
        yield dict(scene=f"{layout}_{name.replace(' ', '_')}", layout_family=layout,
                   seed=seed, geometry_sha256=geometry, split=split, light=light,
                   pieces=pieces, spawn=spawn, difficulty="indoor", reachable=True,
                   stop=stop, planner_waypoints=grid.path(spawn[:2], stop),
                   door={"yaw": bearing}, task=task, target_category=name, targets=targets)


def distances(scene, truth):
    point = (truth["x"], truth["y"])
    observed = {
        name: min(distance_to_piece(point, part) for part in item["parts"]) - CFG["footprint_radius_m"]
        for name, item in scene["targets"].items()
    }
    bearings = {name: math.atan2(item["center"][1] - point[1], item["center"][0] - point[0])
                for name, item in scene["targets"].items()}
    # Select the closest collision surface within the robot's forward heading cone.
    # An adjacent object outside that cone is an obstacle, not the approached target.
    facing = [name for name, bearing in bearings.items()
              if abs(wrap(truth["yaw"] - bearing)) <= math.radians(CFG["yaw_tolerance_deg"])
              and (scene.get("target_present", True) or name != scene["target_category"])]
    name = scene["target_category"]
    return observed[name], bearings[name], min(facing, key=observed.get, default=None)


def generate(directory):
    manifest = []
    for split, seeds in (("train", range(10000, 10032)), ("validation", range(20000, 20004)),
                         ("test", range(30000, 30010))):
        for seed in seeds:
            for scene in make_layout(seed, split):
                name = scene["scene"]
                write_scene(directory / name, scene)
                manifest.append({key: scene[key] for key in
                                 ("scene", "split", "seed", "layout_family", "geometry_sha256",
                                  "difficulty", "reachable", "target_category", "task", "source_sha256")})
    atomic_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    generate(ROOT / "worlds" / "indoor")
