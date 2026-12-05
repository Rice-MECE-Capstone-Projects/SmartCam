"""Generate offline geometry, a conservative footprint grid, and disjoint layout manifests."""
import argparse
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from common import CFG, NS, DRIVE, ROOT, ROBOT, atomic_json, canonical, digest, wrap

REUSE = ROOT / "models/m1_lab.urdf"
LEVELS = {"easy": (4, 6), "medium": (8, 12), "hard": (15, 20)}
WALLS = {"east": (1, 0), "north": (0, 1), "west": (-1, 0), "south": (0, -1)}
PALETTE = [(0.12, 0.45, 0.58), (0.60, 0.24, 0.12), (0.26, 0.48, 0.22), (0.43, 0.23, 0.52)]
FLOOR = (.59, .55, .47)
STEP = CFG["grid_m"]
HALF = CFG["room_half_extent_m"]
CLEARANCE = CFG["footprint_radius_m"] + CFG["planning_margin_m"]


def box(name, x, y, z, sx, sy, sz, color, shape="box"):
    return dict(name=name, xyz=[round(v, 5) for v in (x, y, z)],
                size=[round(v, 5) for v in (sx, sy, sz)], color=color, shape=shape)


def distance_to_piece(point, piece):
    x, y = piece["xyz"][:2]
    w, h = piece["size"][:2]
    dx, dy = abs(point[0] - x), abs(point[1] - y)
    if piece["shape"] == "cylinder":
        return max(0., math.hypot(dx, dy) - w / 2)
    return math.hypot(max(0., dx - w / 2), max(0., dy - h / 2))


class Grid:
    def __init__(self, pieces):
        self.pieces = [p for p in pieces if p["xyz"][2] - p["size"][2] / 2 < .17
                       and p["xyz"][2] + p["size"][2] / 2 > .002]
        self.bound = round(HALF / STEP)
        self.blocked = {(i, j) for i in range(-self.bound, self.bound + 1)
                        for j in range(-self.bound, self.bound + 1) if not self.clear(self.xy((i, j)))}

    @staticmethod
    def xy(cell):
        return tuple(v * STEP for v in cell)

    @staticmethod
    def cell(point):
        return tuple(round(v / STEP) for v in point)

    def clear(self, point):
        return (max(map(abs, point)) <= HALF - CFG["footprint_radius_m"]
                and all(distance_to_piece(point, p) >= CLEARANCE for p in self.pieces))

    def segment(self, a, b):
        n = max(1, math.ceil(math.dist(a, b) / (STEP / 3)))
        return all(self.clear(tuple(x + (y - x) * k / n for x, y in zip(a, b))) for k in range(n + 1))

    def path(self, start, goal):
        a, b = self.cell(start), self.cell(goal)
        if not self.segment(start, self.xy(a)) or not self.segment(self.xy(b), goal):
            raise ValueError("spawn_or_goal_clearance")
        frontier = [(0., a)]
        previous, cost = {a: None}, {a: 0.}
        while frontier:
            score, node = heapq.heappop(frontier)
            if node == b:
                break
            if score > cost[node] + math.dist(node, b) + 1e-8:
                continue
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                other = node[0] + di, node[1] + dj
                new_cost = cost[node] + math.hypot(di, dj)
                if other in self.blocked or new_cost >= cost.get(other, math.inf):
                    continue
                if di and dj and ((other[0], node[1]) in self.blocked or (node[0], other[1]) in self.blocked):
                    continue
                if not self.segment(self.xy(node), self.xy(other)):
                    continue
                previous[other], cost[other] = node, new_cost
                heapq.heappush(frontier, (new_cost + math.dist(other, b), other))
        if b not in previous:
            raise ValueError("no_inflated_path")
        path = [goal, self.xy(b)]
        node = b
        while previous[node] is not None:
            node = previous[node]
            path.append(self.xy(node))
        points = [start, *reversed(path)]
        simplified, i = [start], 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self.segment(points[i], points[j]):
                j -= 1
            simplified.append(points[j])
            i = j
        return simplified


def furniture(kind, prefix, x, y, r, accent):
    def part(name, dx, dy, z, w, d, h, color, shape="box"):
        return box(f"{prefix}_{name}", x + dx, y + dy, z, w, d, h, color, shape)

    wood, steel = (.55, .37, .20), (.34, .36, .39)
    if kind == "table":
        return [part("top", 0, 0, .62, .65, .51, .05, wood)] + [
            part(f"leg_{i}", dx, dy, .30, .055, .055, .6, steel)
            for i, (dx, dy) in enumerate(((-.28, -.205), (-.28, .205), (.28, -.205), (.28, .205)))]
    if kind == "chair":
        return [part("seat", 0, 0, .33, .37, .36, .06, accent),
                part("back", -.16, 0, .49, .045, .36, .27, wood)] + [
            part(f"leg_{i}", dx, dy, .15, .045, .045, .30, steel)
            for i, (dx, dy) in enumerate(((-.14, -.13), (-.14, .13), (.14, -.13), (.14, .13)))]
    if kind == "bin":
        return [part("body", 0, 0, .225, .36, .36, .45, steel, "cylinder")]
    if kind == "cabinet":
        return [part("body", 0, 0, .44, .43, .54, .88, accent),
                part("handle", -.226, 0, .48, .025, .1, .035, steel)]
    if kind == "tote":
        return [part("body", 0, 0, .16, .46, .37, .32, accent),
                part("lid", 0, 0, .33, .48, .39, .02, steel)]
    w, h = r.uniform(.34, .58), r.uniform(.29, .47)
    return [part("body", 0, 0, h / 2, w, w * .92, h, wood)]


def make_scene(seed, level, wall=None, offset=None, spawn=None, blocked=False):
    r = random.Random(seed)
    wall = wall or ("east" if level == "easy" and seed < 100 else r.choice(list(WALLS)))
    nx, ny = WALLS[wall]
    tx, ty = -ny, nx
    yaw = math.atan2(ny, nx)
    offset = r.uniform(-1.05, 1.05) if offset is None else offset
    if not -1.45 <= offset <= 1.45:
        raise ValueError("door_offset")
    width = CFG["door_clear_width_m"]
    height = CFG["door_clear_height_m"]
    accent = r.choice(PALETTE)
    wall_color = (.8, .80, .72)
    def xy(u, v):
        return nx * u + tx * v, ny * u + ty * v

    def p(name, u, v, z, du, dv, dz, color):
        x, y = xy(u, v)
        return box(name, x, y, z, abs(nx) * du + abs(tx) * dv,
                   abs(ny) * du + abs(ty) * dv, dz, color)

    center = xy(HALF, offset)
    goal = xy(HALF - CFG["stop_offset_m"], offset)
    pregoal = xy(HALF - 1.12, offset)
    if spawn is None:
        start = xy(r.uniform(-2.45, -1.75), offset + r.uniform(-.72, .72))
        bearing = math.atan2(center[1] - start[1], center[0] - start[0])
        heading = bearing + (r.choice([-1, 1]) * r.uniform(.85, 2.95) if level == "hard" else r.uniform(-.20, .20))
        spawn = [*start, wrap(heading)]
    start = tuple(spawn[:2])
    variant = ["straight", "left", "right"][seed % 3] if level == "easy" else "varied"
    pieces = [box("floor", 0, 0, -.05, 6.28, 6.28, .10, FLOOR),
              p("lobby_floor", 4.0, offset, -.05, 1.90, 2.05, .10, FLOOR),
              p("closed_back", 4.91, offset, 1.15, .12, 2.10, 2.30, wall_color)]
    for sign in [-1, 1]:
        pieces += [p(f"lobby_side_{sign}", 4.0, offset + sign * .99, 1.15, 1.94, .12, 2.30, wall_color),
                   p(f"side_wall_{sign}", 0, sign * 3.06, 1.15, 6.24, .12, 2.30, wall_color)]
    pieces.append(p("rear_wall", -3.06, 0, 1.15, .12, 6., 2.3, wall_color))
    # Wall segments and frame start exactly outside the clear width.
    for sign in [-1, 1]:
        edge = offset + sign * (width / 2 + .055)
        end = sign * 3.
        pieces += [p(f"front_wall_{sign}", 3.06, (edge + end) / 2, 1.15, .12, abs(end - edge), 2.30, wall_color),
                   p(f"jamb_{sign}", 3.06, offset + sign * (width / 2 + .0275), height / 2,
                     .15, .055, height, accent)]
    pieces += [p("header", 3.06, offset, height + .15, .14, width + .11, .30, accent),
               p("open_door_panel", 3.68, offset - width / 2 - .032, .98, 1.18, .045, 1.96, accent)]
    if blocked:
        pieces.append(p("blocked_door", 2.46, offset, .45, .65, 1.1, .90, wall_color))
    kinds = ("box", "cabinet", "tote", "bin", "table", "chair")
    count = r.randint(*LEVELS[level])
    centers = []
    if variant in ("left", "right"):
        flip = 1 if variant == "left" else -1
        middle = tuple(.54 * s + .46 * g - flip * .25 * t for s, g, t in zip(start, goal, (tx, ty)))
        centers.append(middle)
        pieces += furniture("tote", "course_0", *middle, r, accent)
    for i in range(len(centers), count):
        for _ in range(70):
            x, y = r.uniform(-2.56, 2.55), r.uniform(-2.56, 2.55)
            if (min(math.dist((x, y), q) for q in (start, goal, pregoal, center)) < .80
                    or any(math.dist((x, y), q) < .76 for q in centers)):
                continue
            if variant == "straight":
                samples = [tuple(s + (g - s) * f / 20 for s, g in zip(start, goal)) for f in range(21)]
                if min(math.dist((x, y), q) for q in samples) < .73:
                    continue
            if level != "hard":
                samples = [tuple(s + (g - s) * f / 20 for s, g in zip(start, center)) for f in range(21)]
                if min(math.dist((x, y), q) for q in samples) < .37:
                    continue
            centers.append((x, y))
            pieces += furniture(kinds[i % len(kinds)], f"clutter_{i}", x, y, r, accent if i % 4 == 1 else r.choice(PALETTE))
            break
        else:
            raise ValueError("clutter_placement_exhausted")
    grid = Grid(pieces)
    path = []
    if not blocked:
        if not grid.segment(pregoal, goal):
            raise ValueError("blocked_stop_approach")
        path = grid.path(start, pregoal) + [goal]
        meters = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        if meters > 8.2:
            raise ValueError("teacher_time_budget")
    elif grid.clear(goal):
        raise ValueError("special_case_stop_is_clear")
    geometry = sorted([[p["shape"], p["xyz"], p["size"]] for p in pieces], key=canonical)
    return dict(seed=seed, difficulty=level, variant=variant, spawn=spawn, pieces=pieces,
                door=dict(center=center, normal=(nx, ny), yaw=yaw, width=width, height=height, color=accent,
                          wall=wall, offset=offset),
                stop=goal, planner_waypoints=path, clutter_count=count, reachable=not blocked,
                light=round(r.uniform(.82, 1.0), 3),
                geometry_sha256=hashlib.sha256(canonical(geometry)).hexdigest(),
                layout_family=f"{level}-{seed}", occupancy=dict(resolution=STEP, origin=[0., 0.], bound=grid.bound,
                                                                 blocked=sorted(grid.blocked)))


def field(parent, name, value):
    tag = ET.SubElement(parent, name)
    tag.text = str(value)
    return tag


def values(seq):
    return " ".join(str(v) for v in seq)


def world_xml(scene):
    sdf = ET.Element("sdf", version="1.6")
    world = ET.SubElement(sdf, "world", name="door_nav_room")
    if scene.get("recording_view"):
        gui = ET.SubElement(world, "gui")
        camera = ET.SubElement(gui, "camera", name="user_camera")
        field(camera, "pose", "-2.6 0 6.2 0 1.17 0")
        field(camera, "view_controller", "orbit")
    setup = ET.SubElement(world, "scene")
    field(setup, "ambient", ".50 .50 .50 1")
    field(setup, "shadows", "false")
    light = ET.SubElement(world, "light", name="room_light", type="directional")
    field(light, "direction", ".24 .12 -1")
    field(light, "diffuse", values([scene["light"]] * 3 + [1.]))
    field(light, "specular", ".04 .04 .04 1")
    cfg = ET.SubElement(world, "physics", type="ode", name="door_nav_ode")
    field(cfg, "max_step_size", ".001")
    field(cfg, "real_time_update_rate", 1000)
    solver = ET.SubElement(ET.SubElement(cfg, "ode"), "solver")
    field(solver, "type", "quick")
    field(solver, "iters", 500)
    field(solver, "sor", "1.3")
    for part in scene["pieces"]:
        model = ET.SubElement(world, "model", name=part["name"])
        field(model, "static", "true")
        field(model, "pose", values([*part["xyz"], 0, 0, 0]))
        link = ET.SubElement(model, "link", name="body")
        for kind in ("collision", "visual"):
            element = ET.SubElement(link, kind, name=kind)
            geom = ET.SubElement(ET.SubElement(element, "geometry"), part["shape"])
            if part["shape"] == "box":
                field(geom, "size", values(part["size"]))
            else:
                field(geom, "radius", part["size"][0] / 2)
                field(geom, "length", part["size"][2])
            if kind == "visual":
                material = ET.SubElement(element, "material")
                field(material, "ambient", values([*part["color"], 1]))
                field(material, "diffuse", values([*part["color"], 1]))
    ET.SubElement(world, "plugin", name="door_nav_audit", filename="libdoor_nav_audit.so")
    ET.indent(sdf)
    return ET.tostring(sdf, encoding="unicode") + "\n"


def robot_xml(wheel_traction_scale=1.0):
    if not .85 <= wheel_traction_scale <= 1.15:
        raise ValueError("wheel traction perturbation outside the simulation stress envelope")
    tree = ET.parse(REUSE)
    robot = tree.getroot()
    mesh_dir = os.environ.get("SMARTCAM_M1_MESH_DIR")
    if mesh_dir:
        for tag in robot.findall(".//mesh"):
            name = Path(tag.get("filename")).name
            tag.set("filename", (Path(mesh_dir).expanduser().resolve() / name).as_uri())
    if wheel_traction_scale != 1.0:
        contacts = [entry.find(name) for entry in robot.findall("gazebo")
                    if entry.get("reference", "").startswith("wheel_") for name in ("mu1", "mu2")]
        if len(contacts) != 8 or any(tag is None for tag in contacts):
            raise ValueError("expected four simulated wheel contact pairs")
        for tag in contacts:
            tag.text = str(float(tag.text) * wheel_traction_scale)
    robot.set("name", ROBOT)
    for plugin in robot.findall(".//plugin"):
        plugin.find("ros/namespace").text = NS
    drive = robot.find(".//plugin[@name='mentorpi_diff_drive']")
    drive.set("name", "door_nav_drive")
    mappings = drive.findall("ros/remapping")
    mappings[0].text = f"cmd_vel:={DRIVE}"
    mappings[1].text = f"odom:={NS}/odom"
    field(drive, "odometry_source", 1)
    drive.remove(drive.find("command_timeout"))
    laser = robot.find(".//plugin[@name='gazebo_ros_laser']")
    laser.find("ros/remapping").text = f"~/out:={NS}/scan"
    robot.find(".//sensor[@name='lidar_sensor']/visualize").text = "false"
    cam = robot.find(".//plugin[@name='smartcam_m1_rgb_plugin']")
    cam.find("camera_name").text = "front"
    cam.find("frame_name").text = "depth_cam_optical"
    ET.SubElement(robot, "link", name="depth_cam_optical")
    mount = ET.SubElement(robot, "joint", name="camera_optical_frame", type="fixed")
    ET.SubElement(mount, "parent", link="depth_cam")
    ET.SubElement(mount, "child", link="depth_cam_optical")
    ET.SubElement(mount, "origin", xyz="0 0 0", rpy="-1.5707963267948966 0 -1.5707963267948966")
    for remap in cam.findall("ros/remapping"):
        source = remap.text.split(":=")[0]
        remap.text = f"front/{source}:={NS}/front/{source}"
    rgb = robot.find(".//sensor[@name='smartcam_m1_rgb']")
    rgb.find("camera/image/width").text = "320"
    rgb.find("camera/image/height").text = "240"
    rgb.find("update_rate").text = "16"
    if wheel_traction_scale != 1.0:
        reference = json.loads((ROOT / "configs/transfer_sensor_reference.json").read_text())
        fx, cx, width = (reference[key] for key in ("fx_px", "cx_px", "width_px"))
        field_of_view = math.atan(cx / fx) + math.atan((width - cx) / fx)
        rgb.find("camera/horizontal_fov").text = str(field_of_view)
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode") + "\n"


def write_scene(directory, scene):
    directory.mkdir(parents=True, exist_ok=False)
    world = directory / "room.world"
    world.write_text(world_xml(scene))
    scene["source_sha256"] = {"generator": digest(__file__), "config": digest(ROOT / "configs/experiment.json"),
                              "source_urdf": digest(REUSE), "world": digest(world)}
    atomic_json(directory / "scene.json", scene)


def generate(directory, train=180, validation=20, test_per_level=20):
    manifest, rejected = [], []
    directory.mkdir(parents=True, exist_ok=False)
    specs = [("demo", "easy", 1, 0), ("pilot", "easy", 8, 20), ("pilot", "medium", 8, 200), ("pilot", "hard", 4, 400)]
    specs += [("train", "easy", train * 2 // 3, 1000), ("train", "medium", train - train * 2 // 3, 3000)]
    specs += [("validation", "easy", validation // 2, 5000),
              ("validation", "medium", validation - validation // 2, 6000)]
    specs += [("test", level, test_per_level, 10000 + index * 1000) for index, level in enumerate(LEVELS)]
    specs += [("special", "easy", 3, 15000)]
    hashes = set()
    for split, level, n, seed in specs:
        accepted = 0
        while accepted < n:
            try:
                scene = make_scene(seed, level, blocked=split == "special")
                if scene["geometry_sha256"] in hashes:
                    raise ValueError("duplicate_geometry")
            except ValueError as exc:
                rejected.append(dict(seed=seed, split=split, difficulty=level, reason=str(exc)))
            else:
                name = f"{split}_{level}_{seed}"
                write_scene(directory / name, scene)
                hashes.add(scene["geometry_sha256"])
                manifest.append(dict(scene=name, split=split, difficulty=level, seed=seed, variant=scene["variant"],
                                     layout_family=scene["layout_family"], geometry_sha256=scene["geometry_sha256"]))
                accepted += 1
            seed += 1
            if seed % 1000 == 0 and accepted < n:
                raise ValueError("seed allocation exhausted")
    atomic_json(directory / "manifest.json", manifest)
    atomic_json(directory / "rejected.json", rejected)
    (ROOT / "models/door_nav_m1.urdf").write_text(robot_xml())
    return manifest


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train", type=int, default=180)
    parser.add_argument("--validation", type=int, default=20)
    parser.add_argument("--test-per-level", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--difficulty", choices=LEVELS, default="easy")
    parser.add_argument("--wall", choices=WALLS)
    parser.add_argument("--offset", type=float)
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW"))
    args = parser.parse_args()
    if args.seed is None:
        generate(args.directory, args.train, args.validation, args.test_per_level)
    else:
        write_scene(args.directory, make_scene(args.seed, args.difficulty, args.wall, args.offset, args.spawn))
