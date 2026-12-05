import json

from common import INDOOR_RESULTS, ROOT, atomic_json
import run_indoor

main_results = INDOOR_RESULTS
run_indoor.OUT = main_results / "camera_qualification"
world = ROOT / "worlds/indoor_round2_probe/mixed_indoor_20000_sofa/scene.json"
entry = json.loads(world.read_text())
entry["course"] = "indoor_round2_probe"
run_indoor.promote_safety(entry)
measured = run_indoor.episode(entry, "swept_camera_validation", "student",
                              main_results / "05_checkpoints/formal/003000/model", gui=True)
atomic_json(run_indoor.OUT / "qualification.json", measured)
if not measured["motion_released"] or not measured.get("predictions"):
    raise SystemExit("continuous video qualification did not reach live model control")
