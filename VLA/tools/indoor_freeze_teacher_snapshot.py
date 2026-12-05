"""Freeze completed audited teacher episodes without changing collection state."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from dataset import audit_teacher


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir()
    source = INDOOR_RESULTS / "teacher_recovery"
    course = ROOT / "worlds" / "indoor_recovery"
    audited = audit_teacher(course, source, output / "source_audit.json")
    episodes = output / "episodes"
    episodes.mkdir()
    manifest = []
    for row in audited["episodes"]:
        if row["status"] != "PASS" or row["split"] not in ("train", "validation"):
            continue
        name = row["scene"]
        origin = (source / name).resolve(strict=True)
        (episodes / name).symlink_to(origin, target_is_directory=True)
        manifest.append(dict(scene=name, split=row["split"], frames=row["frames"],
                             episode_sha256=digest(origin / "episode.json"),
                             decisions_sha256=digest(origin / "decisions.jsonl"), source=str(origin)))
    atomic_json(output / "manifest.json", dict(scope="validation-only recovery development", episodes=manifest))
    print(audited["counts"], audited["frames"])


if __name__ == "__main__":
    main()
