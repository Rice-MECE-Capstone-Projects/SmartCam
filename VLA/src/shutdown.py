"""Stop a run cooperatively and classify it using local child-exit evidence."""
import fcntl
import json
import time

from common import append_event

NO_INSTANCE_STARTED = "NO_INSTANCE_STARTED"
STOP_CONFIRMED = "STOP_CONFIRMED"
STOP_UNVERIFIED = "STOP_UNVERIFIED"


def read_instance(episode):
    try:
        record = json.loads((episode / "instance.json").read_text())
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def instance_state(record):
    if record.get("launch") == "not_started":
        return NO_INSTANCE_STARTED
    children = record.get("child_returncodes")
    groups = record.get("process_groups_gone")
    pid = record.get("gazebo_pid")
    if (record.get("launch") == "spawned" and type(pid) is int and isinstance(children, dict)
            and str(pid) in children and all(type(code) is int for code in children.values())
            and isinstance(groups, dict) and groups.keys() == children.keys()
            and all(gone is True for gone in groups.values())):
        return STOP_CONFIRMED
    return STOP_UNVERIFIED


def episode_directories(run_dir):
    names = ("instance.json", "episode.json", "lease", "watchdog.json", "gazebo.log")
    return sorted({directory for pattern in ("*", "*/*", "failed_attempts/*/*")
                   for directory in run_dir.glob(pattern)
                   if directory.is_dir() and any((directory / name).exists() for name in names)})


def shutdown(run_dir, timeout_s):
    (run_dir / "STOP_PIPELINE").touch()
    requested = set()

    def request_active():
        for episode in episode_directories(run_dir):
            state = instance_state(read_instance(episode))
            if state == STOP_UNVERIFIED or (state == NO_INSTANCE_STARTED and not (episode / "episode.json").exists()):
                (episode / "STOP").touch()
                requested.add(str(episode.relative_to(run_dir)))

    deadline = time.monotonic() + timeout_s
    with (run_dir / ".pipeline.lock").open("a") as lock:
        while True:
            request_active()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                idle = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    idle = False
                    break
                time.sleep(.1)

        instances = {}
        for episode in episode_directories(run_dir):
            record = read_instance(episode)
            instances[str(episode.relative_to(run_dir))] = {
                "status": instance_state(record),
                "gazebo_pid": record.get("gazebo_pid"),
                "child_returncodes": record.get("child_returncodes"),
                "process_groups_gone": record.get("process_groups_gone"),
                "clock_freeze_confirmed": record.get("clock_freeze_confirmed"),
            }
        states = [entry["status"] for entry in instances.values()]
        if not idle or STOP_UNVERIFIED in states:
            status = STOP_UNVERIFIED
        elif STOP_CONFIRMED in states:
            status = STOP_CONFIRMED
        else:
            status = NO_INSTANCE_STARTED
        report = dict(status=status, pipeline_lock_idle=idle, episodes=instances,
                      cooperative_stop_requested=sorted(requested), recorded_monotonic_ns=time.monotonic_ns())
        append_event(run_dir / "shutdown_history.jsonl", report)
        return report
