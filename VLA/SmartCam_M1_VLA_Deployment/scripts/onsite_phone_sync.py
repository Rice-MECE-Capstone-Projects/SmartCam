#!/usr/bin/env python3
"""Synchronize phone and workstation recording around an approved supervised M1 run."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

KIT = Path(__file__).resolve().parents[1]
CHAIR_LAUNCH = KIT / "scripts/launch_physical_chair.py"
CHAIR_OWNER = "/smartcam_m1_chair_motion"
SUPERVISED_VIDEO = "M1_Supervised_SmolVLA_1080p.mp4"
NAMES = {"pid": ("基础 PID 实体运动", "A_B"), "chair": ("Chair Navigation", "D")}
READY_CUE = "【实验准备就绪，请开始手机录像】"
STOP_CUE = "【实验已结束，可以停止手机录像】"
PHONE_CONFIRMATION = "录像已开始"
SITE_CHECKS = {
    "independent_power_cutoff": "独立电机断能和急停尚未验收",
    "loss_of_link_stop": "失联停车尚未在台架上实测",
    "independent_feedback": "独立底盘反馈尚未验收",
    "swept_clearance": "全方向净空和制动空间尚未现场确认",
}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def notice(title, name, run_id, details=None, *, popup=True):
    text = f"{title}\n实验名称：{name}\n实验编号：{run_id}\nUTC：{utc()}"
    if details:
        text += "\n" + "\n".join(details)
    print(text, flush=True)
    if popup and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        subprocess.Popen(
            ["zenity", "--warning" if details else "--info", "--no-markup",
             "--title", title, "--text", text, "--width", "570"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )


def approved_entry(stage, approval):
    raw = stage.get("physical_launch")
    if not raw or not isinstance(raw, str) or not Path(raw).is_absolute():
        return None
    path = Path(raw).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if approval != digest:
        return None
    return {"path": str(path), "sha256": digest}


def confirm_interactively(title, text, button):
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        reply = subprocess.run(
            ["zenity", "--question", "--no-markup", "--title", title, "--text", text,
             "--width", "620", "--ok-label", button, "--cancel-label", "取消"],
        )
        if reply.returncode:
            raise ValueError("现场负责人取消了本轮操作")
    else:
        with open("/dev/tty", "r+") as terminal:
            terminal.write(f"{title}\n{text}\n输入 YES 以{button}：")
            terminal.flush()
            if terminal.readline().strip() != "YES":
                raise ValueError("现场负责人取消了本轮操作")


def approve_supervised_chair():
    launch = {"path": str(CHAIR_LAUNCH), "sha256": hashlib.sha256(CHAIR_LAUNCH.read_bytes()).hexdigest()}
    if approved_entry({"physical_launch": launch["path"]}, launch["sha256"]) != launch:
        raise ValueError("实体启动入口不可执行")
    confirm_interactively(
        "Real-world SmolVLA Motion Demonstration",
        f"启动入口：{CHAIR_LAUNCH}\n"
        "请现场负责人确认操作员已在位，能够立即使用实际有效的独立停车手段，"
        "并已确认本轮车辆周围净空。\n"
        "程序随后检查唯一控制权和实时反馈，启动录像。"
        "手机录像开始确认后才会执行一次最长 250 ms 的受限运动。",
        "确认停车能力，准备录像",
    )
    return dict(mode="interactive", confirmed_utc=utc(), manual_stop_available=True,
                operator_present=True, swept_clearance_confirmed=True, approved_launch=launch)


def interactive_entry(approval):
    if (not isinstance(approval, dict) or approval.get("mode") != "interactive"
            or not approval.get("confirmed_utc")
            or any(approval.get(key) is not True for key in
                   ("manual_stop_available", "operator_present", "swept_clearance_confirmed"))):
        raise ValueError("缺少本轮现场停车能力与操作员交互确认")
    launch = approval.get("approved_launch") or {}
    if (launch.get("path") != str(CHAIR_LAUNCH)
            or approved_entry({"physical_launch": launch.get("path")}, launch.get("sha256")) != launch):
        raise ValueError("现场交互确认后的实体启动入口已更改")
    return launch


def preflight(site, experiment, *, operator_approval=None):
    if operator_approval is not None:
        if experiment != "chair":
            raise ValueError("交互授权入口仅适用于单次 SmolVLA 运动演示")
        launch = interactive_entry(operator_approval)
        blockers, owner = [], CHAIR_OWNER
    else:
        launch, owner, blockers = registered_entry(site, experiment)
    claims_owner = experiment == "chair" and launch and Path(launch["path"]) == CHAIR_LAUNCH

    checkpoint = None
    if operator_approval is None:
        checkpoint = subprocess.run(
            [str(KIT / "scripts/verify_checkpoint.sh"), "--manifest",
             str(KIT / "CHECKPOINT_MANIFEST_FORMAL_3000.json"), "--path-only"],
            capture_output=True, text=True, timeout=20,
        )
        if checkpoint.returncode:
            blockers.append("冻结权重校验失败")
    cmd = [str(KIT / "scripts/audit_motion_ownership.sh")]
    if owner and not claims_owner:
        cmd.extend(("--owner", owner, "--topic", "/controller/cmd_vel"))
    audit = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    graph = json.loads(audit.stdout) if audit.stdout else {}
    if audit.returncode or not graph.get("stable") or graph.get("reasons"):
        blockers.append("实时控制权或 SSH 预检未通过")
    if owner and not claims_owner and graph.get("status") != "MATCH":
        blockers.append("实时 ROS 图尚未确认唯一获准控制节点")

    return {
        "checked_utc": utc(),
        "experiment": experiment,
        "blockers": blockers,
        "graph": graph,
        "graph_stderr": audit.stderr,
        "checkpoint_verified": checkpoint.returncode == 0 if checkpoint else None,
        "checkpoint_stderr": checkpoint.stderr if checkpoint else "",
        "approved_launch": launch,
        "motion_owner": owner,
        "operator_approval": operator_approval,
        "physical_motion": "DISARMED",
    }


def registered_entry(site, experiment):
    if site is None:
        raise ValueError("请使用交互授权，或指定原现场验收目录")
    _, key = NAMES[experiment]
    preparation = read_json(site / "launch-preparation.json")
    stage = preparation.get(key, {})
    accepted = read_json(site / "physical_release.json")
    blockers = [message for gate, message in SITE_CHECKS.items() if accepted.get(gate) != "PASS"]
    owner = accepted.get("motion_owner")
    if not isinstance(owner, str) or not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", owner):
        blockers.append("尚未指定获准的唯一运动控制节点")
        owner = None
    launch = approved_entry(stage, accepted.get("approved_launch_sha256", {}).get(experiment))
    claims_owner = experiment == "chair" and launch and Path(launch["path"]) == CHAIR_LAUNCH
    if launch is None:
        blockers.append("没有经批准的实体启动入口")
    if claims_owner and owner != CHAIR_OWNER:
        blockers.append("获准的控制节点与 Chair 启动入口不匹配")
    if preparation.get("watchdog_ms") != 500:
        blockers.append("无法核验 500 ms watchdog 配置")
    if experiment == "chair":
        if accepted.get("basic_pid") != "PASS":
            blockers.append("基础 PID 实体运动尚未通过")
        if accepted.get("chair_action_constraints") != "PASS":
            blockers.append("Chair 动作约束尚未通过实体放行验收")

    return launch, owner, blockers


def active_recording(recording, expected_id=None, check_sensors=True):
    sync = read_json(recording / "sync.json")
    run_id = sync.get("experiment_id")
    if not run_id or (expected_id is not None and run_id != expected_id):
        raise ValueError("工作站录像编号不匹配")
    if sync.get("actuator_authority") != "DISARMED":
        raise ValueError("工作站预录制没有在 DISARMED 状态启动")
    if (recording / "summary.json").exists():
        raise ValueError("对应的工作站录像已经结束")
    process = subprocess.run(
        ["systemctl", "--user", "show", "smartcam-m1-operator-record.service",
         "--property=MainPID", "--value"],
        capture_output=True, text=True, check=True,
    )
    pid = int(process.stdout.strip())
    if pid <= 0:
        raise ValueError("工作站录像服务未运行")
    try:
        argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        last_frame = (recording / "video_sync.jsonl").stat().st_mtime
    except FileNotFoundError as exc:
        raise ValueError("对应的工作站录像进程或帧日志尚未就绪") from exc
    if os.fsencode(recording.resolve()) not in argv or not 0 <= time.time() - last_frame <= 2:
        raise ValueError("对应的工作站录像尚未输出实时帧")
    if check_sensors:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            observations = recording / "observations.jsonl"
            lines = observations.read_text().splitlines() if observations.is_file() else []
            if lines and lines[-1].endswith("}"):
                sample = json.loads(lines[-1])
                stamps = sample["native_headers_ns"]
                clearance = sample["clearance_m"]
                if not math.isfinite(clearance) or clearance < .60:
                    raise ValueError("当前前向 LiDAR 净空低于 0.60 m 或无有效测量")
                if (len(stamps) == 3 and stamps[1] == stamps[2]
                        and 0 <= time.monotonic_ns() - min(sample["lower_capture_ns"]) < 500_000_000):
                    return run_id
            time.sleep(.05)
        raise ValueError("没有取得满足 500 ms 时效且与 LD19 匹配的实时 RF2O 数据")
    return run_id


def accept_start(session, run_id, phone_reply, authorized_by):
    if session.get("state") != "WAITING_PHONE" or session.get("experiment_id") != run_id:
        raise ValueError("本轮场记尚未就绪，或实验编号不匹配")
    if phone_reply != PHONE_CONFIRMATION or not authorized_by.strip():
        raise ValueError("必须收到「录像已开始」及本轮明确运动授权")
    session.update(state="AUTHORIZED", phone_confirmed_utc=utc(), motion_authorized_by=authorized_by.strip())


def accept_stop(session, result):
    if session.get("state") != "RUNNING" or result.get("experiment_id") != session.get("experiment_id"):
        raise ValueError("停车记录与已授权实验编号不匹配")
    if (result.get("motion_started") is not True or result.get("stop_confirmed") is not True
            or result.get("allow_closed_loop") is not False or result.get("physical_motion") != "DISARMED"):
        raise ValueError("尚未收到本轮真实运动、实测停车和重新 DISARMED 的记录")
    session.update(state="STOP_CONFIRMED", stop_cue_utc=utc())


def run_approved_launch(directory, session, launch):
    if session.get("state") != "AUTHORIZED" or not launch or launch != session.get("approved_launch"):
        raise ValueError("本轮授权与预检核准的实体启动入口不一致")
    path = Path(launch["path"])
    if approved_entry({"physical_launch": str(path)}, launch["sha256"]) != launch:
        raise ValueError("实体启动入口已更改")
    result_file = (directory / "controller-result.json").resolve()
    if result_file.exists():
        raise ValueError("本轮目录已有实体控制记录")
    command = [str(path), "--experiment-id", session["experiment_id"],
               "--recording-dir", session["recording"], "--result-file", str(result_file)]
    session.update(state="RUNNING", launch_requested_utc=utc())
    write_json(directory / "phone-sync.json", session)
    with (directory / "motion-launch.log").open("x") as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
    session["controller_exit_code"] = result.returncode
    write_json(directory / "phone-sync.json", session)
    return read_json(result_file)


def finish_recording(directory, session, result):
    recording = Path(session["recording"])
    write_json(directory / "motion-result.json", result)
    if not (recording / "summary.json").is_file():
        active_recording(recording, session["experiment_id"], check_sensors=False)
        subprocess.run(["systemctl", "--user", "stop", "smartcam-m1-operator-record.service"],
                       check=True, timeout=45)
    until = time.monotonic() + 15
    while not (recording / "video_validation.json").is_file() and time.monotonic() < until:
        process = subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                                  "smartcam-m1-operator-record.service"])
        if process.returncode:
            break
        time.sleep(.2)
    video = result.get("workstation_video", "M1_Disarmed_Real_Sensors_1080p.mp4")
    expected = (video, "english.srt",
                "measurements.csv", "predictions.jsonl", "external_video_sync.csv", "video_validation.json")
    missing = [name for name in expected if not (recording / name).is_file()]
    for key in ("trajectory_csv", "pid_control_csv"):
        path = result.get(key)
        if not path or not Path(path).is_file():
            missing.append(key)
    write_json(directory / "sync-delivery.json", {"recording": str(recording), "missing": missing})
    if missing:
        print("媒体或真实控制数据尚待交付：" + "、".join(missing), flush=True)


def confirm_finished(directory, session, result, name):
    if (session.get("state") == "RUNNING" and result.get("experiment_id") == session.get("experiment_id")
            and result.get("command_sent") is False and result.get("motion_started") is False):
        session.update(state="ABORTED_BEFORE_MOTION", ended_utc=utc(), reason=result.get("reason"))
        write_json(directory / "phone-sync.json", session)
        notice("【本轮启动终止，未发送运动指令，可以停止手机录像】", name, session["experiment_id"])
        finish_recording(directory, session, result)
        return
    accept_stop(session, result)
    write_json(directory / "phone-sync.json", session)
    notice(STOP_CUE, name, session["experiment_id"])
    finish_recording(directory, session, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "ready", "authorize", "finished"))
    parser.add_argument("experiment", choices=NAMES)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--interactive", action="store_true", help="Use onsite confirmation for the single Chair motion demo")
    parser.add_argument("--directory", required=True, type=Path, help="Run-specific synchronization evidence folder")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--experiment-id")
    parser.add_argument("--phone-reply")
    parser.add_argument("--authorized-by")
    parser.add_argument("--motion-result", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    lock = (args.directory / ".phone-sync.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    state_path = args.directory / "phone-sync.json"
    name, _ = NAMES[args.experiment]
    if args.interactive:
        name = "Real-world SmolVLA Motion Demonstration"
    session = read_json(state_path)
    run_id = session.get("experiment_id") or args.directory.name

    try:
        if session and session.get("experiment") != args.experiment:
            raise ValueError("录像同步目录已绑定另一项实验")

        if args.action in ("preflight", "ready", "authorize"):
            approval = None
            if args.interactive:
                if args.action == "preflight":
                    approval = approve_supervised_chair()
                elif args.action == "ready":
                    approval = read_json(args.directory / "sync-preflight.json").get("operator_approval")
                else:
                    approval = session.get("operator_approval")
                interactive_entry(approval)
            checks = preflight(args.site, args.experiment, operator_approval=approval)
            write_json(args.directory / "sync-preflight.json", checks)
            if checks["blockers"]:
                notice("【安全预检未通过，实体运动未启动】", name, run_id, checks["blockers"])
                return 2
            if args.action == "preflight":
                print("安全预检通过，等待工作站预录制。", flush=True)
                return 0
            if args.action == "ready":
                if session or args.recording is None:
                    raise ValueError("需要新的同步目录和已启动的工作站录像")
                run_id = active_recording(args.recording)
                session = dict(experiment=args.experiment, experiment_id=run_id,
                               recording=str(args.recording.resolve()), state="WAITING_PHONE", ready_utc=utc(),
                               approved_launch=checks["approved_launch"], operator_approval=approval)
                write_json(state_path, session)
                notice(READY_CUE, name, run_id, popup=not args.interactive)
                return 0
            if not session:
                raise ValueError("尚未显示本轮录像就绪场记")
            if args.interactive:
                confirm_interactively(
                    READY_CUE,
                    f"实验名称：Real-world SmolVLA Motion Demonstration\n实验编号：{run_id}\nUTC：{utc()}\n"
                    "请开始手机录像。确认手机已在录像且停车操作员已就位后，"
                    "点击下方按钮授权本轮唯一一次、最长 250 ms 的受限运动。",
                    "手机录像已开始，授权单次运动",
                )
                args.experiment_id = run_id
                args.phone_reply = PHONE_CONFIRMATION
                args.authorized_by = "现场负责人交互确认"
            active_recording(Path(session["recording"]), session["experiment_id"])
            accept_start(session, args.experiment_id, args.phone_reply, args.authorized_by or "")
            write_json(state_path, session)
            print(f"{run_id} 手机录像确认和本轮授权已记录。", flush=True)
            result = run_approved_launch(args.directory, session, checks["approved_launch"])
            confirm_finished(args.directory, session, result, name)
            return 0

        if args.motion_result is None:
            raise ValueError("需要本轮真实运动和实测停车记录")
        confirm_finished(args.directory, session, read_json(args.motion_result), name)
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        notice("【录像同步流程未放行】", name, run_id, [str(exc)])
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
