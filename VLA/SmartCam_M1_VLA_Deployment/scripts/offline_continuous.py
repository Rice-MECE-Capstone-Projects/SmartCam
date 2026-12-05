"""20 s wall-clock replay of recorded M1 inputs through CUDA and continuous PID.

No ROS publisher exists here. RF2O remains recorded motion, never simulated as
the response to the newly computed commands. All outputs are OFFLINE_VALIDATION.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Queue, Empty
import select
import shutil
import signal
import statistics
import subprocess
import sys
from threading import Thread
import time

import cv2

KIT = Path(__file__).resolve().parents[1]
PROJECT = KIT.parent
sys.path[:0] = [str(KIT), str(KIT / 'deployment')]
from continuous_control import ContinuousControl
from low_level.state_estimator import State
from monitor import monitor
from record_readonly_m1 import ISOLATE, video_writer, close_child, model_responses
from task_registry import resolve_task


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def save_csv(path, records):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('door', 'chair'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--start-index', type=int, default=1, help='Skip the recorded sensor startup gap; keep original timestamps')
    parser.add_argument('--inject', choices=('model_exit','model_timeout','abort','recording_failure'),
                        help='Offline-only fault injection; never a robot operation')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 20:
        parser.error('offline acceptance duration must be in [1,20] seconds')
    if shutil.disk_usage(PROJECT).free < 20 * 1024**3:
        raise RuntimeError('disk_space_below_20_GiB')
    task = resolve_task(args.task)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = args.source.resolve()
    observations = rows(source / 'observations.jsonl')[args.start_index:]
    feedback = rows(source / 'rf2o.jsonl')
    scans = rows(source / 'lidar.jsonl')
    scan_stamps = {r['stamp_ns'] for r in scans}
    feedback = [r for r in feedback if r['stamp_ns'] in scan_stamps]
    assert feedback, 'independent native RF2O/scan pairs required'
    assert (observations[-1]['sent_mono_ns'] - observations[0]['sent_mono_ns']) / 1e9 >= args.seconds
    control = ContinuousControl()
    model = video = None
    interrupted = False
    def stopping(*_):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGINT, stopping)
    signal.signal(signal.SIGTERM, stopping)
    responses, ticks, requests = [], [], []
    reason = 'startup_failure'
    health = {}
    begin = None
    started_utc = datetime.now(timezone.utc).isoformat()
    raw_log = (root / 'predictions.jsonl').open('w')
    log = (root / 'model.log').open('w')
    try:
        model = subprocess.Popen([str(ISOLATE), str(PROJECT / 'scripts/model-env'),
            str(KIT / 'deployment/recording_model.py'), str(task['checkpoint']), str(source), args.task],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        assert select.select([model.stdout], [], [], 60)[0], 'GPU warmup timeout'
        health = json.loads(model.stdout.readline())
        assert health['ready'] and health['task'] == task['instruction']
        write_json(root / 'model_health.json', health)
        replies = Queue()
        Thread(target=model_responses, args=(model.stdout, replies), daemon=True).start()
        video = video_writer(root / 'monitor_source.mp4')
        begin = time.monotonic_ns()
        origin = observations[0]['sent_mono_ns']
        offset = begin - origin
        index = last_submitted = 0
        feedback_index = scan_index = 0
        busy = None
        latest = {}
        next_frame = begin
        next_tick = begin
        injected = False
        while time.monotonic_ns() - begin < args.seconds * 1e9 and not interrupted:
            now = time.monotonic_ns()
            if args.inject and not injected and now - begin >= 1_000_000_000:
                injected = True
                if args.inject == 'model_exit':
                    model.kill()
                elif args.inject == 'model_timeout':
                    model.send_signal(signal.SIGSTOP)
                elif args.inject == 'recording_failure':
                    video.terminate()
                else:
                    os.kill(os.getpid(), signal.SIGTERM)
            while index + 1 < len(observations) and observations[index+1]['sent_mono_ns'] + offset <= now:
                index += 1
            native = observations[index]
            row = dict(native, sent_mono_ns=native['sent_mono_ns'] + offset,
                       lower_capture_ns=[s+offset for s in native['lower_capture_ns']])
            # Control feedback is the independently replayed full-rate stream,
            # rather than the older sample that happened to accompany inference.
            while feedback_index + 1 < len(feedback) and feedback[feedback_index+1]['received_mono_ns'] + offset <= now:
                feedback_index += 1
            while scan_index + 1 < len(scans) and scans[scan_index+1]['received_mono_ns'] + offset <= now:
                scan_index += 1
            measured = feedback[feedback_index]
            clock_translation = row['lower_capture_ns'][1] - row['native_headers_ns'][1]
            feedback_stamp = measured['stamp_ns'] + clock_translation
            # No replayed sample may arrive from the future.
            assert measured['received_mono_ns'] + offset <= now
            state = State(feedback_stamp, measured['pose_m_rad'], measured['body_velocity_si'], 'rf2o_only')
            clearance = scans[scan_index]['clearance_m']
            try:
                response = replies.get_nowait()
                if response is None:
                    raise RuntimeError('model_process_exited')
                assert busy is not None and response['seq'] == busy['seq']
                responses.append(response)
                raw_log.write(json.dumps(response) + '\n'); raw_log.flush()
                candidate = response['verdict'].get('candidate')
                if candidate:
                    control.accept(candidate, state, clearance, now)
                else:
                    control.stop(response['verdict'].get('reason', 'candidate_rejected'), latch=False)
                latest, busy = response, None
            except Empty:
                pass
            if busy is not None and now - busy['sent_mono_ns'] > 500_000_000:
                raise RuntimeError('model_inference_timeout')
            if busy is None and row['seq'] > last_submitted:
                model.stdin.write(json.dumps(row) + '\n'); model.stdin.flush()
                requests.append(row)
                busy, last_submitted = row, row['seq']
            output = control.tick(state, now, model_alive=model.poll() is None,
                recording=video.poll() is None, clearance=clearance, rgb_stamp=row['lower_capture_ns'][0],
                scan_stamp=scans[scan_index]['stamp_ns'] + clock_translation)
            t = (now-begin)/1e9
            prediction = (latest.get('inference') or {}).get('action', [None,None])
            goal = control.pid.goal or (None,None,None)
            tick = dict(time_s=t, observation_seq=row['seq'], prediction_seq=latest.get('seq'),
                capture_mono_ns=min(row['lower_capture_ns']), original_rgb_stamp_ns=row['native_headers_ns'][0],
                rf2o_stamp_ns=measured['stamp_ns'], scan_stamp_ns=measured['stamp_ns'],
                vla_vx=prediction[0], vla_omega=prediction[1], ref_x=goal[0], ref_y=goal[1], ref_yaw=goal[2],
                pid_vx=output[0], pid_vy=output[1], pid_omega=output[2],
                published_vx=0., published_vy=0., published_omega=0., dispatch='OFFLINE_INHIBITED_NO_PUBLISHER',
                measured_x=state.pose[0], measured_y=state.pose[1], measured_yaw=state.pose[2],
                measured_vx=state.velocity[0], measured_vy=state.velocity[1], measured_omega=state.velocity[2],
                observation_age_ms=(now-min(row['lower_capture_ns']))/1e6, control_status=control.reason)
            ticks.append(tick)
            if now >= next_frame:
                rgb = cv2.cvtColor(cv2.imread(str(source / row['image'])), cv2.COLOR_BGR2RGB)
                diag = latest.get('inference') or {}
                frame = monitor(rgb, dict(mode='Recorded Replay', instruction=task['instruction'],
                    model=f"{args.task.title()} {task['steps']} steps", predicted=diag.get('action'), applied=[0.,0.],
                    pid_reference=control.pid.goal, pid_output=output, measured_pose=state.pose,
                    latency_ms=diag.get('inference_ms'), age_ms=tick['observation_age_ms'],
                    clearance_m=clearance, rf2o='Recorded independent scan matching',
                    imu='Recorded gyro; no calibrated heading', safety=control.reason,
                    connection='OFFLINE / NO HARDWARE CONNECTION', elapsed=t, recording='REC',
                    sync_marker=f'OFFLINE VALIDATION | {root.name}'))
                video.stdin.write(frame.tobytes())
                next_frame += 125_000_000
            next_tick += 50_000_000
            time.sleep(max(0., (next_tick-time.monotonic_ns())/1e9))
        reason = 'operator_abort' if interrupted else 'duration_complete'
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'
        raise
    finally:
        control_end = time.monotonic_ns()
        fault_before_shutdown = control.fault
        control.stop(reason)
        if model and model.stdin:
            try:
                model.stdin.close()
            except BrokenPipeError:
                pass
        if model and args.inject == 'model_timeout' and model.poll() is None:
            model.send_signal(signal.SIGCONT)
        close_child(model, graceful=True)
        if video and video.stdin:
            try:
                video.stdin.close()
            except BrokenPipeError:
                pass
        close_child(video, graceful=True)
        log.close(); raw_log.close()
        if ticks:
            ticks.append(dict(ticks[-1], time_s=(control_end-begin)/1e9,
                pid_vx=0., pid_vy=0., pid_omega=0., control_status=reason))
            save_csv(root / 'control_trace.csv', ticks)
            write_json(root / 'observations_manifest.json', dict(source=str(source), used_sequences=[r['seq'] for r in requests]))
        lat = [r['inference']['inference_ms'] for r in responses if r.get('inference')]
        write_json(root / 'experiment_summary.json', dict(experiment_id=root.name, task=args.task,
            instruction=task['instruction'], checkpoint=str(task['checkpoint']), mode='OFFLINE_VALIDATION',
            injected_fault=args.inject,
            started_utc=started_utc, control_duration_s=(control_end-begin)/1e9 if begin else 0.,
            stop_reason=reason, requested_duration_s=args.seconds, submitted=len(requests), responses=len(responses),
            timely_ratio=sum(r['timely_candidate'] for r in responses)/len(requests) if requests else 0.,
            latency_p50_ms=statistics.median(lat) if lat else None,
            latency_p95_ms=sorted(lat)[round(.95*(len(lat)-1))] if lat else None,
            latched_stop=control.fault, control_states=sorted({r['control_status'] for r in ticks}),
            fault_before_shutdown=fault_before_shutdown,
            sensor_freshness_stop=any(r['control_status']=='stale_or_future_capture' for r in ticks),
            nonzero_pid_ticks=sum(abs(r['pid_vx'])+abs(r['pid_omega'])>0 for r in ticks),
            physical_commands_published=0, physical_motion_ready=False,
            navigation_success=None, target_distance_change_m=None,
            recorded_rf2o_path_m=sum(math.dist((a['measured_x'],a['measured_y']),(b['measured_x'],b['measured_y'])) for a,b in zip(ticks,ticks[1:])),
            recorded_heading_change_rad=math.remainder(ticks[-1]['measured_yaw']-ticks[0]['measured_yaw'],math.tau) if ticks else None,
            measured_scope='Prior recorded RF2O; drift is not motion caused by this replay'))


if __name__ == '__main__':
    main()
