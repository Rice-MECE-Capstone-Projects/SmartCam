#!/usr/bin/python3
"""Export the actual production transport logs with explicit measurement provenance."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.is_file() else []

def export(root):
    summary=json.loads((root/'experiment_summary.json').read_text())
    if (root/'plan.json').is_file():
        planned=json.loads((root/'plan.json').read_text()).get('experiment_id')
        if planned and planned!=summary['experiment_id']:
            summary['legacy_summary_experiment_id']=summary['experiment_id']
            summary['experiment_id']=planned
    predictions=read(root/'predictions.jsonl');controls=read(root/'control.jsonl');applied=read(root/'status.jsonl')
    sensors=read(root/'sensors.jsonl');observations=read(root/'observations.jsonl')
    origin=min([r['epoch_ns'] for r in controls]+[r['completed_ros_ns'] for r in predictions])
    def save(name,fields,rows):
        with (root/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    save('vla_predictions.csv',['seq','observation_id','capture_ros_ns','completed_ros_ns','vx_m_s','yaw_rad_s','normalized','decoded','inference_ms','gpu_allocated_bytes','gpu_reserved_bytes'],
        [dict(seq=p['seq'],observation_id=p['observation_id'],capture_ros_ns=p['capture_ros_ns'],completed_ros_ns=p['completed_ros_ns'],
            vx_m_s=p['action'][0],yaw_rad_s=p['action'][1],normalized=p.get('normalized_action'),decoded=p.get('decoded_action'),inference_ms=p['inference_ms'],
            gpu_allocated_bytes=p.get('gpu_allocated_bytes'),gpu_reserved_bytes=p.get('gpu_reserved_bytes')) for p in predictions])
    save('pid_control.csv',['epoch_ns','observation_id','observation_seq','reference_m_rad','constrained_reference_si','pid_command_si','tracking_error_m_rad','reason'],
        [{k:r.get(k) for k in ('epoch_ns','observation_id','observation_seq','reference_m_rad','constrained_reference_si','pid_command_si','tracking_error_m_rad','reason')}
         |dict(reference_m_rad=r.get('reference')) for r in controls])
    save('applied_commands.csv',['epoch_ns','experiment_id','session','observation_id','observation_seq','published_si','scope','mode','reason'],
        [dict(epoch_ns=r['epoch_ns'],experiment_id=r.get('experiment_id'),session=r.get('session'),observation_id=r.get('observation_id'),observation_seq=r.get('observation_seq'),published_si=r['applied_published_si'],scope=r['applied_scope'],mode=r['mode'],reason=r['reason']) for r in applied])
    measured=[];seen=set()
    for r in sensors:
        if r.get('motion_feedback_valid',r.get('valid')) and r['odom_ns'] not in seen:
            seen.add(r['odom_ns']);measured.append(r)
    measured_scope='ISOLATED_SENSOR_FIXTURE' if summary['mode']=='isolated' else 'REAL_RF2O_AND_BODY_GYRO'
    save('measured_trajectory.csv',['capture_ros_ns','x_m','y_m','heading_rad','vx_m_s','vy_m_s','yaw_rad_s','scope'],
        [dict(capture_ros_ns=r['odom_ns'],x_m=r['pose'][0],y_m=r['pose'][1],heading_rad=r['pose'][2],
            vx_m_s=r['velocity'][0],vy_m_s=r['velocity'][1],yaw_rad_s=r['velocity'][2],scope=measured_scope) for r in measured])
    save('sensor_timing.csv',['seq','observation_id','capture_ros_ns','rgb_ros_ns','odom_ros_ns','scan_ros_ns','imu_ros_ns','receipt_mono_ns'],
        [{k:r[k] for k in ('seq','observation_id','capture_ros_ns','rgb_ros_ns','odom_ros_ns','scan_ros_ns','imu_ros_ns','receipt_mono_ns')} for r in observations])
    save('external_video_sync.csv',['observation_id','rgb_ros_ns','capture_utc'],
        [dict(observation_id=r['observation_id'],rgb_ros_ns=r['rgb_ros_ns'],capture_utc=datetime.fromtimestamp(r['rgb_ros_ns']/1e9,timezone.utc).isoformat()) for r in observations])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5))
    ax.plot([r['pose'][0] for r in measured],[r['pose'][1] for r in measured],label=measured_scope)
    refs=[r['reference'] for r in controls if r.get('reference')]
    ax.plot([r[0] for r in refs],[r[1] for r in refs],'.',label='VLA/PID reference')
    ax.set(xlabel='odom x (m)',ylabel='odom y (m)',title=summary['mode'].upper()+' trajectory');ax.legend();ax.axis('equal')
    fig.tight_layout();fig.savefig(root/'trajectory_plot.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for index,ax in enumerate(axes):
        field=0 if index==0 else 2
        ax.plot([(r['completed_ros_ns']-origin)/1e9 for r in predictions],[r.get('decoded_action',r['action'])[index] for r in predictions],label='Raw decoded VLA prediction')
        ax.plot([(r['epoch_ns']-origin)/1e9 for r in controls],[r['pid_command_si'][field] for r in controls],label='PID command')
        ax.plot([(r['epoch_ns']-origin)/1e9 for r in applied],[r['applied_published_si'][field] for r in applied],label='Published command')
        ax.plot([(r['epoch_ns']-origin)/1e9 for r in measured],[r['velocity'][field] for r in measured],label=measured_scope)
        ax.set_ylabel('m/s' if index==0 else 'rad/s');ax.legend(fontsize=7);ax.grid(alpha=.2)
    axes[0].set_title(summary['mode'].upper()+': separate predictions, commands and measurements');axes[-1].set_xlabel('Time (s)')
    fig.tight_layout();fig.savefig(root/'velocity_comparison.png',dpi=150);plt.close(fig)
    latency=[p['inference_ms'] for p in predictions]
    fig,ax=plt.subplots(figsize=(8,3));ax.hist(latency,bins=min(20,max(1,len(latency))))
    ax.set(xlabel='Inference latency (ms)',ylabel='Count',title='Inference latency distribution');fig.tight_layout();fig.savefig(root/'inference_latency.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True)
    valid=[r for r in controls if r.get('tracking_error_m_rad')]
    axes[0].plot([(r['epoch_ns']-origin)/1e9 for r in valid],[math.hypot(*r['tracking_error_m_rad'][:2]) for r in valid])
    axes[1].plot([(r['epoch_ns']-origin)/1e9 for r in valid],[r['tracking_error_m_rad'][2] for r in valid])
    axes[0].set_ylabel('Position error (m)');axes[1].set_ylabel('Heading error (rad)');axes[1].set_xlabel('Time (s)')
    fig.tight_layout();fig.savefig(root/'tracking_error.png',dpi=150);plt.close(fig)
    goal_distances=[r['goal_distance_m'] for r in controls if r.get('goal_distance_m') is not None]
    position_errors=[math.hypot(*r['tracking_error_m_rad'][:2]) for r in controls if r.get('tracking_error_m_rad')]
    heading_errors=[r['tracking_error_m_rad'][2] for r in controls if r.get('tracking_error_m_rad')]
    summary.update(latency_p50_ms=statistics.median(latency) if latency else None,
        latency_p95_ms=sorted(latency)[round(.95*(len(latency)-1))] if latency else None,
        timely_ratio=sum(0<=p['completed_ros_ns']-p['capture_ros_ns']<=500_000_000 for p in predictions)/len(observations) if observations else 0.,
        measured_scope=measured_scope,measured_distance_m=sum(math.dist(a['pose'][:2],b['pose'][:2]) for a,b in zip(measured,measured[1:])),
        measured_heading_change_rad=math.remainder(measured[-1]['pose'][2]-measured[0]['pose'][2],math.tau) if measured else None,
        navigation_success=(any(r.get('navigation_success') for r in controls) and summary.get('measured_still_confirmed',False)) if summary['mode']=='physical' else None,
        goal_distance_change_m=goal_distances[-1]-goal_distances[0] if len(goal_distances)>1 else None,
        goal_distance_change_convention='final minus initial; null without qualified target',
        position_error_rmse_m=(sum(x*x for x in position_errors)/len(position_errors))**.5 if position_errors else None,
        heading_error_rmse_rad=(sum(x*x for x in heading_errors)/len(heading_errors))**.5 if heading_errors else None)
    (root/'experiment_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    subtitle=root/'english.srt';subtitle.write_text('1\n00:00:00,000 --> 00:00:59,999\n'+summary['mode'].upper()+' | VLA prediction / PID command / published command / measured feedback are separate.\n')
    if (root/'monitor_source.mp4').is_file():
        subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(root/'monitor_source.mp4'),'-i',str(subtitle),
            '-map','0:v:0','-map','1:s:0','-c:v','copy','-c:s','mov_text','-metadata:s:s:0','language=eng',str(root/'experiment_video.mp4')],check=True)
        subprocess.run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(root/'experiment_video.mp4'),'-map','0:v:0','-f','null','-'],check=True)
    (root/'EXPERIMENT_RESULT.md').write_text(f'''# Production experiment {summary['experiment_id']}

Requirement: Actual production transport and reference/PID/stop lifecycle with causal data.
Implementation Path: run_production → ROS action → onboard gateway → independent watchdog → original controller callback.
Verification Method: Logged native capture/arrival times, model outputs, control/reference errors, published commands and independent feedback; full video decode.
Actual Result: {summary['stop_reason']}; {summary['responses']}/{summary['requests']} predictions; source {summary['model_source']}.
Evidence File: model_health.json; parameters.yaml; causal CSVs and original JSONL; experiment_video.mp4.
Status: OFFLINE_VALIDATED for isolated mode; PHYSICAL_VALIDATION_PENDING for hardware qualification.
Remaining Action: Verify vehicle installation, motor stop, axes/TF, approved range and target localization onsite.

Measurement provenance: {measured_scope}. No fixture trajectory is claimed as real M1 motion. Target/navigation success is not inferred from experiment duration or model output.
''')
    (root/'DELIVERABLES.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n'
        for f in sorted(root.iterdir()) if f.is_file() and f.name!='DELIVERABLES.sha256'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args();export(args.directory.resolve())
