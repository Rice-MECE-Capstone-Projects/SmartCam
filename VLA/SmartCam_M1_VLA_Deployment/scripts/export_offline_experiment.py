"""Export scientifically labeled offline replay evidence without claiming navigation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def export(root):
    summary = json.loads((root/'experiment_summary.json').read_text())
    trace = list(csv.DictReader((root/'control_trace.csv').open()))
    responses = [json.loads(s) for s in (root/'predictions.jsonl').read_text().splitlines()]
    def csv_file(name, keys, data=trace):
        with (root/name).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=keys, extrasaction='ignore')
            writer.writeheader(); writer.writerows(data)
    common = ['time_s','observation_seq','prediction_seq']
    csv_file('vla_predictions.csv', ['seq','completed_mono_ns','inference_ms','normalized_vx','normalized_omega','decoded_vx','decoded_omega','vla_vx','vla_omega','reason'], [
        dict(seq=r['seq'], completed_mono_ns=r['completed_mono_ns'],
             inference_ms=(r.get('inference') or {}).get('inference_ms'),
             normalized_vx=(r.get('inference') or {}).get('raw_normalized_action',[None,None])[0],
             normalized_omega=(r.get('inference') or {}).get('raw_normalized_action',[None,None])[1],
             decoded_vx=(r.get('inference') or {}).get('decoded_action',[None,None])[0],
             decoded_omega=(r.get('inference') or {}).get('decoded_action',[None,None])[1],
             vla_vx=(r.get('inference') or {}).get('action',[None,None])[0],
             vla_omega=(r.get('inference') or {}).get('action',[None,None])[1],
             reason=r['verdict'].get('reason',r['verdict']['status'])) for r in responses])
    csv_file('pid_control.csv',common+['ref_x','ref_y','ref_yaw','pid_vx','pid_vy','pid_omega','control_status'])
    csv_file('applied_commands.csv',common+['published_vx','published_vy','published_omega','dispatch'])
    csv_file('measured_trajectory.csv',common+['rf2o_stamp_ns','measured_x','measured_y','measured_yaw','measured_vx','measured_vy','measured_omega'])
    csv_file('sensor_timing.csv',common+['capture_mono_ns','original_rgb_stamp_ns','rf2o_stamp_ns','scan_stamp_ns','observation_age_ms'])
    csv_file('external_video_sync.csv',['time_s','original_rgb_stamp_ns','capture_mono_ns'])
    t=[float(r['time_s']) for r in trace]
    def values(key):
        return [float(r[key]) if r[key] else float('nan') for r in trace]
    fig,ax=plt.subplots(figsize=(6,5))
    ax.plot(values('measured_x'),values('measured_y'),label='Recorded RF2O (prior capture)')
    ax.plot(values('ref_x'),values('ref_y'),'.',label='New PID references')
    ax.set(xlabel='odom x (m)',ylabel='odom y (m)',title='OFFLINE VALIDATION: recorded trajectory')
    ax.axis('equal'); ax.legend(); fig.tight_layout(); fig.savefig(root/'trajectory_plot.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for ax,axis,unit in zip(axes,('vx','omega'),('m/s','rad/s')):
        for label,key in [('VLA prediction','vla_'+axis),('PID preview','pid_'+axis),
                          ('Published (inhibited)','published_'+axis),('Recorded RF2O','measured_'+axis)]:
            ax.plot(t,values(key),label=label,linewidth=1)
        ax.set(ylabel=unit); ax.legend(fontsize=8,ncol=2); ax.grid(alpha=.2)
    axes[0].set_title('OFFLINE VALIDATION: commands and recorded motion are separate')
    axes[-1].set_xlabel('Replay time (s)'); fig.tight_layout(); fig.savefig(root/'velocity_comparison.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3))
    lat=[r['inference']['inference_ms'] for r in responses if r.get('inference')]
    ax.plot(lat,'.-'); ax.axhline(500,color='r',label='Capture-based TTL is 500 ms')
    ax.set(xlabel='Inference number',ylabel='GPU inference latency (ms)',title='OFFLINE VALIDATION: real RTX 3070')
    ax.legend(); fig.tight_layout(); fig.savefig(root/'inference_latency.png',dpi=150); plt.close(fig)
    duration=len(trace)*.05
    subtitle=root/'english.srt'
    subtitle.write_text('1\n00:00:00,000 --> 00:00:59,999\nOFFLINE VALIDATION | Real recorded RGB/RF2O + new CUDA inference/PID | No hardware commands.\n')
    video=root/'experiment_video.mp4'
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(root/'monitor_source.mp4'),'-i',str(subtitle),
        '-map','0:v:0','-map','1:s:0','-c:v','copy','-c:s','mov_text','-metadata:s:s:0','language=eng',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(video),'-map','0:v:0','-f','null','-'],check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)]))
    assert any(s['codec_type']=='subtitle' for s in probe['streams'])
    (root/'video_validation.json').write_text(json.dumps(probe,indent=2)+'\n')
    errors=[((float(r['ref_x'])-float(r['measured_x']))**2+(float(r['ref_y'])-float(r['measured_y']))**2)**.5
            for r in trace if r['ref_x'] and r['ref_y']]
    summary['offline_reference_error_rmse_m']=(sum(e*e for e in errors)/len(errors))**.5 if errors else None
    summary['tracking_error_scope']='Counterfactual reference vs prior recorded pose; not physical closed-loop tracking'
    summary['video_decode']='PASS'
    (root/'experiment_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'EXPERIMENT_RESULT.md').write_text(f'''# Offline experiment {root.name}

Requirement: Real CUDA inference and continuous feedback computation from recorded M1 inputs.
Implementation Path: offline_continuous.py → recording_model.py → Policy → ContinuousControl → existing VLAReference/PosePID.
Verification Method: {summary['requested_duration_s']} s wall-clock replay, native scan/RF2O pairing, CSV export and complete video decode.
Actual Result: {summary['stop_reason']}; {summary['responses']}/{summary['submitted']} responses; {summary['nonzero_pid_ticks']} nonzero diagnostic PID ticks; zero hardware messages.
Evidence File: experiment_summary.json; control_trace.csv; model_health.json; experiment_video.mp4.
Status: {'PASS' if summary['stop_reason']=='duration_complete' and summary['responses'] else 'FAIL'} (OFFLINE_VALIDATED only).
Remaining Action: Independent onboard parking watchdog, physical stop/ownership/feedback acceptance and onsite authorization.

This is an offline replay. Recorded RF2O drift is not robot motion caused by these commands.
No target localization or navigation success is asserted. No physical command was published.
Original observation numbers and native timestamps are retained for raw capture and phone-video alignment.
''')
    files=sorted(f for f in root.iterdir() if f.is_file() and f.name!='DELIVERABLES.sha256')
    (root/'DELIVERABLES.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

if __name__=='__main__':
    export(Path(sys.argv[1]).resolve())
