#!/usr/bin/python3
"""Distinguish native capture, arrival and model-selection gaps; no timestamp edits."""
import argparse
import json
from pathlib import Path
import statistics
import sys

def summarize(stamps):
    stamps=sorted(set(stamps));gaps=[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])]
    span=(stamps[-1]-stamps[0])/1e9 if len(stamps)>1 else 0
    return dict(samples=len(stamps),span_s=span,hz=(len(stamps)-1)/span if span else None,
        median_gap_ms=statistics.median(gaps) if gaps else None,max_gap_ms=max(gaps) if gaps else None,
        gaps_over_500ms=sum(g>500 for g in gaps),gap_ms=gaps)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result={}
    source=args.recording
    if (source/'observations.jsonl').is_file():
        obs=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
        if obs and 'native_headers_ns' in obs[0]:
            result['rgb_selected_native']=summarize([r['native_headers_ns'][0] for r in obs])
            result['model_submission']=summarize([r['sent_mono_ns'] for r in obs])
        elif obs:result['rgb_selected_native']=summarize([r['rgb_ros_ns'] for r in obs])
    for key in ('rf2o','imu','lidar'):
        file=source/(key+'.jsonl')
        if file.is_file():
            rows=[json.loads(s) for s in file.read_text().splitlines()]
            result[key+'_native']=summarize([r['stamp_ns'] for r in rows])
            result[key+'_arrival']=summarize([r['received_mono_ns'] for r in rows])
    file=source/'sensor_timing.jsonl'
    if file.is_file():
        rows=[json.loads(s) for s in file.read_text().splitlines()]
        for key in {r['kind'] for r in rows}:
            selected=[r for r in rows if r['kind']==key]
            result[key+'_native']=summarize([r['capture_ros_ns'] for r in selected])
            result[key+'_arrival']=summarize([r['receipt_mono_ns'] for r in selected])
    if not result:raise ValueError('No supported sensor data')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'sensor_gaps.json').write_text(json.dumps(dict(source=str(source.resolve()),timestamp_edits=False,
        scope='Selected observations are not the full camera capture rate unless sensor_timing contains all callbacks.',streams=result),indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    for key,data in result.items():ax.plot(data['gap_ms'],label=key,alpha=.65)
    ax.axhline(500,color='r',linestyle='--',label='Unchanged 500 ms maximum')
    ax.set(xlabel='Sample interval',ylabel='Gap (ms)',title='Sensor capture/arrival gap diagnosis');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(args.output/'sensor_gaps.png',dpi=150)
    print(json.dumps({k:{f:v for f,v in data.items() if f!='gap_ms'} for k,data in result.items()},indent=2))

if __name__=='__main__':main()
