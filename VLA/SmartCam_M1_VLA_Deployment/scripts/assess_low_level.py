"""Create the measured Gazebo control and matched VLA comparison summaries."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from low_level.state_estimator import stationary_gyro_bias


def read(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(directory,out):
    trials={}
    for result in sorted(directory.glob("*/result.json")):
        row=read(result)
        row["recorded_dwell_s"]=row["stable_stop_s"]
        # The original clock is nanoseconds. Reconstruct it before scoring float CSV output.
        row["stable_stop_s"]=round(row["stable_stop_s"],9)
        row["accepted"]=row["reason"] is None and row["stable_stop_s"]>=2 and row["collisions"]==0
        key=row["case"],row["method"],row["stress"]
        trials[key]=row
    methods=("open","PD","PID")
    regular={method:[r for k,r in trials.items() if k[1:]==(method,"nominal")] for method in methods}
    assert set(map(len,regular.values()))=={10}
    stress=[r for k,r in trials.items() if k[2]!="nominal"]
    assert len(stress)==5 and sorted(r["stress"] for r in stress)==["delay","dropout","friction","imu_noise","slip"]
    save_csv(out/"gazebo_control_metrics.csv",list(trials.values()))
    summary={mode:dict(accepted=sum(r["accepted"] for r in records),trials=len(records),
                      max_final_error_m=max(r["final_error_m"] for r in records),
                      max_final_heading_error_deg=max(r["final_heading_error_deg"] for r in records),
                      median_cross_track_m=sorted(r["cross_track_rmse_m"] for r in records)[len(records)//2],
                      contacts=sum(r["collisions"] for r in records))
             for mode,records in regular.items()}
    r=trials[("pose_stop","PID","dropout")]
    assert r["reason"]=="stale_measured_pose" and r["stop_confirmed"]
    track_data=[]
    fig, axes=plt.subplots(1,3,figsize=(13,4.2))
    names={"open":"Open loop","PD":"PD","PID":"PID"}
    for mode in methods:
        for case in ("rectangle","pose_stop"):
            rows=read_csv(directory/f"{case}_{mode}_nominal"/"trajectory.csv")
            track_data.extend(dict(case=case,method=mode,**z) for z in rows)
            numeric=lambda key:[float(z[key]) for z in rows]
            if case=="rectangle":
                axes[0].plot(numeric("x"),numeric("y"),label=names[mode])
            else:
                axes[1].plot(numeric("t_s"),numeric("goal_error_m"),label=names[mode])
                axes[2].plot(numeric("t_s"),[abs(v) for v in numeric("heading_error_deg")],label=names[mode])
    axes[0].plot([0,.4,.4,0,0],[0,0,.3,.3,0],color="#333333",ls=":",label="Target path")
    axes[0].set(xlabel="Odom x (m)",ylabel="Odom y (m)",title="Measured rectangle trajectories",aspect="equal")
    axes[1].axhline(.05,ls=":",color="#444444")
    axes[2].axhline(5,ls=":",color="#444444")
    axes[1].set(xlabel="Simulated time (s)",ylabel="Position error (m)",title="Combined pose response")
    axes[2].set(xlabel="Simulated time (s)",ylabel="Absolute heading error (°)",title="Heading response")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    for extension in ("png","pdf"):
        fig.savefig(out/f"control_responses.{extension}",dpi=175)
    plt.close(fig)
    save_csv(out/"control_response_source.csv",track_data)
    fusion=read_csv(directory/"pose_stop_PID_nominal"/"trajectory.csv")
    stationary=[]
    ekf_error=[]
    for z in fusion:
        z={k:float(z[k]) for k in ("t_s","vx","vy","omega","sim_gyro_z","x","y","ekf_x","ekf_y","yaw","ekf_yaw")}
        if math.hypot(z["vx"],z["vy"])<.01 and abs(z["omega"])<.025:
            stationary.append((round(z["t_s"]*1e9),z["sim_gyro_z"],True))
        ekf_error.append(math.hypot(z["x"]-z["ekf_x"],z["y"]-z["ekf_y"]))
    bias,variance=stationary_gyro_bias(stationary)
    estimation=dict(stationary_samples=len(stationary),simulated_gyro_bias_rad_s=bias,
                    simulated_gyro_variance=variance,pose_xy_rmse_vs_gazebo_sensor_m=math.sqrt(mean(v*v for v in ekf_error)),
                    independent_physical_accuracy=False)
    (out/"gazebo_summary.json").write_text(json.dumps(dict(methods=summary,stress=stress,estimator=estimation),indent=2)+"\n")


def compare(study,out):
    groups={"direct": "nominal_frozen","velocity_pi":"vla_lowlevel_velocity_pi","short_pose":"vla_lowlevel_short_pose"}
    rows=[]
    first=None
    summary={}
    for mode,g in groups.items():
        directory=study/g
        record=read(directory/"results.json")
        protocol=record["protocol"]
        condition=(protocol["episodes"],protocol["weight_sha256"],record["robot_sha256"])
        if first is None:
            first=condition
            actual=Path(protocol["checkpoint"])/"model.safetensors"
            assert hashlib.sha256(actual.read_bytes()).hexdigest()==condition[1]
        assert first==condition and record["condition"]=="nominal"
        assert len(record["attempts"])==8
        local=[]
        for expected,summary_row in zip(protocol["episodes"],record["attempts"],strict=True):
            source=directory/expected["scene"]/"episode.json"
            raw=read(source)
            assert raw.get("vla_control_mode","direct")==mode
            assert raw["stop_status"]=="STOP_CONFIRMED" and raw["predictions"]
            assert raw["task"]==expected["task"] and raw["geometry_sha256"]==expected["geometry_sha256"]
            assert raw["outcome"]==summary_row["outcome"]
            local.append(dict(mode=mode,run=str(source),scene=raw["scene"],target=raw["target_category"],
                              instruction=raw["task"],outcome=raw["outcome"],collisions=int(raw["collision"]),
                              safety_interventions=raw["interventions"],stop_dwell_s=raw["stop_dwell_s"],
                              surface_distance_m=raw["goal_distance_m"],heading_error_deg=raw["goal_yaw_error_deg"],
                              path_m=raw["path_m"],inference_p95_ms=raw["inference_s"]["p95"]*1000))
        rows.extend(local)
        summary[mode]=dict(outcomes=dict(Counter(row["outcome"] for row in local)),
                           contacts=sum(r["collisions"] for r in local),
                           safety_events=sum(r["safety_interventions"] for r in local),
                           mean_final_heading_deg=mean(r["heading_error_deg"] for r in local),
                           mean_final_clearance_m=mean(r["surface_distance_m"] for r in local))
    save_csv(out/"vla_matched_comparison.csv",rows)
    (out/"vla_summary.json").write_text(json.dumps(dict(study="Existing differential-drive Gazebo development suite",
                      cases_per_group=8,frozen_weights_sha256=first[1],robot_urdf_sha256=first[2],methods=summary),indent=2)+"\n")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.9))
    labels=["Original", "Velocity PI", "Short pose"]
    ps=[x["outcomes"].get("success",0) for x in summary.values()]
    bars=a.bar(labels,ps,color="#397f75")
    a.set(ylim=(0,8),ylabel="Autonomous successes (of 8)",title="Matched development only")
    for rect,value in zip(bars,ps,strict=True):
        a.text(rect.get_x()+rect.get_width()/2,value+.15,str(value),ha="center")
    b.bar(labels,[v["mean_final_heading_deg"] for v in summary.values()],color="#347388")
    b.set(ylabel="Mean final heading error (°)",title="Terminal alignment")
    for ax in (a,b):
        ax.grid(axis="y",alpha=.21)
    fig.tight_layout()
    for suffix in ("png","pdf"):
        fig.savefig(out/f"vla_comparison.{suffix}",dpi=175)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("chassis","vla"))
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (score if args.mode=="chassis" else compare)(args.source,args.output)
