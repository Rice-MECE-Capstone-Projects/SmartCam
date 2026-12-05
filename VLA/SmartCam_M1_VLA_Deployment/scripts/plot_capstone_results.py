"""Render formal held-out rates separately from matched research episodes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = args.results
    study = results / "sim_to_real_20261203"
    with (results / "10_final_report/round2/aggregate_metrics.csv").open(newline="") as stream:
        formal = [dict(split="Formal held-out", label=row["category"].title(), episodes=int(row["episodes"]),
                       successes=round(float(row["success_rate"])*int(row["episodes"])))
                  for row in csv.DictReader(stream) if row["group"]=="student_round2" and row["category"]!="all"]
    assert len(formal)==4 and sum(row["episodes"] for row in formal)==40
    dev = []
    conditions = None
    for group, label in (("nominal_control","Transfer control"),("language_pair_every_2_validation","Double pairing"),
                        ("heading_recovery_validation","Heading recovery")):
        raw = json.loads((study/group/"results.json").read_text())
        episodes = raw["protocol"]["episodes"]
        if conditions is None:
            conditions = episodes
        assert episodes == conditions
        trials = raw["attempts"]
        assert len(trials)==8 and {r["outcome"] for r in trials} <= {"timeout","success","safety_intervention","collision"}
        dev.append(dict(split="Matched development", label=label, episodes=len(trials),
                        successes=sum(r["outcome"]=="success" for r in trials)))
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output/"formal_and_development_scores.csv").open("w",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=list(formal[0]))
        w.writeheader(); w.writerows(formal+dev)
    fig, axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax, rows, accent in zip(axes,(formal,dev),("#236D86","#328678"),strict=True):
        colors = [accent]*len(rows)
        values=[row["successes"]/row["episodes"]*100 for row in rows]
        bars=ax.bar([row["label"] for row in rows],values,color=colors,width=.55)
        for bar, row in zip(bars,rows,strict=True):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,
                    f'{row["successes"]}/{row["episodes"]}',ha="center",va="bottom")
        ax.set_title(rows[0]["split"])
        ax.tick_params(axis="x",labelrotation=13)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Autonomous success (%)")
    axes[0].set_ylim(0,100)
    fig.suptitle("IndoorObjectNav results by evaluation scope")
    fig.tight_layout(rect=(0,0,1,.93))
    for fmt in ("png","pdf"):
        fig.savefig(args.output/f"formal_and_development_scores.{fmt}",dpi=180)


if __name__ == "__main__":
    main()
