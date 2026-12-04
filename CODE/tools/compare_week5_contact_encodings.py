"""Reproduce paired encodings from three real frozen-start physical rollouts."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    rows=[json.loads(line) for line in (args.run/"trace.jsonl").read_text(encoding="utf8").splitlines()]
    result=json.loads((args.run/"result.json").read_text(encoding="utf8"))
    dest=args.report/"05_PHYSICS/MASK_VS_CONTINUOUS";dest.mkdir(parents=True,exist_ok=True)
    flat=[];summary=[]
    for repeat in sorted({r["repeat"] for r in rows}):
        group=[r for r in rows if r["repeat"]==repeat]
        contact=[r for r in group if r["peg_socket"]["contact_mask"][0][0][0]]
        values=[r["peg_socket"]["contact_value"][0][0][0] for r in contact]
        changes=sum(group[i]["peg_socket"]["contact_mask"][0][0][0]!=group[i-1]["peg_socket"]["contact_mask"][0][0][0] for i in range(1,len(group)))
        summary.append(dict(repeat=repeat,steps=len(group),first_contact_s=contact[0]["local_step"]/60 if contact else None,
            mask_transitions=changes,contact_steps=len(contact),force_min_when_mask1_n=min(values) if values else None,
            force_max_when_mask1_n=max(values) if values else None,
            raw_force_distinct_rounded_0p01n=len({round(v,2) for v in values}),
            success=any(r["done"][0] and r["insertion_success"][0] and r["withdrawal_success"][0] for r in group)))
        for row in group:
            sample=row["peg_socket"];value=sample["contact_value"][0][0][0]
            valid=sample["valid"][0][0][0];mask=sample["contact_mask"][0][0][0]
            flat.append(dict(repeat=repeat,sim_time=row["sim_time"],episode_id=row["episode_id"][0],
                local_step=row["local_step"],stage=row["stage"][0],valid=valid,A_mask=int(mask),B_same_mask=int(mask),
                B_continuous=min(math.log1p(value)/math.log(11),1),force_n=value,
                age_s=sample["age_s"][0][0][0],raw_force_n=math.sqrt(sum(x*x for x in row["raw_sensor_force_w"][0][0][0])),
                actual_overload_reward=sum(row["overload_reward"][0]),
                actual_consumer="R2_overload_continuous; ReferenceController_validity",
                mask_with_minus0p05n=int(valid and max(value-.05,0)>.1),
                mask_with_plus0p05n=int(valid and value+.05>.1),
                normalized_ref5n=min(math.log1p(value)/math.log(6),1),
                normalized_ref20n=min(math.log1p(value)/math.log(21),1)))
    for name,data in (("PAIRED_RAW.csv",flat),("REPEATS.csv",summary)):
        with (dest/name).open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    payload=dict(source_run=args.run.name,initial_state_hashes=result["matched_initial_state_hashes"],
        exact_same_state=len(set(result["matched_initial_state_hashes"]))==1,
        normalization="clip(log1p(force_N)/log1p(10_N),0,1); fixed before testing",
        design="Paired offline diagnostic; not independent closed-loop policies or equal-budget PPO",
        sensitivity="Explicit offline +/-0.05N and reference scales 5/20N; not new measured physics",repeats=summary)
    (dest/"SUMMARY.json").write_text(json.dumps(payload,indent=2),encoding="utf8")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "font.size":7,"svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False,
        "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(3,1,figsize=(7.2,5.2),sharex=True,layout="constrained")
    for repeat in sorted({r["repeat"] for r in flat}):
        group=[r for r in flat if r["repeat"]==repeat];times=[r["local_step"]/60 for r in group]
        axes[0].step(times,[r["A_mask"]+repeat*1.2 for r in group],where="post",lw=.8,label=f"Repeat {repeat+1}")
        axes[1].plot(times,[r["B_continuous"] for r in group],lw=.8)
        axes[2].plot(times,[r["force_n"] for r in group],lw=.8)
    axes[0].set_ylabel("A: binary mask\n(offset rows)")
    axes[1].set_ylabel("B: same mask +\nlog1p(F)/log(11)")
    axes[2].set_ylabel("Normal resultant (N)");axes[2].axhline(10,color=".5",ls="--",lw=.6)
    axes[2].set_xlabel("Time from identical frozen initial state (s)");axes[0].legend(ncol=3)
    fig.suptitle("Paired diagnostic encodings on three real rollouts; no PPO comparison",fontsize=9)
    stem=args.report/"07_FIGURES/mask_vs_continuous"
    for extension in ("png","svg","pdf"):fig.savefig(str(stem)+"."+extension,dpi=300)
    svg=Path(str(stem)+".svg");svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())+"\n",encoding="utf8")
    plt.close(fig)
    print(json.dumps(payload,indent=2))


if __name__=="__main__":main()
