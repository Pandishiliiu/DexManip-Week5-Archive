"""Generate lightweight Week5 evidence from durable real-run logs.

No synthetic observations, interpolation, smoothing or failure exclusion.
FR3 task reward is unavailable; its R2 function diagnostic stays explicitly
separate from the KUKA formal residual reward consumer.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":6,
    "legend.frameon":False,
    "axes.titlesize":7,"axes.labelsize":6,"xtick.labelsize":6,"ytick.labelsize":6,
    "legend.fontsize":6,"svg.fonttype":"none","pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False})


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()] if path.exists() else []


def csv_write(path, data):
    if not data:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader();writer.writerows(data)


def save(fig, stem):
    fig.savefig(str(stem)+".png",dpi=300)
    fig.savefig(str(stem)+".svg")
    svg=Path(str(stem)+".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())+"\n",encoding="utf8")
    fig.savefig(str(stem)+".pdf")
    plt.close(fig)


def plot_fr3(run, report):
    data=rows(run/"contact_pairs.jsonl");metrics=rows(run/"metrics.jsonl")
    if not data:return {}
    times=np.array([r["sim_time"] for r in data])
    fig,axes=plt.subplots(9,1,figsize=(7.2,10.8),sharex=True,layout="constrained")
    arrays={}
    for i,pair in enumerate(("right_hand_peg","left_hand_socket","peg_socket")):
        count=1 if pair=="peg_socket" else 5
        value=np.array([r["pairs"][pair]["contact_value"][0][0][:count] for r in data])
        mask=np.array([r["pairs"][pair]["contact_mask"][0][0][:count] for r in data],dtype=float)
        valid=np.array([r["pairs"][pair]["valid"][0][0][:count] for r in data],dtype=float)
        age=np.array([[np.nan if x is None else x for x in r["pairs"][pair]["age_s"][0][0][:count]] for r in data])
        arrays[pair]=(value,mask,valid,age)
        if i<2:
            axes[i].imshow(mask.T,aspect="auto",interpolation="nearest",origin="lower",vmin=0,vmax=1,
                extent=[times[0],times[-1],-.5,4.5],cmap="Blues")
            axes[i].set_yticks(range(5),["T","I","M","R","P"])
            axes[i].set_ylabel(("Right / peg" if i==0 else "Left / socket")+"\nFinger mask")
        axes[2].step(times,mask.any(axis=1).astype(float)+i*1.3,where="post",lw=.7,label=pair)
        axes[3].plot(times,np.minimum(np.log1p(value)/np.log(11),1).mean(axis=1),lw=.6,label=pair)
        axes[4].plot(times,valid.min(axis=1)+i*1.3,lw=.7)
        axes[4].plot(times,np.nanmax(age,axis=1)+i*1.3,ls=":",lw=.6)
    axes[2].set_ylabel("Pair masks\n(offset rows)")
    axes[2].legend(loc="upper left",ncol=3)
    axes[3].set_ylabel("log1p(F)/log(11)\nMean over fingers")
    axes[4].set_ylabel("Valid / age (s)\n(offset rows)")
    if metrics:
        tm=np.array([r["sim_time_s"] for r in metrics])
        axes[5].plot(tm,[r["insertion_geometry"]["depth_m"]*1000 for r in metrics],label="Depth",lw=.8)
        axes[5].plot(tm,[r["insertion_geometry"]["lateral_error_m"]*1000 for r in metrics],label="Lateral error",lw=.7)
        poses=np.array([r["socket_xyz_wxyz"][:3] for r in metrics])
        axes[6].plot(tm,np.linalg.norm(poses-poses[0],axis=-1)*1000,lw=.8,label="Socket displacement")
        axes[6].plot(tm,[r["goal_error"]["rotation_error_rad"] for r in metrics],ls=":",lw=.7,label="Orientation error (rad)")
        axes[5].legend(ncol=2);axes[6].legend(ncol=2)
    axes[5].set_ylabel("Live socket frame\nDepth / error (mm)")
    axes[6].set_ylabel("Socket motion (mm)\nRotation error (rad)")
    force=np.array([r["pairs"]["peg_socket"]["force_w"][0][0][0] for r in data])
    axis=np.array([r["insertion_axis_w"][0] for r in data])
    total=np.linalg.norm(force,axis=-1)
    lateral=np.linalg.norm(force-(force*axis).sum(-1,keepdims=True)*axis,axis=-1)
    axes[7].plot(times,total,label="Normal resultant",lw=.7)
    axes[7].plot(times,lateral,label="Lateral normal",lw=.7)
    axes[7].axhline(10,color=".5",ls="--",lw=.5);axes[7].axhline(5,color=".5",ls=":",lw=.5)
    axes[7].set_ylabel("Filtered force (N)");axes[7].legend(ncol=2)
    penalty=np.array([r["overload_reward_diagnostic"][0] for r in data])
    axes[8].plot(times,penalty[:,0],label="Total penalty",lw=.7)
    axes[8].plot(times,penalty[:,1],label="Lateral penalty",lw=.7)
    axes[8].set_ylabel("R2 diagnostic only\nTask reward unavailable")
    axes[8].legend(ncol=2);axes[8].set_xlabel("Episode simulation time (s)")
    events=[];last=None
    for row in data:
        if row["stage"]!=last:
            events.append((row["sim_time"],row["stage"]));last=row["stage"]
    for ax in axes:
        for t,phase in events[1:]:ax.axvline(t,color=".65",lw=.4)
        for lo,hi in ((2,2.1),(3,3.1),(4,4.3),(5,5.1)):
            if any(s.get("fault","none")!="none" for r in data for s in r["pairs"].values()):
                ax.axvspan(lo,hi,color="#d4b8a8",alpha=.35,lw=0)
    for t,phase in events:axes[0].text(t,4.9,phase,rotation=35,ha="right" if phase==events[-1][1] else "left",va="bottom",fontsize=5,rotation_mode="anchor")
    fig.suptitle("Real FR3 physics: pair-specific contacts, validity and stage gates",fontsize=8)
    stem=report/"07_FIGURES/fr3_contact_timeline"
    save(fig,stem)
    flat=[]
    for index,r in enumerate(data):
        row=dict(episode_id=r["episode_id"],sim_time=r["sim_time"],stage=r["stage"],
            force_total_n=total[index],force_lateral_n=lateral[index],
            overload_total_diagnostic=penalty[index,0],overload_lateral_diagnostic=penalty[index,1],
            task_reward="unavailable")
        for pair,(value,mask,valid,age) in arrays.items():
            for finger in range(value.shape[1]):
                for name,a in (("value_n",value),("mask",mask),("valid",valid),("age_s",age)):
                    row[f"{pair}_{finger}_{name}"]=a[index,finger]
        flat.append(row)
    csv_write(report/"05_PHYSICS/FR3_TIMELINE.csv",flat)
    csv_write(report/"05_PHYSICS/FR3_EVENTS.csv",[dict(sim_time=t,event=p) for t,p in events])
    for path in run.glob("*_initial.png"):
        shutil.copy2(path,report/"07_FIGURES"/path.name)
    for path in run.glob("*_last.png"):
        shutil.copy2(path,report/"07_FIGURES"/path.name)
    return dict(physics_samples=len(data),duration_s=times[-1],
        pair_contact_samples={p:int(v[1].any(axis=1).sum()) for p,v in arrays.items()},
        pair_invalid_samples={p:int((v[2].min(axis=1)==0).sum()) for p,v in arrays.items()},
        max_force_n=float(total.max()),max_lateral_n=float(lateral.max()),
        reward_diagnostic_nonzero=int((penalty!=0).any(axis=1).sum()),events=events)


def plot_kuka(run,report):
    data=rows(run/"trace.jsonl")
    if not data:return {}
    groups={}
    for r in data:
        for env,episode in enumerate(r["episode_id"]):groups.setdefault((env,episode),[]).append(r)
    summaries=[]
    for (env,episode),sequence in groups.items():
        if len(sequence)<3:continue
        t=np.array([r["sim_time"] for r in sequence]);t-=t[0]
        force=np.array([r["peg_socket"]["force_w"][env][0][0] for r in sequence])
        value=np.array([r["peg_socket"]["contact_value"][env][0][0] for r in sequence])
        mask=np.array([r["peg_socket"]["contact_mask"][env][0][0] for r in sequence],dtype=float)
        valid=np.array([r["peg_socket"]["valid"][env][0][0] for r in sequence],dtype=float)
        age=np.array([np.nan if r["peg_socket"]["age_s"][env][0][0] is None else r["peg_socket"]["age_s"][env][0][0] for r in sequence])
        fig,axes=plt.subplots(7,1,figsize=(7.2,8.5),sharex=True,layout="constrained")
        if sequence[0].get("legacy_left_hand_peg") is not None:
            fm=np.array([r["legacy_left_hand_peg"]["contact_mask"][env][0] for r in sequence],dtype=float)
            axes[0].imshow(fm.T,aspect="auto",origin="lower",interpolation="nearest",cmap="Blues",vmin=0,vmax=1,
                extent=[t[0],t[-1],-.5,4.5]);axes[0].set_yticks(range(5),["T","I","M","R","P"])
        else:axes[0].text(.02,.5,"Legacy finger sensor disabled in frozen release",transform=axes[0].transAxes)
        axes[0].set_ylabel("KUKA left / peg\nRight hand unavailable")
        axes[1].step(t,mask,where="post",label="Mask",lw=.8)
        axes[1].plot(t,np.minimum(np.log1p(value)/np.log(11),1),label="Normalized continuous",lw=.7)
        axes[1].set_ylabel("Peg / socket");axes[1].legend(ncol=2)
        axes[2].plot(t,valid,label="Valid",lw=.8);axes[2].plot(t,age,label="Age (s)",lw=.7)
        axes[2].set_ylabel("Validity / age");axes[2].legend(ncol=2)
        axes[3].plot(t,[r["insertion_depth"][env]*1000 for r in sequence],label="Tip insertion depth (mm)")
        axes[3].plot(t,[r["relative_position_error"][env] for r in sequence],label="Task keypoint error")
        axes[3].set_ylabel("Live socket frame");axes[3].legend(ncol=2)
        axes[4].plot(t,[r["socket_displacement"][env]*1000 for r in sequence],lw=.8)
        axes[4].set_ylabel("Socket displacement\n(mm)")
        axes[5].plot(t,np.linalg.norm(force,axis=-1),lw=.8,label="Normal resultant")
        axes[5].axhline(10,color=".5",ls="--",lw=.5);axes[5].set_ylabel("Normal force (N)")
        components=np.array([r["reward_components"][env] for r in sequence])
        for i,label in enumerate(("Insertion","Pose","Smoothness","Total overload","Lateral overload")):
            axes[6].plot(t,components[:,i],lw=.6,label=label)
        axes[6].set_ylabel("Formal R2 reward");axes[6].legend(ncol=3);axes[6].set_xlabel("Episode elapsed simulation time (s)")
        for ax in axes:
            prior=None
            for tt,row in zip(t,sequence):
                stage=row["stage"][env]
                if prior is not None and stage!=prior:ax.axvline(tt,color=".5",lw=.5)
                prior=stage
                if row["fault"]!="normal":ax.axvspan(tt,tt+1/60,color="#d4b8a8",alpha=.3,lw=0)
        success=any(r.get("insertion_success",[False]*(env+1))[env] and r.get("withdrawal_success",[False]*(env+1))[env] for r in sequence)
        name=f"{run.name}_env{env}_episode{episode}"
        fig.suptitle(f"Real KUKA physics: {run.name}, env {env}, episode {episode}; complete success={success}",fontsize=8)
        save(fig,report/"07_FIGURES"/name)
        summaries.append(dict(run=run.name,env_id=env,episode_id=episode,steps=len(sequence),
            complete_success=success,insertion_success=any(r.get("insertion_success",[False]*(env+1))[env] for r in sequence),
            contact_samples=int(mask.sum()),invalid_samples=int((valid==0).sum()),
            max_force_n=float(value.max()),nonzero_overload_reward_steps=int((components[:,-2:]!=0).any(axis=1).sum()),
            natural_done=any(r["done"][env] for r in sequence),figure=name+".png"))
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    args=p.parse_args();args.report.mkdir(parents=True,exist_ok=True)
    for name in ("07_FIGURES","04_TESTS","05_PHYSICS","06_PERFORMANCE","09_SUBMISSION"):
        (args.report/name).mkdir(exist_ok=True)
    summary={"fr3":{},"kuka":[],"performance":{}}
    fr3=args.runs/"fr3_final_001"
    if fr3.exists():summary["fr3"]=plot_fr3(fr3,args.report)
    for run in args.runs.glob("kuka_*final*"):
        if (run/"trace.jsonl").exists() and "benchmark" not in run.name:
            summary["kuka"].extend(plot_kuka(run,args.report))
    csv_write(args.report/"05_PHYSICS/EPISODES.csv",summary["kuka"])
    benchmark=args.runs/"kuka_benchmark_telemetry_final/result.json"
    if benchmark.exists():
        measured=read(benchmark)
        data=measured["measurements"];csv_write(args.report/"06_PERFORMANCE/RAW_MEASUREMENTS.csv",data)
        summary["performance"]["initial_state_hashes"]=measured.get("matched_initial_state_hashes")
        summary["performance"]["same_initial_state"]=bool(measured.get("prewarmup_restore_receipts")) and all(
            x["restore_max_abs_error"]<=1e-6 for x in measured["prewarmup_restore_receipts"]) and len({
            x["initial_state_sha256"] for x in measured["prewarmup_restore_receipts"]})==1
        summary["performance"]["restore_receipts"]=measured.get("prewarmup_restore_receipts")
        summary["performance"]["hash_timing"]=measured.get("initial_hash_timing")
        for enabled in (False,True):
            subset=[r for r in data if r["enabled"]==enabled]
            summary["performance"][str(enabled)]={key:{"mean":statistics.mean(r[key] for r in subset),
                "sd":statistics.stdev(r[key] for r in subset)} for key in
                ("env_steps_s","control_step_ms","peak_allocated","peak_reserved","device_used_bytes","nvidia_smi_card_memory_mib")}
        a=summary["performance"]["False"]["env_steps_s"]["mean"];b=summary["performance"]["True"]["env_steps_s"]["mean"]
        summary["performance"]["throughput_change_percent"]=(b/a-1)*100
        fig,ax=plt.subplots(figsize=(3.5,2.5),layout="constrained")
        for repeat in range(3):
            values=[next(r["env_steps_s"] for r in data if r["repeat"]==repeat and r["enabled"]==enabled) for enabled in (False,True)]
            ax.plot([0,1],values,"o-",lw=.7,markersize=3,color=".6")
        means=[summary["performance"][str(e)]["env_steps_s"]["mean"] for e in (False,True)]
        sd=[summary["performance"][str(e)]["env_steps_s"]["sd"] for e in (False,True)]
        ax.errorbar([0,1],means,yerr=sd,fmt="o",color="#246487",capsize=3,markersize=4)
        ax.set_xticks([0,1],["Pair processing off","Pair processing on"])
        ax.set_ylabel("Environment steps / s")
        ax.set_title("Matched sensor configuration; n=3, mean ± SD")
        save(fig,args.report/"07_FIGURES/performance_paired")
    (args.report/"09_SUBMISSION/MEASURED_SUMMARY.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
