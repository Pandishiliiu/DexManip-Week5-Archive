"""Assert acceptance against recorded producer-to-consumer physical evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def records(path):
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()] if path.exists() else []


def get(s,key,env=0,finger=0):
    return s[key][env][0][finger]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    args=p.parse_args();out=args.report/"04_TESTS";out.mkdir(exist_ok=True,parents=True)
    fr3=records(args.runs/"fr3_final_001/contact_pairs.jsonl")
    fault=records(args.runs/"kuka_fault_final/trace.jsonl")
    insertion=records(args.runs/"kuka_insertion_fault_final/trace.jsonl")
    matrix=[];examples={}
    def check(test,name,condition,evidence,scope="REAL_GPU_PHYSICS",note=""):
        ok=bool(condition)
        matrix.append(dict(test_id=test,name=name,status="PASS" if ok else "FAIL",scope=scope,
            evidence=evidence,reason=note))
    raw_fr3=records(args.runs/"fr3_final_001/peg_contact_diagnostic.jsonl")
    socket_contacts={round(r["sim_time_s"],8):any(p.get("pair_kind")=="peg_socket" and
        (p.get("normal_contact_count",0)>0 or p.get("friction_contact_count",0)>0) for p in r["pairs"]) for r in raw_fr3}
    zero=[r for r in fr3 if get(r["pairs"]["peg_socket"],"valid") and not get(r["pairs"]["peg_socket"],"contact_mask")
          and not socket_contacts.get(round(r["sim_time"],8),True)]
    check("T01","valid_zero_contact",zero,"fr3_final_001/contact_pairs.jsonl",
          note="Fresh target-pair zero is valid; unused padding slots are not counted")
    normal=[r for r in fr3 if all(any(r["pairs"][p]["contact_mask"][0][0]) for p in r["pairs"])]
    check("T02","correct_three_object_pairs",normal,"fr3_final_001/contact_pairs.jsonl",
          note="All three explicitly filtered pairs simultaneously establish real contact")
    distract=[r for r in zero if any(r["pairs"]["right_hand_peg"]["contact_mask"][0][0])]
    check("T03","other_object_contact_not_target",distract,"fr3_final_001/contact_pairs.jsonl",
          note="Same measured peg has right-hand contact while socket filter remains zero; wrong identity is separately unit-tested")
    single=[r for r in fr3 if r["pairs"]["right_hand_peg"]["fault"]=="single_channel_missing"]
    check("T04","single_channel_missing",single and all(not get(r["pairs"]["right_hand_peg"],"valid",finger=1)
        and get(r["pairs"]["right_hand_peg"],"valid",finger=0)
        and get(r["pairs"]["peg_socket"],"valid") for r in single),"fr3_final_001/contact_pairs.jsonl",
        note="Independent channels and unrelated peg/socket reward source retain validity")
    missing=[r for r in fault if r["fault"]=="missing_pair"]
    check("T05","missing_pair_disables_reward",missing and all(not get(r["peg_socket"],"valid")
        and not any(r["overload_eligible"][0]) and r["overload_reward"][0]==[0.,0.] for r in missing),
        "kuka_fault_final/trace.jsonl")
    stale=[r for r in fault if r["fault"]=="held_sample_then_stale"
           and get(r["peg_socket"],"age_s") is not None and get(r["peg_socket"],"age_s")>.100001]
    check("T06","stale_sample_disables_reward",stale and all(not get(r["peg_socket"],"valid")
        and not any(r["overload_eligible"][0]) for r in stale),"kuka_fault_final/trace.jsonl")
    recovery=[r for r in fault if r["local_step"] in (39,40,41)]
    check("T07","recovery_reenables_source",recovery and all(get(r["peg_socket"],"valid") for r in recovery),
        "kuka_fault_final/trace.jsonl",note="Reward also requires the actual task stage; fresh data alone is not positive reward")
    invalid=[r for r in fault if r["fault"]=="nonfinite"]
    check("T08","nonfinite_input_isolated",invalid and all(not get(r["peg_socket"],"valid")
        and r["total_reward"][0] is not None and r["overload_reward"][0]==[0.,0.] for r in invalid),
        "kuka_fault_final/trace.jsonl")
    stage_evidence=fault+records(args.runs/"kuka_repeat_final/trace.jsonl")
    wrong_stage=[r for r in stage_evidence if r["stage"][0]!=1 and get(r["peg_socket"],"contact_mask")]
    check("T09","noninsertion_stage_contact_disabled",wrong_stage and all(not any(r["overload_eligible"][0]) for r in wrong_stage),
        "kuka_fault_final/trace.jsonl; kuka_repeat_final/trace.jsonl")
    direction=[r for r in insertion if r["fault"]=="injected_overload_direction_invalid"]
    check("T10","direction_invalid_disables_lateral",direction and all(r["overload_reward"][0][0]<0
        and r["overload_reward"][0][1]==0 and not r["direction_valid"][0] for r in direction),
        "kuka_insertion_fault_final/trace.jsonl",scope="REAL_PHYSICS_CHAIN_FAULT_INJECTION",
        note="Only source/direction metadata injected; raw physical matrix separately retained")
    overload=[r for r in insertion if r["fault"]=="injected_overload"]
    check("T11","total_overload_penalty",overload and all(r["overload_reward"][0][0]==-1 for r in overload),
        "kuka_insertion_fault_final/trace.jsonl",scope="REAL_PHYSICS_CHAIN_FAULT_INJECTION",
        note="Injected world-X 20N at 10N limit yields relative excess 1, reward -1")
    check("T12","lateral_overload_penalty",overload and all(abs(r["overload_reward"][0][1]+3)<1e-5 for r in overload),
        "kuka_insertion_fault_final/trace.jsonl",scope="REAL_PHYSICS_CHAIN_FAULT_INJECTION",
        note="20N perpendicular to live socket axis at 5N limit yields reward -3")
    distinct=[r for r in fault if len(r["episode_id"])==2 and r["raw_sensor_force_w"][0]!=r["raw_sensor_force_w"][1]]
    check("T13","two_physical_environments_distinct",distinct,"kuka_fault_final/trace.jsonl")
    result=args.runs/"kuka_fault_final/result.json"
    reset=json.loads(result.read_text(encoding="utf8")).get("async_reset",{}) if result.exists() else {}
    check("T14","env0_reset_preserves_env1",reset.get("pass_"),"kuka_fault_final/result.json",
        note="Actual env._reset_idx([0]); force, valid, age, episode snapshots before/after; no intervening physics")
    late=[r for r in fault if r["fault"]=="late_old_episode"]
    late_ok=late and all(r["producer_input_episode"][0]!=r["episode_id"][0] for r in late)
    late_ok=late_ok and len(late)>1 and all(get(r["peg_socket"],"sample_time")==get(late[0]["peg_socket"],"sample_time") for r in late[1:])
    late_ok=late_ok and all(get(r["peg_socket"],"age_s")>get(late[0]["peg_socket"],"age_s") for r in late[1:])
    check("T15","late_episode_rejected",late_ok,"kuka_fault_final/trace.jsonl",
        note="Old batch cannot refresh timestamp; an earlier valid current-episode sample may remain usable until timeout")
    recovered=[r for r in fault if r["local_step"] in (57,58,59)]
    check("T16","post_reset_new_sample_recovery",recovered and all(get(r["peg_socket"],"valid") for r in recovered),
        "kuka_fault_final/trace.jsonl")
    examples={"T01":zero[:1],"T02":normal[:1],"T03":distract[:1],"T04":single[:1],"T05":missing[:1],
        "T06":stale[:1],"T07":recovery[:1],"T08":invalid[:1],"T09":wrong_stage[:1],"T10":direction[:1],
        "T11":overload[:1],"T12":overload[:1],"T13":distinct[:1],"T14":reset,"T15":late[:1],"T16":recovered[:1]}
    with (out/"TEST_MATRIX.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(matrix[0]));writer.writeheader();writer.writerows(matrix)
    (out/"FAULT_EVIDENCE.json").write_text(json.dumps(examples,indent=2,allow_nan=False),encoding="utf8")
    receipt=[]
    for run in args.runs.iterdir():
        if not run.is_dir() or run.name=="fr3_dependency":continue
        result=run/"result.json"
        if result.exists():
            r=json.loads(result.read_text(encoding="utf8"))
            entry=dict(run=run.name,status=r.get("status"),commit=r.get("commit",r.get("code_commit")),
                result_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
                source_sha256=r.get("source_sha256"),base_checkpoint_sha256=r.get("checkpoint_sha256"),
                initial_state_sha256=r.get("initial_state_sha256"),base_frozen_unchanged=r.get("base_frozen_unchanged"))
            receipt.append(entry)
            dest=args.report/"05_PHYSICS"/run.name;dest.mkdir(exist_ok=True,parents=True)
            # Full local source hashes are kept, but personal absolute paths are not published.
            sanitized=dict(r)
            sanitized.pop("config",None);sanitized.pop("source_sha256",None)
            if run.name.startswith("kuka"):
                for key in ("checkpoint","trace"):sanitized.pop(key,None)
                (dest/"RESULT_RECEIPT.json").write_text(json.dumps(sanitized,indent=2,allow_nan=False),encoding="utf8")
    (args.report/"09_SUBMISSION/EXECUTION_RECEIPTS.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(matrix,indent=2))
    return int(any(r["status"]!="PASS" for r in matrix))


if __name__=="__main__":raise SystemExit(main())
