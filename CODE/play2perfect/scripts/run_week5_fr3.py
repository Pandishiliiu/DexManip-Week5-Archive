"""Run the separately checked-out team FR3 scene with a minimal contact hook.

--dependency-root points to the upstream play2perfect folder. All remaining
arguments belong to its existing run_desktop CLI. One checked source anchor
passes the existing phase label to the adapter; upstream task/control untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"rl_games")]


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--dependency-root",type=Path,required=True)
    p.add_argument("--pair-faults",action="store_true")
    args,remaining=p.parse_known_args()
    dep=args.dependency_root.resolve()
    import evaluation
    evaluation.__path__.append(str(dep/"evaluation"))
    import evaluation.week5.peg_contact_diagnostic as diagnostic
    from evaluation.fr3_contact_adapter import diagnostic_class
    diagnostic.PegContactDiagnostic=diagnostic_class(diagnostic.PegContactDiagnostic)
    diagnostic.PegContactDiagnostic.inject_faults=args.pair_faults
    runner=dep/"evaluation/week5/run_desktop.py"
    source=runner.read_text(encoding="utf8")
    anchor="if contact_diag:contact_summary=contact_diag.sample(dt,episode,t+(substep+1)*dt,objects['peg'])"
    if source.count(anchor)!=1:
        raise RuntimeError("Upstream phase hook changed; re-audit before execution")
    source=source.replace(anchor,"if contact_diag:contact_diag.phase=phase;contact_summary=contact_diag.sample(dt,episode,t+(substep+1)*dt,objects['peg'])")
    sys.argv=[str(runner)]+remaining
    print("FR3 integration hook",json.dumps(dict(upstream_runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
        executed_runner_sha256=hashlib.sha256(source.encode()).hexdigest(),hook="pass exact upstream phase to pair adapter")),flush=True)
    exec(compile(source,str(runner),"exec"),{"__name__":"__main__","__file__":str(runner)})


if __name__=="__main__":main()
