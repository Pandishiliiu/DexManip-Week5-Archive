"""Real KUKA physics acceptance using the team's frozen base and R2 consumer.

No training. Faults alter the actual producer/cache boundary. Durable JSONL
contains pre-auto-reset snapshots. Algorithmic fault assertions are explicitly
separate from naturally occurring physical contact/overload evidence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_games")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--num-envs", type=int, default=2)
    p.add_argument("--seed", type=int, default=314159)
    p.add_argument("--faults", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--initial-state-index", type=int)
    p.add_argument("--release", type=Path, default=ROOT/"assets/evaluation/week4/test_starts_v1")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    report = dict(status="FAIL", source="REAL_GPU_PHYSICS", platform="KUKA-left-Sharpa",
        support_mode="spring", seed=args.seed, checkpoint_sha256=sha(args.checkpoint),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={str(f.relative_to(ROOT)): sha(f) for folder in ("evaluation", "isaacsimenvs", "scripts")
                       for f in (ROOT / folder).rglob("*.py")},
        residual_checkpoint=None, residual_mode="zero reference; existing formal R2 reward consumer",
        unavailable=["right_hand_peg", "left_hand_socket", "contact_pos", "friction", "wrench"])
    env = app = None
    def dump(name, data):
        from evaluation.episode_reporting import json_values
        (args.output / name).write_text(json.dumps(json_values(data), ensure_ascii=False,
            allow_nan=False, indent=2), encoding="utf8")
    try:
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=args.record, kit_args="--/app/vulkan=false").app
        import torch
        import isaacsimenvs
        from isaaclab.utils.math import subtract_frame_transforms, quat_apply, quat_box_minus
        from evaluation.eval_isaacsim import _apply_env_overrides
        from evaluation.episode_reporting import reset_for_evaluation, json_values, success_criteria
        from evaluation.support_residual.run import create_base
        from evaluation.support_residual.policy import ReferenceController
        from evaluation.support_residual.ppo import step_env
        from isaacsimenvs.tasks.precise_assembly.socket_support_cfg import SpringSocketEnvCfg
        from isaacsimenvs.tasks.precise_assembly.spring_socket_env import SpringSocketEnv
        cfg = SpringSocketEnvCfg()
        _apply_env_overrides(cfg, problem="tight_insertion", goal_mode="preInsertAndFinal",
            random_goal_fraction=0., insertion_success_tolerance=None, retract_success_tolerance=.005,
            num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides={})
        cfg.seed = args.seed
        cfg.contact_features.enabled = True
        cfg.socket_support.allow_reference_commands = True
        cfg.socket_support.reference_xy_limit_m = .01
        cfg.socket_support.reference_xy_speed_limit_m_s = .02
        if args.initial_state_index is not None:
            from evaluation.support_residual.run import configure,release_data
            manifest,protocol=release_data(args.release)
            entry=manifest["entries"][args.initial_state_index]
            args.seed=entry["evaluation_seed"];report["seed"]=args.seed
            env,_=configure(args,True,protocol,num_envs=args.num_envs,
                track_peg_contact=True,overload_limits_n=[10.,5.])
            cfg=env.cfg
        else:
            env = SpringSocketEnv(cfg, overload_limits_n=[10., 5.])
        env.record_episode_diagnostics = not args.benchmark
        camera = None
        if args.record:
            from isaaclab.sensors import Camera, CameraCfg
            import isaaclab.sim as sim_utils
            camera = Camera(CameraCfg(prim_path="/World/Week5Camera", update_period=0.,
                height=480,width=640,data_types=["rgb"],spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.,horizontal_aperture=30.,clipping_range=(.01,20.))))
            env.sim.reset()
            camera.set_world_poses_from_view(eyes=torch.tensor([[1.3,1.3,1.5]],device=env.device),
                targets=torch.tensor([[0.,0.,.7]],device=env.device))
            (args.output/"frames").mkdir()

        base = create_base(env, "Isaacsimenvs-PreciseAssemblySpringSocket-Direct-v0", args.checkpoint)
        controller = ReferenceController(env)
        raw_obs, probes = reset_for_evaluation(env, base.wrapped, base.player, args.seed)
        if raw_obs is None or any(r["fell"] or r["ejected"] for r in probes):
            raise RuntimeError(f"Unusable initial state {probes}")
        base.reset()
        obs = raw_obs  # reset_for_evaluation returns the player's processed observation.
        if args.initial_state_index is not None:
            from evaluation.week4.test_start_loader import load_start
            from evaluation.support_residual.run import first_observation
            restored=load_start(env,args.release,entry,"spring_zero_residual")
            if restored["max_abs_error"]>1e-6:raise RuntimeError("Frozen restore exceeds tolerance")
            obs=first_observation(env,base)
            report.update(frozen_start=entry,restore=restored,criteria_protocol=protocol,
                          protocol_sha256=sha(args.release/"protocol.json"))
        report.update(config=cfg.to_dict(), reset_probes=probes, criteria=success_criteria(env),
            physics_dt=env.physics_dt, control_dt=env.step_dt, num_envs=env.num_envs,
            base_observation_shape=list(obs.shape), residual_observation_shape=list(controller.observation().shape),
            pair_map={k:vars(v) for k,v in env.contact_pairs.specs.items()},
            sensor_shapes={k:list(v.data.force_matrix_w.shape) for k,v in env.scene.sensors.items()
                           if v.data.force_matrix_w is not None})
        cpu = lambda x: json_values(x.detach().cpu().tolist())
        initial_state = {"joint_pos":cpu(env.robot.data.joint_pos),
            "joint_vel":cpu(env.robot.data.joint_vel),"peg":cpu(env.object.data.root_state_w),
            "socket":cpu(env.hole.data.root_state_w)}
        dump("initial_state.json",initial_state)
        report["initial_state_sha256"] = sha(args.output/"initial_state.json")
        def frozen_identity():
            h=hashlib.sha256()
            for name,value in sorted(base.player.model.state_dict().items()):
                h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        report["base_state_before_sha256"] = frozen_identity()
        initial_counter = env.common_step_counter
        old_episode = None
        event = {"name":"normal"}
        insertion_fault_steps = 0
        def inject(raw, sampled, present, episode, now):
            nonlocal old_episode
            t = env.common_step_counter - initial_counter
            event["name"] = "normal"
            if 15 <= t < 20:
                present[0, 0, 0] = False; event["name"] = "missing_pair"
            elif 25 <= t < 38:
                sampled[0, 0, 0] = False; event["name"] = "held_sample_then_stale"
            elif 43 <= t < 47:
                raw[0, 0, 0, 0] = torch.nan; event["name"] = "nonfinite"
            elif 53 <= t < 56 and old_episode is not None:
                episode[0] = old_episode[0]; event["name"] = "late_old_episode"
            if 1 <= insertion_fault_steps <= 6:
                raw[0,0,0] = raw.new_tensor([20.,0.,0.])
                event["name"] = "injected_overload_direction_invalid" if insertion_fault_steps>=4 else "injected_overload"
            return raw, sampled, present, episode
        if args.faults:
            env.contact_pair_fault_injector = inject
            def inject_direction(valid):
                if 4<=insertion_fault_steps<=6:valid[0]=False
                return valid
            env.contact_pair_direction_injector=inject_direction
        capture = {}
        original_rewards = env._get_rewards
        def capture_rewards():
            result = original_rewards()
            sample = env.contact_pairs.consume("peg_socket", env._sim_step_counter * env.physics_dt)
            relp, relq = subtract_frame_transforms(env.hole.data.root_pos_w, env.hole.data.root_quat_w,
                env.object.data.root_pos_w, env.object.data.root_quat_w)
            capture.clear()
            capture.update(episode_id=cpu(sample["episode_id"]), sim_time=env._sim_step_counter * env.physics_dt,
                control_step=env.common_step_counter, physics_step=env._sim_step_counter,
                stage=cpu(env.extras["overload_stage"]), peg_socket={k:cpu(v) if torch.is_tensor(v) else v
                    for k,v in sample.items()}, raw_sensor_force_w=cpu(env.contact_pair_raw_w),
                producer_input_force_w=cpu(env.contact_pair_input_w),
                producer_input_present=cpu(env.contact_pair_input_present),
                producer_input_sampled=cpu(env.contact_pair_input_sampled),
                producer_input_episode=cpu(env.contact_pair_input_episode),
                direction_valid=cpu(env.extras["overload_direction_valid"]),
                right_hand_peg=None, left_hand_socket=None,
                legacy_left_hand_peg=None if env.contact_features is None else {k:cpu(v) for k,v in env.contact_features.snapshot().items()},
                relative_position_socket_m=cpu(relp), relative_orientation_socket_wxyz=cpu(relq),
                relative_position_error=cpu(env._keypoints_max_dist),
                insertion_depth=cpu(((relp+quat_apply(relq,relp.new_tensor([[-.125,0.,0.]]).expand_as(relp))
                    -relp.new_tensor([[0.,0.,.06]]))*env._insertion_axis).sum(-1)),
                insertion_depth_definition="projection of actual L-peg tip minus socket mouth, along live socket inward axis; URDF main bar 0.25m and mouth z=0.06m",
                socket_displacement=cpu((env.hole.data.root_pos_w-env.socket_support.nominal_pose_w[:,:3]).norm(dim=-1)),
                overload_eligible=cpu(env.extras["overload_eligible"]),
                overload_excess=cpu(env.extras["overload_excess"]),
                other_reward_components={k:cpu(v) for k,v in env._reward_terms.items() if torch.is_tensor(v)},
                physics_reward=cpu(result), fault=event["name"],
                termination_flags={k:cpu(v) for k,v in env.episode_diagnostics.items()},
                insertion_success=cpu(env._successes>=env.env_max_goals),
                withdrawal_success=cpu(env.retract_succeeded))
            if camera is not None and env.common_step_counter%12==0:
                import imageio.v3 as iio
                env.sim.render();camera.update(env.step_dt,force_recompute=True)
                frame=f"frames/physics_{env._sim_step_counter:07d}.png"
                iio.imwrite(args.output/frame,camera.data.output["rgb"][0,:,:,:3].cpu().numpy())
                capture["frame"]=frame
            return result
        env._get_rewards = original_rewards if args.benchmark else capture_rewards
        rows = []
        benchmarks = []
        reset_hashes = []
        prewarmup_restore_receipts = []
        measurement_steps = min(args.steps, 80) if args.benchmark else args.steps
        modes = [False,True,True,False,False,True] if args.benchmark else [True]*args.repeats
        with (args.output / "trace.jsonl").open("w", encoding="utf8") as stream:
            for run_index, enabled in enumerate(modes):
                if run_index>0 and not args.benchmark:
                    raw_obs,_=reset_for_evaluation(env,base.wrapped,base.player,args.seed)
                    obs=raw_obs;base.reset()
                    if args.initial_state_index is not None:
                        restored=load_start(env,args.release,entry,"spring_zero_residual")
                        if restored["max_abs_error"]>1e-6:raise RuntimeError("Repeated frozen restore exceeds tolerance")
                        obs=first_observation(env,base)
                    initial_counter=env.common_step_counter
                if args.benchmark:
                    env.pair_processing_enabled = enabled
                    raw_obs, _ = reset_for_evaluation(env, base.wrapped, base.player, args.seed)
                    obs = raw_obs; base.reset()
                    if args.initial_state_index is not None:
                        restored=load_start(env,args.release,entry,"spring_zero_residual")
                        if restored["max_abs_error"]>1e-6:raise RuntimeError("Benchmark frozen restore exceeds tolerance")
                        obs=first_observation(env,base)
                    prewarmup_restore_receipts.append(dict(
                        initial_state_sha256=entry["dynamic"]["sha256"] if args.initial_state_index is not None else None,
                        restore_max_abs_error=restored["max_abs_error"] if args.initial_state_index is not None else None,
                        warmup_steps=20))
                    for _ in range(20):
                        residual_obs = controller.observation()
                        active = controller.active_mask(residual_obs)
                        controller.command(torch.zeros(env.num_envs,2,device=env.device),active)
                        obs, _, _, _ = step_env(base,obs,env.socket_support,.01,.001,1000.,active,
                            {"weight":.001,"limits_n":[10.,5.]})
                reset_state = {"q":cpu(env.robot.data.joint_pos),"peg":cpu(env.object.data.root_state_w),
                    "socket":cpu(env.hole.data.root_state_w)}
                reset_hashes.append(hashlib.sha256(json.dumps(reset_state,sort_keys=True).encode()).hexdigest())
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                for step in range(1, measurement_steps+1):
                    if args.faults and int(env._successes[0])==env._num_insertion_goals-1:
                        insertion_fault_steps+=1
                    residual_obs = controller.observation()
                    active = controller.active_mask(residual_obs)
                    controller.command(torch.zeros(env.num_envs, 2, device=env.device), active)
                    consumed = env.contact_pairs.consume("peg_socket", env._sim_step_counter*env.physics_dt)
                    obs, components, done, gates = step_env(base, obs, env.socket_support, .01, .001, 1000., active,
                        {"weight":.001,"limits_n":[10.,5.]})
                    if not args.benchmark:
                        row = dict(capture, repeat=run_index, local_step=step, consumed_episode=cpu(consumed["episode_id"]),
                            consumed_valid=cpu(consumed["valid"]), consumed_age_s=cpu(consumed["age_s"]),
                            residual_active=cpu(active), reward_branch="formal_R2_step_env",
                            reward_components=cpu(components), overload_reward=cpu(components[:,-2:]),
                            total_reward=cpu(components.sum(-1)), done=cpu(done))
                        stream.write(json.dumps(row, allow_nan=False)+"\n"); stream.flush(); rows.append(row)
                    if args.faults and args.num_envs>=2 and step == 51:
                        before = env.contact_pairs.consume("peg_socket",env._sim_step_counter*env.physics_dt)
                        old_episode = before["episode_id"].clone()
                        env._reset_idx(torch.tensor([0],device=env.device))
                        after = env.contact_pairs.consume("peg_socket",env._sim_step_counter*env.physics_dt)
                        isolated = all(torch.equal(before[k][1:], after[k][1:]) for k in ("force_w","valid","age_s","episode_id"))
                        report["async_reset"] = dict(pass_=isolated and not bool(after["valid"][0].any()),
                            before={k:cpu(before[k]) for k in ("force_w","valid","age_s","episode_id")},
                            after={k:cpu(after[k]) for k in ("force_w","valid","age_s","episode_id")})
                        base.clear_done(torch.tensor([True]+[False]*(env.num_envs-1),device=env.device))
                        from evaluation.support_residual.run import first_observation
                        obs = first_observation(env,base)
                    if args.initial_state_index is not None and bool(done.all()):
                        break
                    if step % 30 == 0 and not args.benchmark:
                        print("PHYSICS",step,"stage",row["stage"],"valid",row["peg_socket"]["valid"],flush=True)
                torch.cuda.synchronize()
                wall = time.perf_counter()-started
                free,total = torch.cuda.mem_get_info()
                card_memory_mib = None
                try:
                    card_memory_mib = int(subprocess.check_output([
                        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,timeout=15).splitlines()[0].strip())
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                benchmarks.append(dict(repeat=run_index//2,enabled=enabled,wall_s=wall,
                    env_steps_s=measurement_steps*env.num_envs/wall,control_step_ms=wall*1000/measurement_steps,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                    device_used_bytes=total-free, nvidia_smi_card_memory_mib=card_memory_mib,
                    gpu=torch.cuda.get_device_name(), steps=measurement_steps))
        report["matched_initial_state_hashes"] = reset_hashes
        report["initial_hash_timing"] = "after physics warmup for benchmark; before measured loop otherwise"
        report["prewarmup_restore_receipts"] = prewarmup_restore_receipts
        report["base_state_after_sha256"] = frozen_identity()
        report["base_frozen_unchanged"] = report["base_state_before_sha256"] == report["base_state_after_sha256"]
        report.update(status="PASS" if report["base_frozen_unchanged"] else "FAIL", measurements=benchmarks,
            normal_contact_steps=sum(any(e[0][0] for e in r["peg_socket"]["contact_mask"]) for r in rows),
            trace_sha256=sha(args.output/"trace.jsonl"), termination="bounded diagnostic; natural done flags retained",
            note="Diagnostic R2 consumption, no PPO training or success-rate claim")
        if args.faults and args.num_envs>=2 and not report.get("async_reset",{}).get("pass_"):
            report["status"]="FAIL"
    except Exception:
        report["error"] = traceback.format_exc(); print(report["error"],flush=True)
    finally:
        dump("result.json",report)
        print("RESULT",report["status"],flush=True)
        sys.stdout.flush();sys.stderr.flush()
    os._exit(0 if report["status"]=="PASS" else 1)


if __name__ == "__main__":
    main()
