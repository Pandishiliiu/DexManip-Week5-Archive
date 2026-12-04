"""Run the matched support comparison or train only the residual on fresh starts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

PACKAGE = Path(__file__).resolve().parents[2]
RELEASE = PACKAGE / "assets/evaluation/week4/test_starts_v1"
OFFICIAL = PACKAGE / "pretrained_assembly/tight_insertion/model.pth"
RIGID = "rigid_fixed"
NATIVE = "rigid_native"
ZERO = "spring_zero_residual"
LEARNED = "spring_learned_reference"
CONDITIONS = (NATIVE, RIGID, ZERO, LEARNED)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def release_data(directory):
    manifest = read_json(directory / "manifest.json")
    if (manifest["status"] != "completed" or manifest["count"] != 20
            or len(manifest["entries"]) != 20
            or hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest() != manifest["protocol_sha256"]):
        raise ValueError("Expected the frozen 20-start release and its original protocol")
    return manifest, read_json(directory / "protocol.json")


def configure(args, dynamic, protocol, *, num_envs, seed=None, enable_retract=True, track_peg_contact=False,
              overload_limits_n=None):
    from evaluation.eval_isaacsim import _apply_env_overrides, _instantiate_env, _load_env_cfg
    from .policy import LIMIT_M, SPEED_M_S

    task = ("Isaacsimenvs-PreciseAssemblySpringSocket-Direct-v0" if dynamic
            else "Isaacsimenvs-PreciseAssembly-Direct-v0")
    name = "dynamic_reference.json" if dynamic else "rigid_reference.json"
    released = read_json(args.release / name)["effective_config"]
    criteria = protocol["criteria"]
    cfg = _load_env_cfg(task)
    _apply_env_overrides(
        cfg, problem="tight_insertion", goal_mode=protocol["goal_mode"], random_goal_fraction=0.0,
        insertion_success_tolerance=None, retract_success_tolerance=criteria["retract_success_tolerance"],
        num_envs=num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides={},
    )
    cfg.precise_assembly.enable_retract = enable_retract
    cfg.seed = released["seed"] if seed is None else seed
    cfg.viewer.eye = tuple(released["viewer"]["eye"])
    cfg.viewer.lookat = tuple(released["viewer"]["lookat"])
    if dynamic:
        support = protocol["support"]
        if (support["reference_xy_limit_m"], support["reference_xy_speed_limit_m_s"]) != (LIMIT_M, SPEED_M_S):
            raise ValueError("Reference limits differ from the residual interface")
        cfg.socket_support.allow_reference_commands = True
        cfg.socket_support.reference_xy_limit_m = LIMIT_M
        cfg.socket_support.reference_xy_speed_limit_m_s = SPEED_M_S
    sensor_options = {"track_peg_contact": True} if track_peg_contact else {}
    if overload_limits_n is not None:
        sensor_options["overload_limits_n"] = overload_limits_n
    env = _instantiate_env(task, cfg, **sensor_options)
    if not (
        env.cfg.termination.force_consecutive_near_goal_steps
        and env.cfg.termination.success_steps == criteria["success_steps"]
        and env.cfg.precise_assembly.enable_retract == enable_retract
        and env.cfg.reward.keypoint_scale == criteria["keypoint_scale"]
        and env.cfg.precise_assembly.insertion_success_tolerance == criteria["insertion_success_tolerance"]
        and env.cfg.precise_assembly.retract_success_tolerance == criteria["retract_success_tolerance"]
        and env.cfg.precise_assembly.retract_distance_threshold == criteria["retract_distance_threshold_m"]
        and abs(env.physics_dt - protocol["physics_dt_s"]) < 1e-8
        and env.cfg.decimation == protocol["control_decimation"]
    ):
        env.close()
        raise ValueError("Runtime physics or success criterion differs from the released protocol")
    return env, task


def create_base(env, task, checkpoint):
    from evaluation.eval_isaacsim import _configure_agent
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights
    from .policy import FrozenBase

    agent = _configure_agent(
        task, "rl_games_sapg_cfg_entry_point", rl_device="cuda:0", num_envs=env.num_envs,
        deterministic=True, games=1, extra_overrides={},
    )
    agent["params"]["seed"] = env.cfg.seed
    options = agent["params"]["env"]
    wrapped = register_rlgames_env(
        env, rl_device="cuda:0", clip_obs=options["clip_observations"], clip_actions=options["clip_actions"]
    )
    runner = Runner()
    runner.load(agent)
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, str(checkpoint)))
    return FrozenBase(player, wrapped, env.num_envs)


def load_residual_policy(path, base_id, protocol_id):
    import torch
    from .policy import RESIDUAL_OBS_SIZE, ResidualPolicy

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["base_checkpoint_sha256"] != base_id or checkpoint["protocol_sha256"] != protocol_id:
        raise ValueError("Residual checkpoint belongs to a different base or protocol")
    obs_size = checkpoint["model_args"]["obs_size"]
    if obs_size != RESIDUAL_OBS_SIZE:
        raise ValueError(f"Residual checkpoint has {obs_size} input features; expected {RESIDUAL_OBS_SIZE}")
    learner = ResidualPolicy(**checkpoint["model_args"]).eval()
    weights = checkpoint["model"]
    if "model.0.weight" in weights:
        # Preserve inference for 18-feature checkpoints with the original shared trunk.
        shared = {key.removeprefix("model."): value for key, value in weights.items() if key.startswith("model.")}
        weights = {
            f"{head}.{key}": value
            for head in ("actor", "critic")
            for key, value in {
                **shared, "4.weight": weights[f"{head}.weight"], "4.bias": weights[f"{head}.bias"],
            }.items()
        }
    learner.load_state_dict(weights)
    return learner, checkpoint.get("track_peg_contact", checkpoint.get("pose_weight", 0.0) > 0)


def first_observation(env, base):
    queues = {name: getattr(env, name).clone() for name in ("_obs_queue", "_object_state_queue")}
    try:
        return base.observation(env._get_observations()).clone()
    finally:
        for name, value in queues.items():
            getattr(env, name).copy_(value)


def evaluate_episode(env, base, controller, learner, entry, args, protocol, *, before_step=None, on_step=None):
    import random

    import numpy as np
    import torch
    from evaluation.episode_reporting import _termination_reason, task_succeeded
    from evaluation.week4.test_start_loader import load_start

    seed = entry["evaluation_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if int(env.seed(seed)) != seed:
        raise RuntimeError(f"Isaac did not apply evaluation seed {seed}")
    env.reset()
    base.reset()
    condition = RIGID if args.condition == NATIVE else args.condition
    restored = load_start(env, args.release, entry, condition)
    if restored["max_abs_error"] > 1e-6:
        raise ValueError(f"Restore exceeded tolerance: {entry['initial_state_id']} ({restored['max_abs_error']})")

    remaining = max(0, int(env.max_episode_length) - int(env.episode_length_buf[0]))
    socket = env.hole.data
    support = controller.support
    origin = (support.nominal_pose_w if support is not None else socket.root_state_w[:, :7]).clone()
    latest = None
    contact_pose = None
    original_dones = env._get_dones

    def observe_dones():
        nonlocal latest, contact_pose
        terminated, truncated = original_dones()
        if getattr(env, "track_peg_contact", False) and contact_pose is None and bool(env.contact_seen[0]):
            contact_pose = env.first_contact_pose[0].tolist()
        flags = {key: value[0].clone() for key, value in env._termination_reasons.items()}
        latest = (
            flags, env.env_max_goals[0].clone(), env.retract_succeeded[0].clone(),
            env._successes[0].clone(), env.object.data.root_pos_w[0].clone(),
            socket.root_state_w[0, :7].clone(),
            support.applied_xy[0].clone() if support is not None else origin.new_zeros(2),
        )
        if on_step is not None:
            on_step(step, bool(terminated[0] | truncated[0]))
        return terminated, truncated

    env._get_dones = observe_dones
    commands = origin.new_zeros((env.num_envs, 2))
    sample_actions, sample_peg, sample_socket, requested, applied, rewards = [], [], [], [], [], []
    try:
        with torch.no_grad():
            observation = first_observation(env, base)
            start = perf_counter()
            for step in range(1, protocol["max_control_steps"] + 1):
                if before_step is not None:
                    before_step()
                if learner is not None:
                    residual_obs = controller.observation()
                    active = controller.active_mask(residual_obs)
                    commands = controller.command(
                        learner.offset(torch.where(active[:, None], residual_obs, 0.0)), active
                    )
                elif args.condition != NATIVE:
                    commands = controller.command(commands)
                action = base.action(observation)
                obs, reward, done, _ = base.wrapped.step(action)
                flags, total_goals, withdrawn, stage, peg, pose, applied_xy = latest
                sample_actions.append(action[0].clone())
                sample_peg.append(peg)
                sample_socket.append(pose)
                applied.append(applied_xy)
                requested.append(commands[0].clone())
                rewards.append(reward.reshape(-1)[0].clone())
                completed = bool(done.reshape(-1)[0])
                if completed:
                    break
                observation = base.observation(obs, wrapped=True)
            wall_s = perf_counter() - start
    finally:
        env._get_dones = original_dones

    flags = {key: bool(value) for key, value in flags.items()}
    insert_ok, withdraw_ok = bool(total_goals > 0 and stage >= total_goals), bool(withdrawn)
    drop = flags["fall"] or flags["dropped"]
    success = completed and task_succeeded(insert_ok, withdraw_ok)
    reason = _termination_reason(completed=completed, task_success=success,
                                 flags={f"done_{key}": value for key, value in flags.items()})
    poses = torch.stack(sample_socket)
    translation = (poses[:, :3] - origin[:, :3]).norm(dim=-1)
    nominal_q = torch.nn.functional.normalize(origin[:, 3:], dim=-1)
    current_q = torch.nn.functional.normalize(poses[:, 3:], dim=-1)
    aligned_q = torch.where((current_q * nominal_q).sum(-1, keepdim=True) < 0, -current_q, current_q)
    angles = 4.0 * torch.atan2((aligned_q - nominal_q).norm(dim=-1), (aligned_q + nominal_q).norm(dim=-1))
    applied = torch.stack(applied)
    applied_norm = applied.norm(dim=-1)
    applied_axis_rms = applied.square().mean(dim=0).sqrt().tolist()
    requested = torch.stack(requested)
    steps = len(sample_actions)
    if not all(bool(torch.isfinite(value).all()) for value in (
        poses, applied, requested, torch.stack(sample_peg), torch.stack(sample_actions), torch.stack(rewards),
    )):
        raise RuntimeError("Non-finite physical rollout")
    row = {
        "initial_state_id": entry["initial_state_id"], "source_group": entry["source_group"], "seed": seed,
        "condition": args.condition, "restore_max_abs_error": restored["max_abs_error"],
        "remaining_steps_at_restore": remaining, "control_steps": steps,
        "physics_substeps": steps * env.cfg.decimation, "sim_time_s": steps * env.step_dt,
        "wall_s": wall_s, "insertion_success": insert_ok, "withdrawal_success": withdraw_ok,
        "task_success": success, "last_stage": int(stage), "goals_total": int(total_goals),
        "failure_reason": None if success else reason,
        "termination_flags": flags, "drop": drop, "episode_reward": torch.stack(rewards).sum().item(),
        "socket_peak_displacement_m": translation.max().item(), "socket_final_displacement_m": translation[-1].item(),
        "socket_peak_rotation_deg": angles.rad2deg().max().item(), "socket_final_rotation_deg": angles[-1].rad2deg().item(),
        "requested_peak_xy_axis_m": requested.abs().max().item(),
        "applied_peak_xy_axis_m": applied.abs().max().item(),
        "applied_peak_xy_norm_m": applied_norm.max().item(),
        "applied_rms_xy_norm_m": applied_norm.square().mean().sqrt().item(),
        "applied_rms_x_m": applied_axis_rms[0],
        "applied_rms_y_m": applied_axis_rms[1],
        "applied_max_axis_slew_m_s": applied.diff(dim=0, prepend=applied.new_zeros((1, 2))).abs().max().item() / env.step_dt,
    }
    if getattr(env, "track_peg_contact", False):
        row["nominal_socket_pose_w"] = origin[0].tolist()
        row["first_contact_socket_pose_w"] = contact_pose
    if args.condition in (NATIVE, RIGID):
        sample_path = args.output / (entry["initial_state_id"] + ".npz")
        np.savez_compressed(
            sample_path, action=torch.stack(sample_actions).cpu().numpy(),
            peg=torch.stack(sample_peg).cpu().numpy(), socket=poses[:, :3].cpu().numpy(),
        )
    return row


def summarize(rows):
    fields = ("task_success", "insertion_success", "withdrawal_success", "drop", "wall_s",
              "sim_time_s", "socket_peak_displacement_m", "socket_peak_rotation_deg",
              "applied_peak_xy_norm_m", "applied_rms_xy_norm_m")
    fields += tuple(field for field in ("episode_reward", "applied_rms_x_m", "applied_rms_y_m")
                    if all(field in row for row in rows))
    return {"count": len(rows), **{f"mean_{field}": mean(row[field] for row in rows) for field in fields},
            "failures": dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"]))}


def runtime(args):
    manifest, protocol = release_data(args.release)
    entries = manifest["entries"]
    state_id = getattr(args, "initial_state_id", None)
    if state_id is not None:
        entries = [entry for entry in entries if entry["initial_state_id"] == state_id]
        if len(entries) != 1:
            raise ValueError(f"Unknown or duplicate paired initial state {state_id!r}")
    if args.mode == "train":
        gate = read_json(args.gate)
        if (gate.get("status") != "passed" or gate.get("base_checkpoint_sha256") != protocol["base_checkpoint_sha256"]
                or gate.get("protocol_sha256") != manifest["protocol_sha256"]):
            raise ValueError("Training requires a passed rigid-zero and spring-zero gate for this release")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    env = None
    try:
        import isaacsimenvs  # noqa: F401
        import torch
        from evaluation.week4.test_start_loader import digest
        from .policy import ReferenceController

        base_id = digest(args.base)
        if base_id != protocol["base_checkpoint_sha256"]:
            raise ValueError("Support comparison requires the released official base checkpoint")
        num_envs = args.num_envs if args.mode == "train" else 1
        seed = args.seed if args.mode == "train" else None
        dynamic = args.mode == "train" or args.condition in (ZERO, LEARNED)
        enable_retract = args.mode != "train"
        learner = None
        track_peg_contact = args.mode == "train" or (args.mode == "eval" and args.condition == ZERO)
        if args.mode == "eval" and args.condition == LEARNED:
            learner, track_peg_contact = load_residual_policy(args.residual, base_id, manifest["protocol_sha256"])
        overload = args.overload if args.mode == "train" else None
        env, task = configure(args, dynamic, protocol, num_envs=num_envs, seed=seed,
                              enable_retract=enable_retract, track_peg_contact=track_peg_contact,
                              overload_limits_n=overload["limits_n"] if overload else None)
        if learner is not None:
            learner.to(env.device)
        base = create_base(env, task, args.base)
        controller = ReferenceController(env)
        args.output.mkdir(parents=True, exist_ok=False)
        common = {
            "base_checkpoint_sha256": base_id, "protocol_sha256": manifest["protocol_sha256"],
            "criteria": {**protocol["criteria"], "consecutive_insertion_hold": True,
                         "withdrawal_required": enable_retract},
            "seed": seed, "effective_config": env.cfg.to_dict(),
        }
        if args.mode == "train":
            if not enable_retract:
                common["criteria"]["definition"] = "all_insertion_subgoals"
            common["training_plan"] = {
                "overload": overload,
                "reward_profile": args.reward_profile, "smoothness_weight": args.smoothness_weight,
                "pose_weight": args.pose_weight, "reward_scale": args.reward_scale,
                "requested_gpu_hours": args.gpu_hours, "requested_transitions": args.train_transitions,
                "exploration_std": args.exploration_std, "track_peg_contact": track_peg_contact,
                "num_envs": num_envs, "train_seed": seed, "gate": str(args.gate), "resume": str(args.resume) if args.resume else None,
            }
        write_json(args.output / "config.json", common)
        if args.mode == "train":
            from .ppo import train

            def save(path, checkpoint):
                temp = path.with_suffix(".tmp")
                torch.save({**checkpoint, "base_checkpoint_sha256": base_id, "protocol_sha256": manifest["protocol_sha256"]}, temp)
                temp.replace(path)

            if args.resume:
                resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
                if resumed["base_checkpoint_sha256"] != base_id or resumed["protocol_sha256"] != manifest["protocol_sha256"]:
                    raise ValueError("Resume checkpoint must use the same frozen official base and release")
            with (args.output / "training.jsonl").open("x", encoding="utf-8") as stream:
                def log(record):
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()

                result = train(env, base, controller, args, args.output, started, log, save)
        else:
            rows = []
            with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
                for entry in entries:
                    row = evaluate_episode(env, base, controller, learner, entry, args, protocol)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"{row['initial_state_id']} {row['failure_reason'] or 'success'} ({row['control_steps']})", flush=True)
            result = {
                "condition": args.condition, "residual_checkpoint": str(args.residual) if args.residual else None,
                **summarize(rows),
            }
        write_json(args.output / "result.json", {**result, "base_checkpoint_sha256": base_id,
                   "protocol_sha256": manifest["protocol_sha256"]})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="mode", required=True)
    for mode in ("eval", "train"):
        command = sub.add_parser(mode)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--release", type=Path, default=RELEASE)
        command.add_argument("--base", type=Path, default=OFFICIAL)
        if mode == "eval":
            command.add_argument("--condition", choices=CONDITIONS, required=True)
            command.add_argument("--residual", type=Path)
            command.add_argument("--initial-state-id", help="Evaluate one registered paired start.")
        else:
            command.add_argument("--gate", type=Path, required=True)
            command.add_argument("--reward-profile", choices=("R1", "R2"), default="R1",
                                 help="R2 adds socket pose recovery, reference motion cost and stage-specific contact overload.")
            command.add_argument("--reward-scale", type=float, default=1000.0,
                                 help="Multiply every residual PPO reward term by this factor (default: 1000).")
            command.add_argument("--smoothness-weight", type=float,
                                 help="Unscaled R2 cost per squared millimeter of reference movement (default: 0.01).")
            command.add_argument("--pose-weight", type=float,
                                 help="Unscaled R2 maximum relative socket pose reward per step (default: 0.001).")
            command.add_argument("--overload-weight", type=float,
                                 help="R2 cost per unit of relative force excess (default: 0.001; 0 disables).")
            command.add_argument("--overload-limits-n", type=float, nargs=2,
                                 metavar=("PEG_SOCKET", "LATERAL"),
                                 help="R2 peg-socket total and lateral force limits in N (defaults: 10 5).")
            command.add_argument("--gpu-hours", type=float, default=2.0, choices=(2.0, 3.0, 4.0))
            command.add_argument("--train-transitions", type=int,
                                 help="Stop at this total number of environment transitions, within the GPU-hour budget.")
            command.add_argument("--seed", type=int, default=42000)
            command.add_argument("--num-envs", type=int, default=64)
            command.add_argument("--exploration-std", type=float, default=0.05, choices=(0.05, 0.15))
            command.add_argument("--resume", type=Path)
    return root


def main():
    command = parser()
    args = command.parse_args()
    if args.mode == "eval" and ((args.condition == LEARNED) != (args.residual is not None)):
        command.error("--residual is required only for spring_learned_reference")
    if args.mode == "train":
        if args.reward_profile != "R2" and (args.overload_weight is not None or args.overload_limits_n is not None):
            command.error("overload options require --reward-profile R2")
        limits = args.overload_limits_n or [10.0, 5.0]
        weight = args.overload_weight if args.overload_weight is not None else 0.001
        if not all(isfinite(x) and x > 0 for x in limits) or not isfinite(weight) or weight < 0:
            command.error("overload limits must be finite and positive and weight finite and nonnegative")
        args.overload = {"weight": weight, "limits_n": limits} if args.reward_profile == "R2" and weight else None
        if args.num_envs < 1 or not 42000 <= args.seed <= 42999:
            command.error("training needs positive num-envs and a seed in the reserved 42000–42999 range")
        if args.train_transitions is not None and (
            args.train_transitions <= 0 or args.train_transitions % args.num_envs
        ):
            command.error("--train-transitions must be a positive multiple of --num-envs")
        if not isfinite(args.reward_scale) or args.reward_scale <= 0:
            command.error("--reward-scale must be finite and positive")
        if args.pose_weight is None:
            args.pose_weight = 0.001 if args.reward_profile == "R2" else 0.0
        elif args.reward_profile != "R2" or not isfinite(args.pose_weight) or args.pose_weight < 0:
            command.error("--pose-weight requires R2 and a finite nonnegative weight")
        if args.smoothness_weight is None:
            args.smoothness_weight = 0.01 if args.reward_profile == "R2" else 0.0
        elif args.reward_profile != "R2":
            command.error("--smoothness-weight requires --reward-profile R2")
        elif not isfinite(args.smoothness_weight) or args.smoothness_weight < 0:
            command.error("--smoothness-weight must be finite and nonnegative")
    runtime(args)


if __name__ == "__main__":
    main()
