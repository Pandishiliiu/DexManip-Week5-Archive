"""PPO for the two support coordinates. The backbone is never in the optimizer."""
from __future__ import annotations

import time

import torch

from .policy import LIMIT_M, RESIDUAL_OBS_SIZE, ResidualPolicy
from .overload import OVERLOAD_TERMS

HORIZON = 32
GAMMA = 0.99
GAE_LAMBDA = 0.95


def advantages(rewards, values, dones, bootstrap):
    result = torch.empty_like(rewards)
    next_advantage = torch.zeros_like(bootstrap)
    next_value = bootstrap
    for index in range(len(values) - 1, -1, -1):
        alive = (~dones[index]).float()
        delta = rewards[index] + GAMMA * alive * next_value - values[index]
        next_advantage = delta + GAMMA * GAE_LAMBDA * alive * next_advantage
        result[index] = next_advantage
        next_value = values[index]
    return result, result + values


def optimize(model, optimizer, samples, generator, active=None):
    observations, latent, old_log_prob, targets, advantage = samples
    if active is None:
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    else:
        count = active.sum().clamp_min(1)
        mean = (advantage * active).sum() / count
        centered = (advantage - mean) * active
        advantage = centered / (centered.square().sum() / count).sqrt().clamp_min(1e-8)
    stats = []
    for _ in range(4):
        indices = torch.randperm(len(targets), device=targets.device, generator=generator)
        for batch in indices.split(512):
            mean, value = model(observations[batch])
            ratio = (model.log_probability(mean, latent[batch]) - old_log_prob[batch]).exp()
            objective = torch.minimum(ratio * advantage[batch], ratio.clamp(0.9, 1.1) * advantage[batch])
            actor_loss = (-objective.mean() if active is None else
                          -objective.sum() / active[batch].sum().clamp_min(1))
            value_loss = (value - targets[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (actor_loss + 0.5 * value_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.append(torch.stack((actor_loss.detach(), value_loss.detach())))
    return torch.stack(stats).mean(0).tolist()


def step_env(base, observation, support, smoothness_weight, pose_weight, reward_scale, active, overload=None):
    smoothness_reward = 0.0
    if smoothness_weight:
        # Measure the limited reference movement for this step before any reset.
        step_xy_mm = support.reference_step_delta() * 1000.0
        smoothness_reward = -reward_scale * smoothness_weight * step_xy_mm.square().sum(dim=-1)
    obs, _, done, infos = base.wrapped.step(base.action(observation))
    done = done.reshape(-1).to(device=observation.device, dtype=torch.bool)
    # The environment captures the insertion result before resetting terminal slots.
    inserted = infos["episode_final"]["all_goals_hit"].reshape(-1).to(
        device=observation.device, dtype=torch.bool
    )
    insertion_reward = reward_scale * (done & inserted).float()
    pose_reward = torch.zeros_like(insertion_reward)
    if pose_weight:
        score = infos["socket_pose_score"].reshape_as(insertion_reward).to(insertion_reward.device)
        pose_reward = reward_scale * pose_weight * torch.where(active, score, 0.0)
    components = torch.stack((
        insertion_reward, pose_reward, torch.zeros_like(insertion_reward) + smoothness_reward,
    ), dim=-1)
    eligible = None
    if overload:
        # active is sampled before the action. A first contact during this step
        # can enable the next command, but cannot be attributed to this one.
        eligible = infos["overload_eligible"].to(components.device) & active[:, None]
        excess = torch.where(eligible, infos["overload_excess"].to(components.device), 0.0)
        penalty = -reward_scale * overload["weight"] * excess
        components = torch.cat((components, penalty), dim=1)
    base.clear_done(done)
    return base.observation(obs, wrapped=True), components, done, eligible


def train(env, base, reference, args, output, started, log, save):
    seed = args.seed
    torch.manual_seed(seed)
    base.reset()
    observation = base.observation(base.wrapped.reset(), wrapped=True)
    model = ResidualPolicy(RESIDUAL_OBS_SIZE, args.exploration_std).to(env.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    generator = torch.Generator(device=env.device).manual_seed(seed)
    model_args = {"obs_size": RESIDUAL_OBS_SIZE, "exploration_std": args.exploration_std}
    update = steps = 0
    elapsed_before = 0.0
    start_actor = {name: value.clone() for name, value in model.actor.state_dict().items()}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not checkpoint.get("track_peg_contact") or "model.0.weight" in checkpoint["model"]:
            raise ValueError("Start a new run for the separate MLPs and shared contact protocol")
        if checkpoint.get("reward_profile") != args.reward_profile:
            raise ValueError(f"Resume requires a checkpoint trained with reward profile {args.reward_profile}")
        if checkpoint.get("reward_scale", 1.0) != args.reward_scale:
            raise ValueError("Resume requires the original --reward-scale (1 for unscaled checkpoints)")
        if checkpoint.get("smoothness_weight", 0.0) != args.smoothness_weight:
            raise ValueError("Resume requires the same smoothness weight")
        if checkpoint.get("pose_weight", 0.0) != args.pose_weight:
            raise ValueError("Resume requires the same relative socket pose reward weight")
        if checkpoint.get("overload") != args.overload:
            raise ValueError("Resume requires the same overload settings (use --overload-weight 0 for legacy R2)")
        if checkpoint["model_args"]["obs_size"] != RESIDUAL_OBS_SIZE:
            raise ValueError(f"Start a new training run for the {RESIDUAL_OBS_SIZE}-feature residual observation")
        if (checkpoint["model_args"], checkpoint["seed"], checkpoint["num_envs"]) != (
            model_args, seed, env.num_envs
        ):
            raise ValueError("Resume requires the same exploration scale, seed and number of environments")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator_state"])
        update, steps = checkpoint["update"], checkpoint["transitions"]
        elapsed_before = checkpoint["gpu_wall_s"]
        start_actor = {name: value.to(env.device) for name, value in checkpoint["initial_actor"].items()}
    target = args.gpu_hours * 3600.0
    deadline = started + target - elapsed_before
    checkpoint_path = output / "checkpoint.pth"

    def checkpoint():
        elapsed = elapsed_before + time.perf_counter() - started
        payload = {
            "overload": args.overload,
            "model_args": model_args, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "reward_profile": args.reward_profile, "smoothness_weight": args.smoothness_weight,
            "pose_weight": args.pose_weight, "reward_scale": args.reward_scale, "track_peg_contact": True,
            "generator_state": generator.get_state(), "seed": seed, "num_envs": env.num_envs,
            "update": update, "transitions": steps, "gpu_wall_s": elapsed, "initial_actor": start_actor,
        }
        save(checkpoint_path, payload)

    # Reserve time for the final save. Do not start another simulated step on expiry.
    while time.perf_counter() < deadline - 30 and (args.train_transitions is None or steps < args.train_transitions):
        rollout_obs, rollout_latent, log_probs, values, rewards, dones = [], [], [], [], [], []
        active_steps, reward_parts, missing_steps, no_contact_ends = [], [], [], []
        overload_gates, overload_stages = [], []
        finger_values, finger_valid = [], []
        with torch.no_grad():
            for _ in range(HORIZON):
                if time.perf_counter() >= deadline - 30:
                    break
                if args.train_transitions is not None and steps + len(values) * env.num_envs >= args.train_transitions:
                    break
                residual_obs = reference.observation()
                active = reference.active_mask(residual_obs)
                valid_obs = torch.isfinite(residual_obs).all(dim=-1)
                residual_obs = torch.where(valid_obs[:, None], residual_obs, 0.0)
                latent, log_prob, value = model.sample(residual_obs, generator)
                active_steps.append(active)
                reference.command(LIMIT_M * latent.tanh(), active)
                observation, components, done, eligible = step_env(
                    base, observation, reference.support, args.smoothness_weight, args.pose_weight,
                    args.reward_scale, active, args.overload,
                )
                reward_parts.append(components)
                if args.overload:
                    overload_gates.append(eligible)
                    overload_stages.append(env.extras["overload_stage"])
                    finger_values.append(env.extras["finger_value_env0"])
                    finger_valid.append(env.extras["finger_valid_env0"])
                missing_steps.append(~valid_obs | ~env.extras["socket_contact_sample_valid"])
                no_contact_ends.append(done & ~env.extras["socket_contact_seen"])
                rollout_obs.append(residual_obs)
                rollout_latent.append(latent)
                log_probs.append(log_prob)
                values.append(value)
                rewards.append(components.sum(dim=-1))
                dones.append(done)
            if not values:
                break
            residual_obs = reference.observation()
            valid_obs = torch.isfinite(residual_obs).all(dim=-1)
            bootstrap = model.critic(torch.where(valid_obs[:, None], residual_obs, 0.0)).squeeze(-1)
            advantage, targets = advantages(
                torch.stack(rewards), torch.stack(values), torch.stack(dones), bootstrap
            )
        actor_loss, value_loss = optimize(
            model, optimizer,
            (torch.cat(rollout_obs), torch.cat(rollout_latent), torch.cat(log_probs), targets.flatten(),
             advantage.flatten()), generator, active=torch.cat(active_steps),
        )
        steps += len(values) * env.num_envs
        update += 1
        names = ["insertion", "pose", "smoothness"]
        overload_log = {}
        if args.overload:
            names.extend(f"{name}_overload" for name in OVERLOAD_TERMS)
            gates = torch.stack(overload_gates)
            stage = torch.stack(overload_stages)
            eligible_counts = gates.sum(dim=(0, 1)).tolist()
            overload_log["eligible_env_steps"] = dict(zip(OVERLOAD_TERMS, eligible_counts))
            # One env's aligned time series per rollout; reduce the full batch above.
            sample = torch.stack(reward_parts)[:, 0].T.tolist()
            overload_log["reward_trace_env0"] = {
                "stage": stage[:, 0].tolist(), "done": torch.stack(dones)[:, 0].tolist(),
                "residual_active": torch.stack(active_steps)[:, 0].tolist(),
                "finger_peg": {"contact_value": torch.stack(finger_values).tolist(),
                               "valid": torch.stack(finger_valid).tolist()},
                "eligible": dict(zip(OVERLOAD_TERMS, gates[:, 0].T.tolist())),
                "reward": dict(zip(names, sample)),
            }
        means = torch.cat(reward_parts).mean(dim=0).tolist()
        log({
            "update": update, "transitions": steps, "actor_loss": actor_loss, "value_loss": value_loss,
            **{f"{name}_reward_per_control_step": value for name, value in zip(names, means)},
            **overload_log,
            "residual_active_fraction": torch.cat(active_steps).float().mean().item(),
            "missing_sample_steps": torch.cat(missing_steps).sum().item(),
            "episodes_ended_without_contact": torch.cat(no_contact_ends).sum().item(),
            "reward_per_control_step": torch.cat(rewards).mean().item(),
            "gpu_wall_s": elapsed_before + time.perf_counter() - started,
        })
        if update == 1 or update % 20 == 0:
            checkpoint()

    checkpoint()
    changed = max(
        (value - start_actor[name]).abs().max().item() for name, value in model.actor.state_dict().items()
    )
    return {
        "overload": args.overload,
        "reward_profile": args.reward_profile, "smoothness_weight": args.smoothness_weight,
        "pose_weight": args.pose_weight, "reward_scale": args.reward_scale,
        "requested_gpu_hours": args.gpu_hours, "requested_transitions": args.train_transitions,
        "actual_gpu_hours": (elapsed_before + time.perf_counter() - started) / 3600.0,
        "updates": update, "transitions": steps, "max_actor_parameter_change": changed,
        "stop_reason": (
            "transition_target" if args.train_transitions is not None and steps >= args.train_transitions
            else "gpu_time_budget"
        ),
        "checkpoint": checkpoint_path.name,
    }
