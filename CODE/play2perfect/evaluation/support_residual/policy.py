"""Frozen arm/hand policy and bounded socket-reference actor."""
import math

import torch
from torch import nn

LIMIT_M = 0.01
SPEED_M_S = 0.02
RESIDUAL_OBS_SIZE = 18
EXPLORATION_COEFFICIENT = 50.0  # Existing single-environment SAPG player.


class FrozenBase:
    def __init__(self, player, wrapped, num_envs):
        self.player = player
        self.wrapped = wrapped
        self.num_envs = num_envs
        player.has_batch_dimension = True
        player.model.eval().requires_grad_(False)
        if player.intr_reward_coef_embd is not None:
            player.intr_reward_coef_embd.fill_(EXPLORATION_COEFFICIENT)

    def reset(self):
        self.player.reset()
        if self.player.is_rnn:
            self.player.states = [state[:, :1].expand(-1, self.num_envs, -1).clone()
                                  for state in self.player.states]

    def clear_done(self, done):
        if self.player.is_rnn:
            for state in self.player.states:
                state.masked_fill_(done.reshape(1, -1, 1), 0.0)

    def observation(self, raw_obs, *, wrapped=False):
        if not wrapped:
            raw_obs = self.wrapped._process_obs(raw_obs)
        return self.player.obs_to_torch(raw_obs)

    @torch.no_grad()
    def action(self, observation):
        embedding = self.player.intr_reward_coef_embd
        if embedding is not None:
            observation = torch.cat((observation, embedding), dim=-1)
        return self.player.get_action(observation, is_deterministic=True)


class ReferenceController:
    def __init__(self, env):
        self.env = env
        self.support = getattr(env, "socket_support", None)

    def active_mask(self, observation):
        valid = torch.isfinite(observation).all(dim=-1)
        if self.env.track_peg_contact:
            if hasattr(self.env, "contact_pairs"):
                sample = self.env.contact_pairs.consume("peg_socket", self.env._sim_step_counter * self.env.physics_dt)
                valid &= sample["force_valid"][:, 0, 0]
            before_withdrawal = self.env._successes < self.env.env_max_goals
            return valid & self.env.contact_seen & self.env.contact_sample_valid & before_withdrawal
        return valid

    def command(self, offset_m, active=None):
        if self.support is None:
            if torch.any(offset_m != 0):
                raise ValueError("Rigid fixture accepts only zero reference")
        else:
            if active is not None:
                offset_m = torch.where(active[:, None], offset_m, 0.0)
            self.support.set_reference_offset_world_xy(offset_m)
        return offset_m

    def observation(self):
        """Build the residual observation from world-frame task and support state."""
        from isaaclab.utils.math import quat_box_minus

        env, support = self.env, self.support
        socket = support.hole.data
        nominal = support.nominal_pose_w

        position_error = (socket.root_pos_w - nominal[:, :3]) / LIMIT_M
        orientation_error = quat_box_minus(socket.root_quat_w, nominal[:, 3:])
        insertion_progress = env._successes.float() / env.env_max_goals.clamp_min(1)
        hold_progress = env._near_goal_steps.float() / env.cfg.termination.success_steps
        progress = torch.stack((insertion_progress, hold_progress.clamp(0.0, 1.0)), dim=-1)

        features = torch.cat((
            position_error,
            orientation_error,
            progress,
            socket.root_lin_vel_w / 0.1,
            socket.root_ang_vel_w,
            support.applied_xy / LIMIT_M,
            support.desired_xy / LIMIT_M,
        ), dim=-1)
        return torch.where(torch.isfinite(features), features.clamp(-10.0, 10.0), features)


class ResidualPolicy(nn.Module):
    def __init__(self, obs_size, exploration_std):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 2),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1),
        )
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.exploration_std = float(exploration_std)

    def forward(self, observations):
        return self.actor(observations), self.critic(observations).squeeze(-1)

    def log_probability(self, mean, latent):
        delta = (latent - mean) / self.exploration_std
        return (-0.5 * delta.square() - math.log(self.exploration_std * math.sqrt(2 * math.pi))).sum(-1)

    def sample(self, observation, generator):
        mean, value = self(observation)
        latent = mean + self.exploration_std * torch.randn(
            mean.shape, device=mean.device, dtype=mean.dtype, generator=generator
        )
        # PPO evaluates the same pre-tanh sample, so the fixed Jacobian cancels in the ratio.
        return latent, self.log_probability(mean, latent), value

    def offset(self, observation):
        mean = self.actor(observation)
        return LIMIT_M * mean.tanh()
