"""Opt-in dynamic support. Original rigid task and its cfg remain the baseline."""

import torch
from isaaclab.utils.math import quat_apply, quat_box_minus, quat_mul

from .precise_assembly_env import PreciseAssemblyEnv
from .scene_utils import setup_scene
from .socket_support import SocketSupport, validate_support_cfg


def socket_pose_error(pose, nominal):
    """Dimensionless root-pose distance: 1 mm translation or 1 degree rotation."""
    translation = (pose[:, :3] - nominal[:, :3]) * 1000.0
    rotation = torch.rad2deg(quat_box_minus(pose[:, 3:], nominal[:, 3:]))
    return torch.cat((translation, rotation), dim=-1).norm(dim=-1)


class SpringSocketEnv(PreciseAssemblyEnv):
    def __init__(self, cfg, render_mode=None, *, track_peg_contact=False, overload_limits_n=None, **kwargs):
        self.track_peg_contact = track_peg_contact or overload_limits_n is not None
        self.overload_limits_n = overload_limits_n
        validate_support_cfg(cfg.socket_support)
        pih = cfg.precise_assembly
        if pih.problem != "tight_insertion" or pih.goal_mode not in ("preInsertAndFinal", "finalGoalOnly"):
            raise ValueError("Week4 dynamic profile supports tight_insertion preInsertAndFinal/finalGoalOnly only")
        if pih.random_goal_fraction != 0:
            raise ValueError("Random goals need an explicit binding contract; unsupported in dynamic profile")
        self._support_ready = False
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self.socket_support = SocketSupport(self)
        if self.track_peg_contact:
            self.contact_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.contact_sample_valid = torch.zeros_like(self.contact_seen)
            self.first_contact_pose = self.socket_support.nominal_pose_w.clone()
            self._substeps_started = 0
        if self.track_peg_contact:
            from evaluation.contact_pairs import ContactPairBuffer, PairSpec
            sensor = self.scene.sensors["peg_socket_contact"]
            self.contact_pairs = ContactPairBuffer(self.num_envs, [PairSpec(
                "peg_socket", sensor.cfg.prim_path, sensor.cfg.filter_prim_paths_expr[0], fingers=1)],
                device=self.device, scene_version="kuka-sharpa-tight-insertion",
                robot_id="kuka-left-sharpa", support_mode="spring")
        if overload_limits_n is not None:
            self.overload_limits_n = torch.tensor(overload_limits_n, device=self.device)
            direction = torch.tensor(self._pih_problem.insertion_direction, device=self.device)
            self._insertion_axis = direction / direction.norm()
        self._support_ready = True

    def _setup_scene(self):
        setup_scene(self, dynamic_socket=True, track_peg_contact=self.track_peg_contact)

    def _reset_peg_episode(self, env_ids, initial_state=None):
        super()._reset_peg_episode(env_ids, initial_state)
        if self._support_ready:
            self.socket_support.reset(env_ids)
            if self.track_peg_contact:
                self.contact_seen[env_ids] = False
                self.contact_sample_valid[env_ids] = False
                self.first_contact_pose[env_ids] = self.socket_support.nominal_pose_w[env_ids]
            self._refresh_socket_target(env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        if self.track_peg_contact:
            self._substeps_started = 0
            self._score_pose_this_step = (
                self.contact_seen & self.contact_sample_valid & (self._successes < self.env_max_goals)
            )
        self.socket_support.advance_reference()

    def _apply_action(self):
        super()._apply_action()
        if self._support_ready:
            if self.track_peg_contact:
                if self._substeps_started:
                    self._capture_contact()
                self._substeps_started += 1
            self.socket_support.apply()

    def _capture_contact(self):
        # Read the completed physics substep, before the next substep or auto-reset.
        sensor = self.scene.sensors.get("peg_socket_contact")
        matrix = sensor.data.force_matrix_w if sensor is not None else None
        pose = self.hole.data.root_state_w[:, :7]
        # One socket body filtered to one peg body; a missing reading stays unknown.
        if matrix is None:
            forces = torch.full_like(pose[:, :3], torch.nan)
        elif matrix.shape == (self.num_envs, 1, 1, 3):
            forces = matrix[:, 0, 0, :]
        else:
            raise ValueError(f"Expected one socket body filtered to one peg, got {matrix.shape}")
        if not getattr(self, "pair_processing_enabled", True):
            # Matched-sensor benchmark only. All R2 pair terms fail closed below.
            self.contact_sample_valid = torch.isfinite(forces).all(dim=1) & torch.isfinite(pose).all(dim=1)
            touching = self.contact_sample_valid & forces.ne(0).any(dim=1)
            first = touching & ~self.contact_seen
            self.first_contact_pose.copy_(torch.where(first[:, None], pose, self.first_contact_pose))
            self.contact_seen |= touching
            return forces
        now = self._sim_step_counter * self.physics_dt
        raw = torch.zeros(self.num_envs, 1, 5, 3, device=self.device)
        raw[:, 0, 0] = forces
        present = torch.zeros(self.num_envs, 1, 5, dtype=torch.bool, device=self.device)
        present[:, 0, 0] = matrix is not None
        sampled = torch.ones_like(present)
        sample_episode = self.contact_pairs.caches["peg_socket"].episode_id.clone()
        self.contact_pair_raw_w = raw.clone()
        injection = getattr(self, "contact_pair_fault_injector", None)
        if injection is not None:
            raw, sampled, present, sample_episode = injection(
                raw, sampled, present, sample_episode, now)
        if getattr(self, "record_episode_diagnostics", False):
            self.contact_pair_input_w = raw.clone()
            self.contact_pair_input_present = present.clone()
            self.contact_pair_input_sampled = sampled.clone()
            self.contact_pair_input_episode = sample_episode.clone()
        spec = self.contact_pairs.specs["peg_socket"]
        self.contact_pairs.update("peg_socket", raw, now, sampled=sampled,
            present=present, sample_episode_id=sample_episode,
            measured_body=spec.measured_body, filtered_body=spec.filtered_body)
        sample = self.contact_pairs.consume("peg_socket", now)
        self.contact_sample_valid = sample["force_valid"][:, 0, 0] & torch.isfinite(pose).all(dim=1)
        forces = sample["force_w"][:, 0, 0]
        touching = self.contact_sample_valid & forces.ne(0).any(dim=1)
        first = touching & ~self.contact_seen
        self.first_contact_pose.copy_(torch.where(
            first[:, None], pose, self.first_contact_pose
        ))
        self.contact_seen |= touching
        return forces

    def _record_overload(self, force_w):
        from evaluation.support_residual.overload import overload_sample
        if not getattr(self, "pair_processing_enabled", True):
            self.extras["overload_excess"] = torch.zeros(self.num_envs,2,device=self.device)
            self.extras["overload_eligible"] = torch.zeros(self.num_envs,2,dtype=torch.bool,device=self.device)
            self.extras["overload_stage"] = self._successes.clone()
            return

        # Week4 finger diagnostics are independent from peg/socket reward validity.
        if self.contact_features is None:
            self.extras["finger_value_env0"] = torch.zeros(5, device=self.device)
            self.extras["finger_valid_env0"] = torch.zeros(5, dtype=torch.bool, device=self.device)
        else:
            self.extras["finger_value_env0"] = self.contact_features.contact_value[0, 0].clone()
            self.extras["finger_valid_env0"] = self.contact_features.valid[0, 0].clone()
        sample = self.contact_pairs.consume("peg_socket", self._sim_step_counter * self.physics_dt)
        quat = self.hole.data.root_quat_w
        quat_norm = quat.norm(dim=1, keepdim=True)
        axis_w = quat_apply(quat / quat_norm, self._insertion_axis.expand_as(force_w).contiguous())
        direction_valid = ((quat_norm[:, 0] - 1).abs() < 1e-4) & torch.isfinite(axis_w).all(dim=1)
        # The parent advances successes after this capture, including on terminal steps.
        stage = self._successes.clone()
        direction_injection = getattr(self, "contact_pair_direction_injector", None)
        if direction_injection is not None:
            direction_valid = direction_injection(direction_valid)
        excess, eligible = overload_sample(
            stage, self._num_insertion_goals - 1,
            force_w, axis_w, direction_valid, self.overload_limits_n,
            force_valid=sample["force_valid"][:, 0, 0],
            data_fresh=sample["age_s"][:, 0, 0] <= self.contact_pairs.caches["peg_socket"].cfg.stale_timeout_s,
            correct_contact_pair=sample["configured"][:, 0, 0],
        )
        self.extras["overload_excess"] = excess
        self.extras["overload_eligible"] = eligible
        self.extras["overload_stage"] = stage
        self.extras["overload_direction_valid"] = direction_valid.clone()

    def _refresh_socket_target(self, env_ids=None):
        ids = self.socket_support.ids if env_ids is None else env_ids
        position_w = self.hole.data.root_pos_w[ids]
        quaternion_w = self.hole.data.root_quat_w[ids]
        self.hole_pos[ids] = position_w - self.scene.env_origins[ids]
        self.hole_quat_wxyz[ids] = quaternion_w
        # Clamp rather than modulo: after insertion, withdrawal still requires
        # the peg to remain at the FINAL target, now following the actual socket.
        stage = self._successes[ids].clamp(0, self._num_insertion_goals - 1).long()
        goal_position = position_w + quat_apply(quaternion_w, self._insert_pos_rel[stage])
        goal_quaternion = quat_mul(quaternion_w, self._insert_quat_wxyz[stage])
        self.goal_viz.write_root_pose_to_sim(torch.cat((goal_position, goal_quaternion), dim=-1), env_ids=ids)
        self.goal_viz.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=self.device), env_ids=ids)

    def _write_goal_pose(self, env_ids, is_first_goal=False):
        if self._support_ready:
            self._refresh_socket_target(env_ids)
        else:
            super()._write_goal_pose(env_ids, is_first_goal)

    def _get_dones(self):
        # No call to compute_intermediate_values here: the parent calls it once,
        # updating the existing consecutive count/reward caches exactly once.
        if self._support_ready:
            self._refresh_socket_target()
            if self.track_peg_contact:
                force_w = self._capture_contact()
                if self.overload_limits_n is not None:
                    self._record_overload(force_w)
                nominal = self.socket_support.nominal_pose_w
                baseline = socket_pose_error(self.first_contact_pose, nominal)
                current = socket_pose_error(self.hole.data.root_state_w[:, :7], nominal)
                self.extras["socket_pose_score"] = torch.where(
                    self._score_pose_this_step & self.contact_sample_valid,
                    torch.tanh(baseline - current), 0.0,
                )
                self.extras["socket_contact_seen"] = self.contact_seen.clone()
                self.extras["socket_contact_sample_valid"] = self.contact_sample_valid.clone()
        return super()._get_dones()

    def _get_observations(self):
        if self._support_ready:
            self._refresh_socket_target()
        return super()._get_observations()
