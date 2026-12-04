import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from evaluation.contact_features import ContactFeatureBuffer, FINGERS
from evaluation.contact_sensor_bridge import acquire_contact_features
from evaluation.support_residual.overload import overload_sample
from evaluation.support_residual.ppo import step_env


class OverloadTests(unittest.TestCase):
    def test_final_insertion_to_withdrawal_under_continuous_load(self):
        # Incoming targets for the last preinsert step, final-goal success step and first withdrawal.
        stage = torch.tensor([0, 1, 2])
        force = torch.tensor([[20., 0., 0.]]).repeat(3, 1)
        axis = torch.tensor([[0., 0., 1.]]).expand_as(force)
        excess, eligible = overload_sample(stage, 1, force, axis, torch.ones(3, dtype=torch.bool),
                                          torch.tensor([10., 5.]), force_valid=torch.ones(len(stage), dtype=torch.bool),
                                          data_fresh=torch.ones(len(stage), dtype=torch.bool),
                                          correct_contact_pair=torch.ones(len(stage), dtype=torch.bool))
        self.assertEqual(eligible.tolist(), [[False, False], [True, True], [False, False]])
        self.assertEqual(excess.tolist(), [[0., 0.], [1., 3.], [0., 0.]])

    def test_phases_pair_validity_and_lateral_direction(self):
        stage = torch.tensor([0, 0, 1, 1, 1, 1, 2])
        n = len(stage)
        force = torch.tensor([[12.0, 16.0, 0.0]]).repeat(n, 1)
        force[4] = torch.nan
        force[5] = torch.tensor([12.0, 0.0, 0.0])
        # Insertion along world X: the 12 N axial component incurs no lateral cost.
        axis = torch.tensor([[1.0, 0.0, 0.0]]).expand(n, -1)
        direction = torch.ones(n, dtype=torch.bool)
        direction[3] = False
        excess, gates = overload_sample(stage, 1, force, axis, direction, torch.tensor([10., 5.]), force_valid=torch.ones(len(stage), dtype=torch.bool),
                                          data_fresh=torch.ones(len(stage), dtype=torch.bool),
                                          correct_contact_pair=torch.ones(len(stage), dtype=torch.bool))
        torch.testing.assert_close(excess, torch.tensor([
            [0, 0], [0, 0], [1, 2.2], [1, 0], [0, 0], [0.2, 0], [0, 0],
        ]))
        self.assertEqual(gates.tolist(), [
            [False, False], [False, False], [True, True], [True, False],
            [False, False], [True, True], [False, False],
        ])

    def test_tu_acquisition_missing_stale_reset_and_recovery(self):
        fingers = ContactFeatureBuffer(2)
        matrix = torch.zeros(2, 1, 1, 3)
        matrix[:, 0, 0, 0] = torch.tensor([20., 0.])
        sensors = {f"p2p_finger_{FINGERS[0]}_peg": SimpleNamespace(data=SimpleNamespace(force_matrix_w=matrix))}
        env = SimpleNamespace(num_envs=2, device="cpu", contact_features=fingers,
                              scene=SimpleNamespace(sensors=sensors), common_step_counter=1, step_dt=1/60)
        acquire_contact_features(env)
        self.assertEqual(fingers.contact_value[:, 0, 0].tolist(), [20., 0.])
        self.assertEqual(fingers.valid[:, 0, 0].tolist(), [True, True])
        fingers.reset([0])
        self.assertEqual(fingers.valid[:, 0, 0].tolist(), [False, True])
        fingers.advance(0.2)
        self.assertFalse(fingers.valid.any())
        env.common_step_counter = 13
        acquire_contact_features(env)
        self.assertEqual(fingers.valid[:, 0, 0].tolist(), [True, True])
        sensors.clear()
        acquire_contact_features(env)
        self.assertFalse(fingers.valid.any())

    def test_terminal_step_uses_pre_reset_rewards_and_single_scaling(self):
        base = Mock()
        obs = torch.zeros(1, 18)
        infos = {"episode_final": {"all_goals_hit": torch.tensor([True])},
                 "socket_pose_score": torch.tensor([0.5]), "overload_excess": torch.tensor([[1., 2.]]),
                 "overload_eligible": torch.tensor([[True, True]])}
        base.wrapped.step.return_value = (obs, None, torch.tensor([True]), infos)
        support = Mock()
        support.reference_step_delta.return_value = torch.tensor([[0.001, 0.0]])
        _, parts, done, gates = step_env(base, obs, support, 0.01, 0.001, 1000., torch.tensor([True]), {"weight": 0.001})
        torch.testing.assert_close(parts, torch.tensor([[1000., 0.5, -10., -1., -2.]]))
        self.assertTrue(done.item())
        self.assertTrue(gates.all())
        # The first contact arrives after an inactive action, even if the final-stage load is high.
        _, parts, _, gates = step_env(base, obs, support, 0., 0., 1000., torch.tensor([False]), {"weight": 0.001})
        self.assertFalse(gates.any())
        self.assertTrue((parts[:, -2:] == 0).all())
        del infos["overload_excess"]
        _, r1, _, _ = step_env(base, obs, support, 0., 0., 1000., torch.tensor([True]))
        torch.testing.assert_close(r1, torch.tensor([[1000., 0., 0.]]))
