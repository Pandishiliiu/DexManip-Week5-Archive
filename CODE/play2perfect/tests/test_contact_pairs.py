"""Algorithmic CPU/GPU tests; these are not physical sensor acceptance."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.contact_pairs import ContactPairBuffer, PairSpec
from evaluation.support_residual.overload import overload_sample


@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def pairs(request):
    return ContactPairBuffer(2, [PairSpec("right_hand_peg", "tips", "peg", "right"),
        PairSpec("peg_socket", "socket", "peg", fingers=1)], device=request.param)


def acquire(pairs, t=0., value=20., **kw):
    raw = torch.zeros_like(pairs.force_w["peg_socket"])
    raw[:, 0, 0, 0] = value
    pairs.update("peg_socket", raw, t, measured_body="socket", filtered_body="peg", **kw)
    return pairs.consume("peg_socket", t)


def gate(s, direction=None, stage=None):
    force = s["force_w"][:, 0, 0]
    n = len(force)
    axis = torch.zeros_like(force); axis[:, 2] = 1
    yes = torch.ones(n, dtype=torch.bool, device=force.device)
    return overload_sample(torch.ones(n, device=force.device) if stage is None else stage, 1,
        force, axis, yes if direction is None else direction, force.new_tensor([10., 5.]),
        force_valid=s["force_valid"][:, 0, 0], data_fresh=s["age_s"][:, 0, 0] <= .1,
        correct_contact_pair=s["configured"][:, 0, 0])


def test_real_zero_is_valid_but_missing_pair_is_not(pairs):
    s = acquire(pairs, value=0.)
    assert s["valid"][:, 0, 0].all() and not s["contact_mask"].any()
    assert gate(s)[1].all() and not gate(s)[0].any()
    assert not pairs.consume("left_hand_socket", 0.)["valid"].any()
    assert not s["valid"][..., 1:].any()


def test_wrong_object_does_not_refresh(pairs):
    raw = torch.ones_like(pairs.force_w["peg_socket"])
    pairs.update("peg_socket", raw, 0., measured_body="socket", filtered_body="table")
    assert not pairs.consume("peg_socket", 0.)["valid"].any()


def test_missing_nonfinite_stale_recovery(pairs):
    s = acquire(pairs)
    assert gate(s)[0].gt(0).all()
    present = torch.ones_like(s["valid"]); present[0, 0, 0] = False
    s = acquire(pairs, .01, present=present)
    assert not gate(s)[1][0].any() and gate(s)[1][1].all()
    s = acquire(pairs, .02, value=float("nan"))
    assert not gate(s)[1].any() and torch.isfinite(s["force_w"]).all()
    acquire(pairs, .03)
    s = pairs.consume("peg_socket", .14)
    assert not gate(s)[1].any() and s["age_s"][:, 0, 0].gt(.1).all()
    assert gate(acquire(pairs, .15))[1].all()


def test_partial_reset_late_episode_and_recovery(pairs):
    before = acquire(pairs)
    episode = before["episode_id"].clone()
    pairs.reset([0])
    after = pairs.consume("peg_socket", 0.)
    for key in ("force_w", "valid", "episode_id", "age_s"):
        torch.testing.assert_close(before[key][1], after[key][1])
    assert not after["valid"][0].any()
    s = acquire(pairs, .01, sample_episode_id=episode)
    assert not s["valid"][0].any() and s["valid"][1, 0, 0]
    assert acquire(pairs, .02)["valid"][:, 0, 0].all()


def test_stage_and_direction_are_separate(pairs):
    s = acquire(pairs)
    no = torch.zeros(2, dtype=torch.bool, device=s["valid"].device)
    assert gate(s, direction=no)[1].tolist() == [[True, False], [True, False]]
    assert not gate(s, stage=no)[1].any()


def test_finite_fill_without_metadata_fails_closed(pairs):
    s = acquire(pairs)
    f = s["force_w"][:, 0, 0]
    excess, eligible = overload_sample(f[:, 0], 20., f, f / 20.,
        torch.ones(2, dtype=torch.bool, device=f.device), f.new_tensor([10., 5.]))
    assert not eligible.any() and not excess.any()


def test_fixed_normalization_is_finite_and_bounded(pairs):
    acquire(pairs, value=1e6)
    z = pairs.normalized("peg_socket", 0.)
    assert z.max() == 1 and z.min() == 0 and torch.isfinite(z).all()
