"""Pair identity and vector adapter over the Week 4 contact cache.

Normal vector resultants only, in world N. No friction, wrench or contact
position is implied. Fixed pair/finger loops never iterate over environments.
"""
from dataclasses import dataclass

import torch

from evaluation.contact_features import ContactFeatureBuffer, ContactFeatureConfig

PAIR_IDS = ("right_hand_peg", "left_hand_socket", "peg_socket")


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    measured_body: str
    filtered_body: str
    hand_side: str | None = None
    fingers: int = 5

    def __post_init__(self):
        if self.pair_id not in PAIR_IDS or self.fingers not in (1, 5):
            raise ValueError("Explicit supported pair and 1 or 5 channels required")
        if not self.measured_body or not self.filtered_body:
            raise ValueError("Pair identity needs measured and filtered rigid bodies")


class ContactPairBuffer:
    """Each pair exposes the existing (N,1,5) scalar contract plus force_w.

    Unconfigured channels stay invalid, independently of other pairs. The
    peg/socket channel occupies finger slot 0; slots 1..4 are unconfigured.
    sample_time is acquisition time, consume_time is the consumer's sim time.
    """
    def __init__(self, num_envs, specs, *, device="cpu", timeout_s=.1,
                 scene_version="unknown", robot_id="unknown", support_mode="unknown"):
        specs = tuple(specs)
        if len({s.pair_id for s in specs}) != len(specs):
            raise ValueError("Duplicate pair identity")
        self.specs = {s.pair_id: s for s in specs}
        self.caches = {p: ContactFeatureBuffer(num_envs, device=device,
            cfg=ContactFeatureConfig(stale_timeout_s=timeout_s)) for p in PAIR_IDS}
        self.force_w = {p: torch.zeros(num_envs, 1, 5, 3, device=device) for p in PAIR_IDS}
        self.configured = {}
        for pair, cache in self.caches.items():
            mask = torch.zeros_like(cache.valid)
            if pair in self.specs:
                mask[..., :self.specs[pair].fingers] = True
            self.configured[pair] = mask
        self.metadata = dict(scene_version=scene_version, robot_id=robot_id, support_mode=support_mode)

    def update(self, pair_id, force_w, sample_time, *, present=None, sampled=None,
               sample_episode_id=None, measured_body=None, filtered_body=None):
        cache = self.caches[pair_id]
        if force_w.shape != (*cache.shape, 3) or force_w.dtype != torch.float32:
            raise ValueError("force_w must be float32 (N,1,5,3)")
        spec = self.specs.get(pair_id)
        identity_ok = (spec is not None and measured_body == spec.measured_body
                       and filtered_body == spec.filtered_body)
        present = torch.ones_like(cache.valid) if present is None else present
        present = present & self.configured[pair_id] & identity_ok
        sampled = torch.ones_like(cache.valid) if sampled is None else sampled
        previous_time = cache.last_update_s.clone()
        previous_clock = cache._clock_s.clone()
        cache.update(torch.linalg.vector_norm(force_w, dim=-1), sample_time,
                     present=present, sampled=sampled, sample_episode_id=sample_episode_id)
        current = torch.ones_like(cache.valid)
        if sample_episode_id is not None:
            current = (sample_episode_id == cache.episode_id)[:, None, None]
        now = torch.as_tensor(sample_time, device=force_w.device, dtype=torch.float64)
        accepted = (sampled & present & current & torch.isfinite(force_w).all(-1)
                    & torch.isfinite(now) & (now >= previous_time) & (now >= previous_clock))
        self.force_w[pair_id].copy_(torch.where(accepted[..., None], force_w,
                                               self.force_w[pair_id]))

    def consume(self, pair_id, consume_time):
        cache = self.caches[pair_id]
        cache.advance(consume_time)
        out = cache.snapshot()
        spec = self.specs.get(pair_id)
        out.update(self.metadata)
        out.update(contact_pair_id=pair_id, hand_side=spec.hand_side if spec else None,
                   finger_id=("thumb", "index", "middle", "ring", "pinky") if spec and spec.fingers == 5 else None,
                   measured_body=spec.measured_body if spec else None,
                   filtered_body=spec.filtered_body if spec else None,
                   force_frame="world", force_units="N", friction_w=None, torque_w=None)
        out.update(force_w=torch.where(cache.valid[..., None], self.force_w[pair_id], 0.),
                   force_valid=cache.valid.clone(), direction_valid=cache.valid.clone(),
                   contact_valid=cache.valid.clone(), configured=self.configured[pair_id].clone(),
                   sample_time=cache.last_update_s.clone(),
                   consume_time=torch.as_tensor(consume_time, device=cache.valid.device).clone(),
                   env_id=torch.arange(len(cache.episode_id), device=cache.valid.device),
                   contact_pos=None, contact_pos_valid=torch.zeros_like(cache.valid))
        return out

    def reset(self, env_ids):
        for pair, cache in self.caches.items():
            cache.reset(env_ids)
            self.force_w[pair][env_ids] = 0.

    def normalized(self, pair_id, consume_time, *, reference_n=10.):
        """Fixed diagnostic scale: clip(log1p(N)/log1p(10 N),0,1)."""
        import math
        if not math.isfinite(reference_n) or reference_n <= 0:
            raise ValueError("reference_n must be finite positive")
        s = self.consume(pair_id, consume_time)
        return torch.log1p(s["contact_value"]).div(math.log1p(reference_n)).clamp(0, 1)
