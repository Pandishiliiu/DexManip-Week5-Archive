"""Stage-gated overload costs for the tight insertion support task."""

import torch


OVERLOAD_TERMS = ("peg_socket", "peg_socket_lateral")


def overload_sample(stage, final_stage, socket_force_w, insertion_axis_w, direction_valid, limits_n,
                    *, force_valid=None, data_fresh=None, correct_contact_pair=None):
    """Return relative excess above each limit and the corresponding eligibility."""
    inserting = stage == final_stage
    socket_load = socket_force_w.norm(dim=1)
    # Finite fill values cannot establish sensor availability. Missing metadata
    # fails closed; a real, fresh zero force remains eligible with zero excess.
    disabled = torch.zeros_like(inserting)
    socket_valid = (torch.isfinite(socket_load)
                    & (disabled if force_valid is None else force_valid)
                    & (disabled if data_fresh is None else data_fresh)
                    & (disabled if correct_contact_pair is None else correct_contact_pair))
    axis_valid = (torch.isfinite(insertion_axis_w).all(dim=1)
                  & ((insertion_axis_w.norm(dim=1) - 1.).abs() < 1e-4))
    axial_force = (socket_force_w * insertion_axis_w).sum(dim=1, keepdim=True)
    lateral_load = (socket_force_w - axial_force * insertion_axis_w).norm(dim=1)

    eligible = torch.stack((
        inserting & socket_valid,
        inserting & socket_valid & direction_valid & axis_valid & torch.isfinite(lateral_load),
    ), dim=1)
    loads = torch.stack((socket_load, lateral_load), dim=1)
    excess = (loads / limits_n - 1.0).clamp_min(0.0)
    return torch.where(eligible, excess, 0.0), eligible
