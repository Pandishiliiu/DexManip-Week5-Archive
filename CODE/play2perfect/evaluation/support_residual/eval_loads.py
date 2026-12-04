"""Collect final insertion forces with the fixed-start evaluator."""
import torch

from evaluation.support_residual import run

evaluate = run.evaluate_episode


def evaluate_with_loads(env, base, controller, learner, entry, args, protocol, **callbacks):
    from isaaclab.utils.math import quat_apply

    final_stage = []
    forces = []
    axes = []
    validity = []
    insertion_axis = torch.tensor([env._pih_problem.insertion_direction], device=env.device)
    insertion_axis = insertion_axis / insertion_axis.norm(dim=1, keepdim=True)

    def before_step():
        final_stage.append((env._successes[0] == env._num_insertion_goals - 1).clone())

    def capture_step(step, done):
        pairs = getattr(env, "contact_pairs", None)
        if pairs is None:
            forces.append(torch.full((3,), torch.nan, device=env.device))
            validity.append(torch.tensor(False, device=env.device))
        else:
            sample = pairs.consume("peg_socket", env._sim_step_counter * env.physics_dt)
            forces.append(sample["force_w"][0, 0, 0].clone())
            validity.append(sample["force_valid"][0, 0, 0].clone())
        axes.append(quat_apply(env.hole.data.root_quat_w[:1], insertion_axis)[0])

    row = evaluate(env, base, controller, learner, entry, args, protocol,
                   before_step=before_step, on_step=capture_step, **callbacks)
    stage = torch.stack(final_stage)
    force = torch.stack(forces)
    axis = torch.stack(axes)
    valid_source = torch.stack(validity)
    axis_valid = torch.isfinite(axis).all(-1) & ((axis.norm(dim=-1) - 1).abs() < 1e-4)
    lateral = force - (force * axis).sum(dim=1, keepdim=True) * axis
    row["final_insertion_steps"] = int(stage.sum())
    row["final_insertion_load"] = {}
    for name, vectors, limit in (("peg_socket", force, 10.0), ("peg_socket_lateral", lateral, 5.0)):
        load = vectors.norm(dim=1)
        usable = valid_source & (axis_valid if name.endswith("lateral") else True)
        valid = load[stage & usable & torch.isfinite(load)]
        row["final_insertion_load"][name] = {
            "limit_n": limit, "valid_steps": len(valid),
            "peak_n": valid.max().item() if len(valid) else None,
            "overload_steps": int((valid > limit).sum()),
            "excess_n_s": (valid - limit).clamp_min(0).sum().item() * env.step_dt if len(valid) else None,
        }
    return row


if __name__ == "__main__":
    run.evaluate_episode = evaluate_with_loads
    run.main()
