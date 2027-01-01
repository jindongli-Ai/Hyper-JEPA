"""Audit and run the public ProWorld Cube evaluator without changing its policy.

STABLEWM_HOME must contain ogbench/cube_single_expert.h5 and the p01/
directory created by proworld_probe.py. Keep outputs private. The run uses
the public weights, whose training task and seed are not identified.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def binding(env, info, i):
    data = env._data
    idx = env._cube_target_mocap_ids[0]
    for name, value in (("qpos", data.qpos), ("qvel", data.qvel),
                        ("goal_privileged_block_0_pos", data.mocap_pos[idx]),
                        ("goal_privileged_block_0_quat", data.mocap_quat[idx])):
        expected = np.asarray(info[name][i, -1]).reshape(-1)
        np.testing.assert_allclose(value, expected, atol=1e-6, rtol=0, err_msg=name)
    return data.mocap_pos[idx].copy()


def distances(envs, goals):
    xyz = np.stack([env._data.joint("object_joint_0").qpos[:3] for env in envs])
    current = np.stack([env._data.mocap_pos[env._cube_target_mocap_ids[0]] for env in envs])
    np.testing.assert_array_equal(current, goals)
    return np.linalg.norm(xyz - goals, axis=1)


def audit(ev, original, world, dataset, out, seed, **kwargs):
    episodes = np.asarray(kwargs["episodes_idx"], dtype=int)
    starts = np.asarray(kwargs["start_steps"], dtype=int)
    n = len(starts)
    envs = [e.unwrapped for e in ev._get_unwrapped_envs(world)]
    require(len(envs) == n == world.num_envs, "vector environment count")
    budget = int(kwargs["eval_budget"])
    require(budget == 50 and kwargs["goal_offset_steps"] == 25, "budget")
    steps = []
    hit = []
    seen = {}
    real_step = world.step
    t0 = time.monotonic()

    def step():
        if not steps:
            info = world.infos
            goals = np.stack([binding(e, info, i) for i, e in enumerate(envs)])
            offsets = np.asarray(info["goal_step_idx"]).reshape(n) - starts
            np.testing.assert_array_equal(np.asarray(info["step_idx"]).reshape(n), starts)
            np.testing.assert_array_equal(offsets, np.full(n, 24))
            seen["goals"] = goals
            seen["initial"] = distances(envs, goals)
            print("Verified reset and goal binding", n, "offsets", np.unique(offsets),
                  "initial hits", int((seen["initial"] <= 0.04).sum()), flush=True)
        real_step()
        d = distances(envs, seen["goals"])
        terminated = np.array(world.terminateds, dtype=bool, copy=True)
        require(np.isfinite(d).all() and terminated.shape == (n,), "rollout")
        steps.append(d)
        hit.append(terminated)
        if len(steps) in (1, 25, 26, 50):
            print("Completed", len(steps), "steps in", round(time.monotonic() - t0, 2),
                  "s, first hits so far", int(np.any(hit, axis=0).sum()), flush=True)

    world.step = step
    try:
        metrics = original(world, dataset, **kwargs)
    finally:
        world.step = real_step
    require(len(steps) == budget, "incomplete evaluation")
    success = np.any(hit, axis=0)
    np.testing.assert_array_equal(success, metrics["episode_successes"])
    first = np.where(success, np.argmax(hit, axis=0) + 1, -1)
    np.testing.assert_array_equal(first[success], np.asarray(metrics["first_terminated_steps"])[success])
    near = seen["initial"] <= 0.04
    mismatches = int(np.count_nonzero(np.array(hit) != (np.array(steps) <= 0.04)))
    require(np.isclose(100 * success.mean(), metrics["success_rate"]), "success rate")
    np.savez(out / "cases.npz", episodes=episodes, starts=starts, initial=seen["initial"],
             goals=seen["goals"], distances=steps, terminated=hit, first=first)
    summary = dict(seed=seed, weight="public", count=n, successes=int(success.sum()),
                   initial_hits=int(near.sum()), successes_from_far=int(success[~near].sum()),
                   count_from_far=int((~near).sum()), distinct_episodes=len(set(episodes)),
                   distinct_windows=len(set(zip(episodes, starts))), goal_delta=24,
                   termination_mismatches=mismatches, seconds=round(time.monotonic() - t0, 2))
    print("AUDIT", json.dumps(summary), flush=True)
    require(not mismatches, "MuJoCo and termination flags disagree")
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, choices=(2, 50), default=50)
    args = parser.parse_args()
    src = args.src.resolve()
    sys.path.insert(0, str(src))
    import hydra
    import eval_hyperbolic as ev

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(src / "config/eval")):
        cfg = hydra.compose(config_name="hyperbolic_cube", overrides=[
            "policy=p01/public", "solver.device=cuda", f"seed={args.seed}",
            f"eval.num_eval={args.count}"])
    cfg.output.filename = str(out / "author.txt")
    require(cfg.checkpoint.strict and cfg.checkpoint.force_rebuild, "checkpoint mode")
    require(cfg.eval.dataset_name == "ogbench/cube_single_expert", "dataset")
    s, plan = cfg.solver, cfg.plan_config
    require((s.batch_size, s.num_samples, s.n_steps, s.topk, s.seed) ==
            (1, 300, 30, 30, args.seed), "CEM")
    require((plan.horizon, plan.receding_horizon, plan.action_block) == (5, 5, 5), "horizon")
    original = ev.evaluate_from_dataset_with_progress

    def instrumented(world, dataset, **kwargs):
        return audit(ev, original, world, dataset, out, args.seed, **kwargs)

    ev.evaluate_from_dataset_with_progress = instrumented
    try:
        ev.run.__wrapped__(cfg)
    finally:
        ev.evaluate_from_dataset_with_progress = original
    require((out / "audit.json").exists() and (out / "author.txt").stat().st_size > 0,
            "missing results")
    (out / "DONE").touch(exist_ok=False)


if __name__ == "__main__":
    main()
