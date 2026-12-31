"""Closed-loop OGBench visual Cube / Scene replay from local raw NPZ files.

    MUJOCO_GL=egl python env_eval.py visual-cube-single-play-v0.npz \
      --cache-dir ./cache --count 20 --output cube_check.jsonl

No downloads. Uses ogbench's native set_state, termination and RGB renderer.
Only the evaluator reads qpos, qvel and button_states. The planner sees
the freshly rendered current image and the recorded goal image.
Reference: https://github.com/seohongpark/ogbench/tree/master/ogbench/manipspace/envs
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .ogdata import OGDataset, _unpack
else:
    from ogdata import OGDataset, _unpack


def _binding(env, scene):
    """Copy task targets before restoring source state. Do not retain views."""
    poses = [env._data.joint(f"object_joint_{i}").qpos.copy()
             for i in range(env._num_cubes)]
    if scene:
        env._target_button_states = env._cur_button_states.copy()
        env._target_drawer_pos = float(env._data.joint("drawer_slide").qpos[0])
        env._target_window_pos = float(env._data.joint("window_slide").qpos[0])
        env._model.site("drawer_handle_center_target").pos[1] = env._target_drawer_pos
        env._model.site("window_handle_center_target").pos[0] = env._target_window_pos
    return poses


def _set_cube_targets(env, poses):
    for i, pose in enumerate(poses):
        mocap = env._cube_target_mocap_ids[i]
        env._data.mocap_pos[mocap] = pose[:3]
        env._data.mocap_quat[mocap] = pose[3:]


def _at_goal(env, scene):
    flags = env._compute_successes()
    if scene:
        cubes, buttons, drawer, window = flags
        return bool(all(cubes) and all(buttons) and drawer and window)
    return bool(all(flags))


def _env(task):
    # Set the rendering backend before importing either MuJoCo or OGBench.
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import ogbench  # noqa: F401 - registers environments without loading data
    name = {"cube": "visual-cube-single-v0", "scene": "visual-scene-v0"}[task]
    return gym.make(name, mode="task", terminate_at_goal=True, visualize_info=False,
                    permute_blocks=False, disable_env_checker=True)


def _mae(a, b):
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError(f"Expected matching uint8 images, got {a.shape}/{b.shape}")
    return float(np.abs(a.astype(np.int16)-b).mean())


class ReplayEnv:
    """Single environment. Use ReplayEnv(path, shared=first) for another worker."""
    def __init__(self, path, task=None, cache_dir=None, split="dev", split_seed=42,
                 goal_offset=None, dataset=None, shared=None):
        path = Path(path).expanduser()
        if shared is not None:
            self.task = shared.task
            self.ds, self._states = shared.ds, shared._states
        else:
            self.task = task or ("scene" if "scene" in path.name.lower() else "cube")
            offset = (50 if self.task == "scene" else 25) if goal_offset is None else goal_offset
            self.ds = dataset if dataset is not None else OGDataset(
                path, split=split, goal_offset=offset, cache_dir=cache_dir, seed=split_seed)
            keys = ["qpos", "qvel"] + (["button_states"] if self.task == "scene" else [])
            with np.load(path, allow_pickle=False) as npz:
                if not set(keys).issubset(npz.files):
                    raise ValueError(f"Need {keys} in original NPZ, found {npz.files}")
                self._states = {k: (npz[k] if cache_dir is None else
                                    np.load(_unpack(path, cache_dir, k), mmap_mode="r",
                                            allow_pickle=False)) for k in keys}
            if any(len(a) != len(self.ds.actions) for a in self._states.values()):
                raise ValueError("State arrays must align with raw NPZ rows")
        if path.resolve() != Path(self.ds.path).resolve():
            raise ValueError("Cannot reuse states from a different NPZ")
        self.goal_offset = self.ds.goal_offset
        self._scene = self.task == "scene"
        self._gym = _env(self.task)
        self._base = self._gym.unwrapped
        space = self._gym.action_space
        self.action_low, self.action_high = space.low.copy(), space.high.copy()
        self.action_dim = int(space.shape[0])
        self._done = True
        if self.action_dim != self.ds.action_dim:
            self.close()
            raise ValueError("Action space and NPZ do not agree")

    def windows(self, count=50, seed=20261230):
        return self.ds.windows(count, seed)

    def _restore(self, row):
        pos = np.array(self._states["qpos"][row], dtype=np.float64)
        vel = np.array(self._states["qvel"][row], dtype=np.float64)
        if self._scene:
            buttons = np.array(self._states["button_states"][row], dtype=np.int64)
            self._base.set_state(pos, vel, buttons)
        else:
            self._base.set_state(pos, vel)
        if not (np.allclose(self._base._data.qpos, pos, rtol=0, atol=1e-6)
                and np.allclose(self._base._data.qvel, vel, rtol=0, atol=1e-6)):
            raise RuntimeError("Reset failed to restore recorded state")
        if self._scene and not np.array_equal(self._base._cur_button_states, buttons):
            raise RuntimeError("Scene button state mismatch")

    def reset(self, row):
        import mujoco
        self._done = True
        t, g = int(row["start"]), int(row["goal"])
        ds = self.ds
        if (row.get("dataset", ds.path.name) != ds.path.name
                or row.get("split", ds.split) != ds.split
                or row.get("split_seed", ds.seed) != ds.seed
                or not 0 <= t < g < len(ds.actions) or g - t != self.goal_offset
                or ds.episode[t] != ds.episode[g] or ds.episode[t] not in ds.episode_ids
                or int(row.get("episode", ds.episode[t])) != ds.episode[t]):
            raise ValueError("Window does not match the selected dataset, split or offset")
        seed = int(row["env_seed"])
        self._gym.reset(seed=seed, options={"task_id": 1})
        env = self._base
        if env._mode != "task" or env._visualize_info or not env._terminate_at_goal:
            raise RuntimeError("Need visual task mode with native goal termination")
        self._restore(g)
        poses = _binding(env, self._scene)
        _set_cube_targets(env, poses)
        if not _at_goal(env, self._scene):
            raise RuntimeError("Target binding failed at the sampled goal")
        # Clear integration history including qacc_warmstart and any random
        # controls from the simulator's built-in task initialization.
        mujoco.mj_resetData(env._model, env._data)
        _set_cube_targets(env, poses)
        self._restore(t)
        env.pre_step()
        self.initial_success = _at_goal(env, self._scene)
        env._success = self.initial_success
        goal = ds.observations[g].copy()
        env._cur_goal_ob = goal.copy()
        obs = env.compute_observation().copy()
        self.reset_mae = _mae(obs, ds.observations[t])
        self.steps = 0
        self._done = False
        return obs, goal

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset before starting or after termination")
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (self.action_dim,) or not np.isfinite(act).all():
            raise ValueError("Expected a finite single-step action vector")
        act = np.clip(act, self.action_low, self.action_high)
        obs, _, terminated, truncated, info = self._gym.step(act)
        self.steps += 1
        self._done = bool(terminated or truncated)
        if bool(terminated) != bool(info.get("success", terminated)):
            raise RuntimeError("Native termination and task success disagree")
        return obs, bool(terminated), bool(truncated), dict(steps=self.steps, success=bool(terminated))

    def close(self):
        # Some OGBench versions inherit Gymnasium's no-op close().
        renderer = getattr(self._base, "_renderer", None)
        if renderer is not None:
            renderer.close()
            self._base._renderer = None
        self._gym.close()
        self._done = True


def check_window(sim, row, mode, budget):
    """Evaluation diagnostics only. No demonstrator actions enter the planner."""
    sim.reset(row)
    rng = np.random.default_rng(row["planner_seed"])
    limit = sim.goal_offset if mode == "replay" else budget
    result = dict(row, policy=mode, initial_success=sim.initial_success, reset_mae=sim.reset_mae,
                  budget=limit)
    for i in range(limit):
        if mode == "replay":
            act = sim.ds.actions[row["start"] + i]
        else:
            act = rng.uniform(sim.action_low, sim.action_high)
        obs, success, timeout, _ = sim.step(act)
        if mode == "replay":
            error = _mae(obs, sim.ds.observations[row["start"] + i + 1])
            if not i:
                result["first_rgb_mae"] = error
            result["last_rgb_mae"] = error
        if success or timeout:
            break
    return dict(result, steps=sim.steps, success=success, truncated=timeout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--task", choices=["cube", "scene"])
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--window-seed", type=int, default=20261230)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--goal-offset", type=int)
    p.add_argument("--budget", type=int)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.count <= 0 or (args.budget is not None and args.budget <= 0):
        p.error("count and budget must be positive")
    sim = ReplayEnv(args.path, task=args.task, cache_dir=args.cache_dir, split=args.split,
                    split_seed=args.split_seed, goal_offset=args.goal_offset)
    try:
        if args.manifest is None:
            rows = sim.windows(args.count, args.window_seed)
        else:
            rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()][:args.count]
            if len(rows) != args.count:
                raise ValueError("Too few manifest rows")
        budget = args.budget or (100 if sim.task == "scene" else 50)
        results = defaultdict(list)
        with (args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)) as out:
            for row in rows:
                for mode in ["replay", "random"]:
                    result = check_window(sim, row, mode, budget)
                    print(json.dumps(result), file=out, flush=True)
                    results[mode].append(result)
        for mode, records in results.items():
            hard = [r for r in records if not r["initial_success"]]
            print(json.dumps(dict(policy=mode, n=len(records),
                                  successes=sum(r["success"] for r in records),
                                  initially_unsolved=len(hard),
                                  successes_initially_unsolved=sum(r["success"] for r in hard),
                                  mean_reset_mae=np.mean([r["reset_mae"] for r in records]))))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
