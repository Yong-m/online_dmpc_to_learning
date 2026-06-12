"""Benchmark CPU/GPU DMPC experts in IsaacLab.

This script runs the DMPC expert directly, without BC training or policy
sampling. It logs env-level success metrics, task completion times in simulated
seconds, and per-step optimization wall time measured around expert planning
for all environments in the current Isaac step.

Examples:

    # CPU OSQP expert, fixed task sequence
    python dmpc_expert_test.py --solver cpu --num_envs 4 --num_drones 10 --episodes 32 --seed 0

    # GPU ADMM expert, fixed number of env steps, with video
    python dmpc_expert_test.py --solver gpu --num_envs 16 --num_drones 10 --steps 1000 --video
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_POLICYFLOW_ROOT = _HERE.parent.parent / "policyflow"
_PROJECT_ROOT = _HERE.parent.parent.parent
for _p in (_POLICYFLOW_ROOT, _PROJECT_ROOT):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

parser = argparse.ArgumentParser(description="Benchmark DMPC expert performance.")
parser.add_argument("--solver", choices=["cpu", "gpu"], default="cpu",
                    help="cpu = DMPCExpert/OSQP, gpu = GPUDMPCExpert/ADMM.")
parser.add_argument("--gpu_admm", action="store_true", default=False,
                    help="Alias for --solver gpu.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_drones", "--num_agents", dest="num_drones", type=int, default=4)
parser.add_argument("--episodes", "--num_episodes", dest="episodes", type=int, default=0,
                    help="Stop after this many completed env episodes. Use 0 to disable.")
parser.add_argument("--steps", "--total_env_steps", dest="steps", type=int, default=0,
                    help="Stop after this many Isaac env steps. If >0, this takes priority over --episodes.")
parser.add_argument("--task", type=str, default="Isaac-MultiDrone-DMPC-Direct-v0")
parser.add_argument("--seed", type=int, default=0,
                    help="Task seed. Use a negative value to leave env.reset unseeded.")
parser.add_argument("--rmin_collision_check", type=float, default=0.3)
parser.add_argument("--num_workers", type=int, default=None)
parser.add_argument("--progress_every", type=int, default=100)
parser.add_argument("--log_dir", type=str, default="runs/dmpc_expert_test")
parser.add_argument("--run_name", type=str, default=None)
parser.add_argument("--no_step_csv", action="store_true", default=False,
                    help="Do not write per-step timing CSV.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_dir", type=str, default="runs/dmpc_expert_test/videos")
parser.add_argument("--video_length", type=int, default=0,
                    help="Frames per clip. 0 uses one env episode length.")
parser.add_argument("--video_interval", type=int, default=0,
                    help="Start a video every N env steps. 0 records from step 0 only.")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.gpu_admm:
    args_cli.solver = "gpu"
args_cli.enable_cameras = args_cli.video

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import quadcopter  # noqa: F401, E402
from quadcopter.dmpc_expert import DMPCExpert, DMPCParams  # noqa: E402
from quadcopter.multi_drone_dmpc_env import MultiDroneDmpcEnv, MultiDroneDmpcEnvCfg  # noqa: E402


def _sync_if_cuda(device: str | torch.device) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _stats(values: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_mean": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_min": float("nan"),
            f"{prefix}_p50": float("nan"),
            f"{prefix}_p90": float("nan"),
            f"{prefix}_p95": float("nan"),
            f"{prefix}_p99": float("nan"),
            f"{prefix}_max": float("nan"),
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_count": float(arr.size),
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_p50": float(np.percentile(arr, 50)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_p99": float(np.percentile(arr, 99)),
        f"{prefix}_max": float(np.max(arr)),
    }


@torch.no_grad()
def _static_obstacle_collision_mask(env: MultiDroneDmpcEnv, pos_w: torch.Tensor) -> torch.Tensor:
    if not getattr(env.cfg, "enable_static_obstacles", False):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if not hasattr(env, "_static_obstacle_ellipsoid_centers_scales_w"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    centers, scales = env._static_obstacle_ellipsoid_centers_scales_w()
    if centers.shape[1] == 0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    metric_rel = (pos_w[:, :, None, :] - centers[:, None, :, :]) / scales.reshape(1, 1, -1, 3).clamp(min=1e-6)
    metric_dist = torch.linalg.norm(metric_rel, dim=-1)
    return (metric_dist < 1.0).any(dim=(1, 2))


@torch.no_grad()
def _expert_action(env: MultiDroneDmpcEnv, expert: DMPCExpert) -> torch.Tensor:
    states = env.get_world_states()
    ref_pos_w, ref_vel_w, ref_acc_w = expert.plan(
        pos_w=states["pos_w"],
        vel_w=states["lin_vel_w"],
        goal_w=states["goal_w"],
        env_origins=env._terrain.env_origins,
    )
    return env.ref_to_action(ref_pos_w, ref_vel_w, ref_acc_w)


def _make_env() -> tuple[gym.Env, MultiDroneDmpcEnv]:
    env_cfg = MultiDroneDmpcEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.num_drones = args_cli.num_drones
    env_cfg.__post_init__()

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        os.makedirs(args_cli.video_dir, exist_ok=True)
        video_length = args_cli.video_length if args_cli.video_length > 0 else int(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation))
        if args_cli.video_interval > 0:
            trigger = lambda step: step % args_cli.video_interval == 0
        else:
            trigger = lambda step: step == 0
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=args_cli.video_dir,
            step_trigger=trigger,
            video_length=video_length,
            disable_logger=True,
            name_prefix=f"dmpc_expert_{args_cli.solver}",
        )
        print(f"[dmpc_expert_test] video_dir={args_cli.video_dir} video_length={video_length}", flush=True)
    return env, env.unwrapped


def _make_expert(env: MultiDroneDmpcEnv) -> DMPCExpert:
    params = DMPCParams(
        pmin=env.cfg.pos_min,
        pmax=env.cfg.pos_max,
        rmin=env.cfg.rmin,
        ts=env.cfg.sim.dt * env.cfg.decimation,
    )
    if args_cli.solver == "gpu":
        from quadcopter.dmpc_gpu_expert import GPUDMPCExpert  # noqa: E402
        expert = GPUDMPCExpert(
            num_drones=env.cfg.num_drones,
            num_envs=env.num_envs,
            params=params,
            device=env.device,
        )
    else:
        expert = DMPCExpert(
            num_drones=env.cfg.num_drones,
            num_envs=env.num_envs,
            params=params,
            num_workers=args_cli.num_workers,
            device=env.device,
        )
    return expert


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if args_cli.seed >= 0:
        torch.manual_seed(args_cli.seed)
        np.random.seed(args_cli.seed)

    env_gym, env = _make_env()
    expert = _make_expert(env)
    device = env.device
    E = env.num_envs
    N = env.cfg.num_drones

    if args_cli.seed >= 0:
        env_gym.reset(seed=args_cli.seed)
    else:
        env_gym.reset()
    expert.reset(obstacle_info=env.get_obstacle_info() if hasattr(env, "get_obstacle_info") else None)
    if hasattr(expert, "reset_qp_timing_stats"):
        expert.reset_qp_timing_stats()
    if hasattr(env, "_last_reset_env_ids"):
        env._last_reset_env_ids = torch.empty(0, dtype=torch.long, device=device)

    run_name = args_cli.run_name or time.strftime(f"{args_cli.solver}_E{E}_N{N}_%Y%m%d_%H%M%S")
    static_obstacle_enabled = env.cfg.enable_static_obstacles
    log_dir = args_cli.log_dir + ("_obs" if static_obstacle_enabled else "")
    log_dir = Path(log_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    max_ep_steps = getattr(env, "max_episode_length",
                           int(env.cfg.episode_length_s / (env.cfg.sim.dt * env.cfg.decimation)))

    # per-env state — each env contributes exactly once
    completed     = torch.zeros(E, dtype=torch.bool, device=device)
    succeeded     = torch.zeros(E, dtype=torch.bool, device=device)
    collided      = torch.zeros(E, dtype=torch.bool, device=device)
    obs_collided  = torch.zeros(E, dtype=torch.bool, device=device)
    oob_flag      = torch.zeros(E, dtype=torch.bool, device=device)
    returns       = torch.zeros(E, device=device)
    success_step  = torch.full((E,), -1, dtype=torch.long, device=device)
    completion_step = torch.full((E,), -1, dtype=torch.long, device=device)
    # hold-position reference for completed envs: [ref_pos, ref_vel=0, ref_acc=0]
    hold_ref      = torch.zeros(E, N * 9, device=device)
    # per-env minimum pairwise distance over the whole episode (for Figure 3)
    env_min_pair_dist  = torch.full((E,), float("inf"), device=device)
    env_final_goal_dist = torch.full((E,), float("nan"), device=device)

    step_rows: list[dict] = []
    plan_wall_ms: list[float] = []
    env_step_wall_ms: list[float] = []

    t_run0 = time.perf_counter()
    print(
        f"[dmpc_expert_test] solver={args_cli.solver} num_envs={E} num_drones={N} "
        f"max_ep_steps={max_ep_steps} seed={args_cli.seed} "
        f"static_obs={env.cfg.enable_static_obstacles} log_dir={log_dir}",
        flush=True,
    )

    for step in range(max_ep_steps):
        active = ~completed
        if not active.any():
            break

        _sync_if_cuda(device)
        t_plan0 = time.perf_counter()
        action = _expert_action(env, expert)
        _sync_if_cuda(device)
        t_plan1 = time.perf_counter()

        action[completed] = hold_ref[completed]  # hold position for completed envs

        t_env0 = time.perf_counter()
        _, reward, terminated, truncated, _ = env_gym.step(action)
        _sync_if_cuda(device)
        t_env1 = time.perf_counter()

        plan_ms = (t_plan1 - t_plan0) * 1e3
        env_ms  = (t_env1  - t_env0)  * 1e3
        plan_wall_ms.append(plan_ms)
        env_step_wall_ms.append(env_ms)

        returns += reward * active.float()

        st = env.get_world_states()
        pos_w   = st["pos_w"]
        goal_w  = st.get("goal_w", None)  # (E, N, 3) or None
        if goal_w is not None:
            goal_dist = torch.linalg.norm(pos_w - goal_w, dim=-1)  # (E, N)
            env_final_goal_dist = goal_dist.max(dim=-1).values.clone()
        else:
            goal_dist = None

        # event detection — gated by active mask so completed envs can't trigger again
        if N > 1:
            pair_diff = pos_w.unsqueeze(2) - pos_w.unsqueeze(1)
            pair_dist = torch.linalg.norm(pair_diff, dim=-1)
            eye = torch.eye(N, dtype=torch.bool, device=device)
            pair_dist = pair_dist.masked_fill(eye, float("inf"))
            step_min_dist = pair_dist.amin(dim=(1, 2))  # (E,)
            env_min_pair_dist = torch.minimum(env_min_pair_dist, step_min_dist)
            just_collided = (step_min_dist < args_cli.rmin_collision_check) & active
        else:
            step_min_dist = torch.full((E,), float("inf"), device=device)
            just_collided = torch.zeros(E, dtype=torch.bool, device=device)
        just_obs_collided = _static_obstacle_collision_mask(env, pos_w) & active
        z = pos_w[..., 2]
        just_oob = ((z < env.cfg.z_min) | (z > env.cfg.z_max)).any(dim=-1) & active
        just_succeeded = getattr(
            env, "_just_succeeded", torch.zeros(E, dtype=torch.bool, device=device)
        ).clone() & active

        new_success = just_succeeded & (success_step < 0)
        success_step[new_success] = step
        succeeded    |= just_succeeded
        collided     |= just_collided
        obs_collided |= just_obs_collided
        oob_flag     |= just_oob

        natural_done   = (terminated | truncated).bool() & active
        just_completed = just_succeeded | natural_done
        completion_step[just_completed & (completion_step < 0)] = step
        completed |= just_completed

        # update hold_ref: pack current pos as [ref_pos, ref_vel=0, ref_acc=0]
        # done every step so auto-reset envs track their new spawn position too
        if completed.any():
            c_idx = completed.nonzero(as_tuple=False).flatten()
            cur_pos = pos_w[c_idx]  # (k, N, 3)
            hold_ref[c_idx] = torch.cat(
                [cur_pos, torch.zeros_like(cur_pos), torch.zeros_like(cur_pos)], dim=-1
            ).reshape(c_idx.numel(), N * 9)

        # keep expert solver state clean for auto-reset envs
        reset_env_ids = getattr(env, "_last_reset_env_ids", None)
        if reset_env_ids is not None and reset_env_ids.numel() > 0:
            expert.reset(
                obstacle_info=env.get_obstacle_info() if hasattr(env, "get_obstacle_info") else None,
                env_ids=reset_env_ids,
            )
            env._last_reset_env_ids = torch.empty(0, dtype=torch.long, device=device)
        elif natural_done.any():
            ids = natural_done.nonzero(as_tuple=False).flatten()
            expert.reset(
                obstacle_info=env.get_obstacle_info() if hasattr(env, "get_obstacle_info") else None,
                env_ids=ids,
            )

        qp_stats = expert.get_qp_timing_stats() if hasattr(expert, "get_qp_timing_stats") else {}
        active_min_dist = step_min_dist[active]
        step_rows.append({
            "step": step,
            "sim_time_s": float((step + 1) * env.step_dt),
            "plan_wall_ms": plan_ms,
            "env_step_wall_ms": env_ms,
            "active_envs": int(active.sum().item()),
            "completed_envs": int(completed.sum().item()),
            "succeeded_so_far": int(succeeded.sum().item()),
            "min_pair_dist_mean": float(active_min_dist[active_min_dist < float("inf")].mean().item()) if (active_min_dist < float("inf")).any() else float("nan"),
            "min_pair_dist_min":  float(active_min_dist[active_min_dist < float("inf")].min().item())  if (active_min_dist < float("inf")).any() else float("nan"),
            "goal_dist_mean":     float(goal_dist[active].mean().item()) if goal_dist is not None else float("nan"),
            "goal_dist_max":      float(goal_dist[active].max().item())  if goal_dist is not None else float("nan"),
            "expert_qp_avg_ms": float(qp_stats.get("avg_s", 0.0) * 1e3),
            "expert_qp_max_ms": float(qp_stats.get("max_s", 0.0) * 1e3),
        })

        if args_cli.progress_every > 0 and ((step + 1) % args_cli.progress_every == 0 or step == 0):
            print(
                f"[dmpc_expert_test] step={step + 1}/{max_ep_steps} "
                f"active={int(active.sum())}/{E} completed={int(completed.sum())}/{E} "
                f"succeeded={int(succeeded.sum())} plan_ms={plan_ms:.2f}",
                flush=True,
            )

    # per-env result rows
    env_rows: list[dict] = []
    for env_id in range(E):
        c_step = int(completion_step[env_id].item())
        s_step = int(success_step[env_id].item())
        succ  = bool(succeeded[env_id].item())
        coll  = bool(collided[env_id].item())
        o_col = bool(obs_collided[env_id].item())
        oob   = bool(oob_flag[env_id].item())
        mpd = float(env_min_pair_dist[env_id].item())
        env_rows.append({
            "env_id": env_id,
            "success": int(succ),
            "clean_success": int(succ and not coll and not o_col and not oob),
            "drone_collision": int(coll),
            "obstacle_collision": int(o_col),
            "oob": int(oob),
            "completion_step": c_step,
            "completion_time_s": float(c_step * env.step_dt) if c_step >= 0 else float("nan"),
            "success_step": s_step,
            "success_time_s": float(s_step * env.step_dt) if s_step >= 0 else float("nan"),
            "min_pair_dist":     mpd if mpd < float("inf") else float("nan"),
            "goal_dist_final":   float(env_final_goal_dist[env_id].item()),
            "return":            float(returns[env_id].item()),
        })

    runtime_s = time.perf_counter() - t_run0
    n_clean = int((succeeded & ~collided & ~obs_collided & ~oob_flag).sum().item())
    qp_stats = expert.get_qp_timing_stats() if hasattr(expert, "get_qp_timing_stats") else {
        "avg_s": 0.0, "max_s": 0.0, "total_s": 0.0, "count": 0.0,
    }
    success_times_s = [
        float(success_step[i].item() * env.step_dt)
        for i in range(E) if success_step[i] >= 0
    ]
    metrics = {
        "solver": args_cli.solver,
        "num_envs": E,
        "num_drones": N,
        "seed": args_cli.seed,
        "max_ep_steps": max_ep_steps,
        "success_rate": float(succeeded.sum().item()) / E,
        "clean_success_rate": float(n_clean / E),
        "drone_collision_rate": float(collided.sum().item()) / E,
        "obstacle_collision_rate": float(obs_collided.sum().item()) / E,
        "oob_rate": float(oob_flag.sum().item()) / E,
        "runtime_wall_s": float(runtime_s),
        "expert_qp_avg_ms": float(qp_stats.get("avg_s", 0.0) * 1e3),
        "expert_qp_max_ms": float(qp_stats.get("max_s", 0.0) * 1e3),
        "expert_qp_total_s": float(qp_stats.get("total_s", 0.0)),
        "expert_qp_count": float(qp_stats.get("count", 0.0)),
    }
    metrics.update(_stats(plan_wall_ms, "plan_wall_ms"))
    metrics.update(_stats(env_step_wall_ms, "env_step_wall_ms"))
    metrics.update(_stats(success_times_s, "success_time_sim_s"))

    with (log_dir / "summary.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (log_dir / "args.json").open("w") as f:
        json.dump(vars(args_cli), f, indent=2)
    _write_csv(log_dir / "envs.csv", env_rows)
    if not args_cli.no_step_csv:
        _write_csv(log_dir / "steps.csv", step_rows)

    print(
        "[dmpc_expert_test] done "
        f"envs={E} success={metrics['success_rate']:.3f} clean={metrics['clean_success_rate']:.3f} "
        f"collision={metrics['drone_collision_rate']:.3f} "
        f"oob={metrics['oob_rate']:.3f} "
        f"mean_plan_ms={metrics['plan_wall_ms_mean']:.2f} "
        f"p95_plan_ms={metrics['plan_wall_ms_p95']:.2f} "
        f"mean_success_time={metrics['success_time_sim_s_mean']:.2f}s "
        f"log_dir={log_dir}",
        flush=True,
    )

    env_gym.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
