"""Evaluate a SuperMimic motion actor and zero-action control in MuJoCo."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from statistics import median

import mjlab.tasks  # noqa: F401
import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.lab_api.math import quat_error_magnitude
from mjlab.utils.torch import configure_torch_backends
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

METRICS = (
  "anchor_position_m",
  "anchor_rotation_rad",
  "world_body_position_m",
  "joint_position_rad",
)


def tracking_errors(motion):
  return torch.stack(
    (
      (motion.anchor_pos_w - motion.robot_anchor_pos_w).norm(dim=-1),
      quat_error_magnitude(motion.anchor_quat_w, motion.robot_anchor_quat_w),
      (motion.body_pos_w - motion.robot_body_pos_w).norm(dim=-1).mean(dim=-1),
      (motion.joint_pos - motion.robot_joint_pos).square().mean(dim=-1).sqrt(),
    ),
    dim=-1,
  )


def play_batch(env, wm, motion, starts, targets, actor, seed):
  base = env.unwrapped
  base.reset(seed=seed)
  device = env.device
  for i, frame in enumerate(starts):
    motion.reset_to_frame(torch.tensor([i], device=device), frame)
  base.scene.write_data_to_sim()
  base.sim.forward()
  motion.update_relative_body_poses()
  base.sim.sense()
  base.observation_manager.compute(update_history=True)
  obs = env.get_observations()
  sim_ctx = wm.sim_context.read(base)
  representation = wm.representation
  history = None

  limits = torch.tensor(targets, device=device)
  counts = torch.zeros_like(limits)
  active = counts < limits
  errors = []
  reasons = [[] for _ in starts]
  zeros = torch.zeros(env.num_envs, env.num_actions, device=device)
  label = "actor" if actor is not None else "zero_action"
  for step in range(max(targets)):
    if not active.any():
      break
    actions = zeros
    if actor is not None:
      sensor = representation.compute_actor_sensor(
        representation.represent(obs["full_state"]),
        sim_ctx,
        sim_actor_obs=obs["actor"]
        if representation.actor_obs_mode == "proprio"
        else None,
      )
      next_frame = sensor.unsqueeze(1)
      if history is None:
        history = next_frame.repeat(1, actor.history_length, 1)
      else:
        history = torch.cat((history[:, 1:], next_frame), dim=1)
      actions = actor(
        build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history)
      )
      if not torch.isfinite(actions[active]).all():
        raise RuntimeError(f"Nonfinite actor action at step {step + 1}")
      actions = torch.where(active[:, None], actions, zeros)

    obs, _, done, _ = env.step(actions)
    failed = active & done.bool()
    if failed.any():
      manager = base.termination_manager
      for name in manager.active_terms:
        for i in (failed & manager.get_term(name)).nonzero().flatten().tolist():
          reasons[i].append(name)
    valid = active & ~failed
    scores = tracking_errors(motion)
    if not torch.isfinite(scores[valid]).all():
      raise RuntimeError(f"Nonfinite simulation error at step {step + 1}")
    errors.append(scores.masked_fill(~valid[:, None], torch.nan).cpu().numpy())
    counts += valid.long()
    active = valid & (counts < limits)
    if (step + 1) % 100 == 0:
      print(f"[{label}] {step + 1} steps, {int(active.sum())} still active", flush=True)

  return counts.tolist(), reasons, np.stack(errors)


def averages(errors):
  if not len(errors):
    return dict.fromkeys(METRICS)
  return dict(zip(METRICS, map(float, errors.mean(axis=0)), strict=True))


@torch.no_grad()
def evaluate(args, clips):
  configure_torch_backends()
  torch.manual_seed(args.seed)
  device = args.device
  cfg = load_env_cfg(args.task, play=True)
  cfg.seed = args.seed
  cfg.scene.num_envs = len(clips)
  cfg.observations["actor"].enable_corruption = False
  motion_cfg = cfg.commands["motion"]
  assert isinstance(motion_cfg, MotionCommandCfg)
  motion_cfg.motion_file = clips

  model_dir = args.checkpoint_dir
  runner_cfg = load_runner_cfg(
    json.loads((model_dir / "runner_config.json").read_text())
  )
  check_representation_matches(args.task, runner_cfg.representation)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
  try:
    motion = env.unwrapped.command_manager.get_term("motion")
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(
      torch.load(model_dir / "world_model.pt", map_location=device, weights_only=True)
    )
    actor = build_actor(runner_cfg, wm, device)
    actor.load_state_dict(
      torch.load(model_dir / "actor.pt", map_location=device, weights_only=True)
    )
    actor.eval()
    actor.set_slot_mix({"motion": 1.0})

    ends = motion.motion.motion_ends.tolist()
    clip_starts = [0, *ends[:-1]]
    lengths = [end - start for start, end in zip(clip_starts, ends, strict=True)]
    offsets = [int((length - 2) * args.start_fraction) for length in lengths]
    starts = [
      start + offset for start, offset in zip(clip_starts, offsets, strict=True)
    ]
    targets = [
      min(end - start - 1, args.max_steps) if args.max_steps else end - start - 1
      for start, end in zip(starts, ends, strict=True)
    ]
    if min(targets) < 1:
      raise ValueError("Each motion must have at least two frames.")

    print(
      f"[INFO] MuJoCo evaluation on {len(clips)} clips, up to {max(targets)} steps each",
      flush=True,
    )
    actor_n, actor_ends, actor_errors = play_batch(
      env, wm, motion, starts, targets, actor, args.seed
    )
    zero_n, zero_ends, zero_errors = play_batch(
      env, wm, motion, starts, targets, None, args.seed
    )

    rows = []
    for i, clip in enumerate(clips):
      common = min(actor_n[i], zero_n[i])
      rows.append(
        {
          "clip": Path(clip).name,
          "clip_frames": lengths[i],
          "start_frame": offsets[i],
          "target_steps": targets[i],
          "common_steps": common,
          "actor_steps": actor_n[i],
          "zero_action_steps": zero_n[i],
          "actor_end_terms": actor_ends[i],
          "zero_action_end_terms": zero_ends[i],
          "actor_errors": averages(actor_errors[: actor_n[i], i]),
          "zero_action_errors": averages(zero_errors[: zero_n[i], i]),
          "actor_common_errors": averages(actor_errors[:common, i]),
          "zero_action_common_errors": averages(zero_errors[:common, i]),
        }
      )
    return {
      "task": args.task,
      "checkpoint_dir": str(model_dir),
      "run_name": runner_cfg.run_name,
      "device": device,
      "seed": args.seed,
      "step_dt": env.unwrapped.step_dt,
      "max_steps": args.max_steps,
      "start_fraction": args.start_fraction,
      "clips": rows,
    }
  finally:
    env.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task")
  parser.add_argument("--checkpoint-dir", type=Path, required=True)
  parser.add_argument("--motion-file", required=True, help="NPZ path or quoted glob.")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--max-steps", type=int, default=500, help="0 runs to the clip end."
  )
  parser.add_argument(
    "--start-fraction", type=float, default=0.0, help="Relative start in each clip."
  )
  args = parser.parse_args()
  if args.max_steps < 0 or not 0.0 <= args.start_fraction < 1.0:
    parser.error("Use --max-steps >= 0 and 0 <= --start-fraction < 1.")
  clips = sorted(glob.glob(str(Path(args.motion_file).expanduser())))
  if not clips:
    parser.error(f"No motions matched {args.motion_file}")

  result = evaluate(args, clips)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  for label in ("actor", "zero_action"):
    rows = result["clips"]
    completed = sum(row[f"{label}_steps"] == row["target_steps"] for row in rows)
    median_seconds = median(row[f"{label}_steps"] for row in rows) * result["step_dt"]
    print(f"[{label}] completed {completed}/{len(rows)}, median {median_seconds:.2f} s")
  print(f"[INFO] Wrote {args.output}")


if __name__ == "__main__":
  main()
