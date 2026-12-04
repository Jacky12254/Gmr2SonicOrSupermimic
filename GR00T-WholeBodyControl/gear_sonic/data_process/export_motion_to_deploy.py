#!/usr/bin/env python3
"""Export motion_lib or GMR motions to the SONIC reference CSV format."""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import sys

import easydict
import joblib
import numpy as np
import torch

_G1_MAPPING_NAMES = (
    "G1_ISAACLAB_JOINTS",
    "G1_ISAACLAB_TO_MUJOCO_DOF",
    "G1_MUJOCO_TO_ISAACLAB_DOF",
    "G1_ISAACLAB_TO_MUJOCO_BODY",
    "G1_MUJOCO_TO_ISAACLAB_BODY",
)


def _load_g1_mappings() -> dict[str, list]:
    """Return the G1 IsaacLab<->MuJoCo ordering tables.

    ``robots/g1.py`` defines these as plain list literals but imports isaaclab at
    module scope, which drags in the Isaac Sim runtime (``carb``).  Export is a
    kinematics-only operation, so fall back to reading the literals straight out
    of the source when Isaac Sim is unavailable.
    """
    try:
        from gear_sonic.envs.manager_env.robots import g1  # noqa: PLC0415

        return {name: getattr(g1, name) for name in _G1_MAPPING_NAMES}
    except Exception:  # noqa: BLE001 - any isaaclab/carb import failure
        g1_path = (
            Path(__file__).resolve().parents[1]
            / "envs"
            / "manager_env"
            / "robots"
            / "g1.py"
        )
        tree = ast.parse(g1_path.read_text())
        found: dict[str, list] = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _G1_MAPPING_NAMES:
                    found[target.id] = ast.literal_eval(node.value)
        missing = set(_G1_MAPPING_NAMES) - set(found)
        if missing:
            raise RuntimeError(f"Could not read {sorted(missing)} from {g1_path}") from None
        return found

# The 14 bodies the deploy reference format carries, in order.  Indices are into
# the IsaacLab body ordering (post ``mujoco_to_isaaclab_body`` remap).  Verified
# against the shipped ``reference/example/*/metadata.txt``.
DEPLOY_BODY_INDEXES = [0, 4, 10, 18, 5, 11, 19, 9, 16, 22, 28, 17, 23, 29]

DEFAULT_ASSET_ROOT = "gear_sonic/data/assets/robot_description/mjcf/"
DEFAULT_ASSET_FILE = "g1_29dof_rev_1_0.xml"

# Keys convert_motions.py consumes.
_EXPORT_KEYS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


def build_motion_lib_cfg(
    motion_file: str,
    target_fps: int = 50,
    body_indexes: list[int] | None = None,
    asset_root: str = DEFAULT_ASSET_ROOT,
    asset_file: str = DEFAULT_ASSET_FILE,
    zero_root_xy: bool = False,
) -> easydict.EasyDict:
    """Assemble the motion_lib config, mirroring ``MotionCommand.create_offline``."""
    mapping = _load_g1_mappings()
    if body_indexes is None:
        body_indexes = list(DEPLOY_BODY_INDEXES)

    cfg = easydict.EasyDict(
        {
            "motion_file": motion_file,
            "smpl_motion_file": None,
            "asset": {
                "assetRoot": asset_root,
                "assetFileName": asset_file,
                "urdfFileName": "",
            },
            "extend_config": [],
            "target_fps": target_fps,
            "multi_thread": False,
            "use_parallel_fk": False,
            "zero_root_xy": zero_root_xy,
            "body_indexes_data": body_indexes,
            "mujoco_to_isaaclab_body": mapping["G1_MUJOCO_TO_ISAACLAB_BODY"],
            "mujoco_to_isaaclab_dof": mapping["G1_MUJOCO_TO_ISAACLAB_DOF"],
            "isaaclab_to_mujoco_body": mapping["G1_ISAACLAB_TO_MUJOCO_BODY"],
            "isaaclab_to_mujoco_dof": mapping["G1_ISAACLAB_TO_MUJOCO_DOF"],
        }
    )
    return cfg


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def export_motions(
    motion_file: str,
    target_fps: int = 50,
    body_indexes: list[int] | None = None,
    device: str = "cpu",
    zero_root_xy: bool = False,
    asset_root: str = DEFAULT_ASSET_ROOT,
    asset_file: str = DEFAULT_ASSET_FILE,
) -> dict:
    """Load ``motion_file`` through MotionLibRobot and return a deploy-format dict."""
    from gear_sonic.utils.motion_lib import motion_lib_robot

    if body_indexes is None:
        body_indexes = list(DEPLOY_BODY_INDEXES)

    cfg = build_motion_lib_cfg(
        motion_file=motion_file,
        target_fps=target_fps,
        body_indexes=body_indexes,
        asset_root=asset_root,
        asset_file=asset_file,
        zero_root_xy=zero_root_xy,
    )

    motion_lib = motion_lib_robot.MotionLibRobot(cfg, num_envs=1, device=device)
    motion_lib.load_motions_for_training()

    if not hasattr(motion_lib, "dof_pos"):
        raise RuntimeError(
            "motion_lib has no 'dof_pos' -- the source PKL lacks per-frame DOF data."
        )

    exported: dict[str, dict] = {}
    num_motions = len(motion_lib.curr_motion_keys)
    for i in range(num_motions):
        name = str(motion_lib.curr_motion_keys[i])
        start = int(motion_lib.length_starts[i])
        n_frames = int(motion_lib._motion_num_frames[i])  # noqa: SLF001
        end = start + n_frames

        entry = {
            "joint_pos": _to_numpy(motion_lib.dof_pos[start:end]),
            "joint_vel": _to_numpy(motion_lib.dof_vel[start:end]),
            "body_pos_w": _to_numpy(motion_lib.body_pos_w[start:end]),
            "body_quat_w": _to_numpy(motion_lib.body_quat_w[start:end]),
            "body_lin_vel_w": _to_numpy(motion_lib.body_lin_vel_w[start:end]),
            "body_ang_vel_w": _to_numpy(motion_lib.body_ang_vel_w[start:end]),
            "_body_indexes": np.asarray(body_indexes, dtype=np.int64),
            "time_step_total": np.int64(n_frames),
        }

        for key in _EXPORT_KEYS:
            if entry[key].shape[0] != n_frames:
                raise RuntimeError(
                    f"{name}: '{key}' has {entry[key].shape[0]} frames, expected {n_frames}"
                )
        if entry["body_pos_w"].shape[1] != len(body_indexes):
            raise RuntimeError(
                f"{name}: body_pos_w has {entry['body_pos_w'].shape[1]} bodies, "
                f"expected {len(body_indexes)}"
            )

        exported[name] = entry
        print(  # noqa: T201
            f"  {name}: {n_frames} frames @ {target_fps} Hz, "
            f"{entry['joint_pos'].shape[1]} dof, {entry['body_pos_w'].shape[1]} bodies"
        )

    return exported


def export_gmr_motion(
    motion_file: Path,
    quat_order: str,
    model_file: Path,
    body_indexes: list[int],
    zero_root_xy: bool,
) -> dict:
    """Convert one 29-DoF GMR Unitree G1 trajectory to 50 Hz deploy data."""
    import mujoco
    from scipy.spatial.transform import Rotation, Slerp

    # GMR pickle files contain NumPy arrays. Load only inputs from a trusted source.
    motion = joblib.load(motion_file)
    required_keys = ("fps", "root_pos", "root_rot", "dof_pos")
    if not isinstance(motion, dict) or not all(key in motion for key in required_keys):
        raise ValueError("Expected a GMR PKL with fps, root_pos, root_rot, and dof_pos.")
    fps = float(motion["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("GMR fps must be a positive finite number.")
    root_pos, root_rot, dof_pos = (
        np.asarray(motion[key], dtype=np.float64) for key in required_keys[1:]
    )
    frames = root_pos.shape[0] if root_pos.ndim == 2 else 0
    if frames < 2 or (root_pos.shape, root_rot.shape, dof_pos.shape) != (
        (frames, 3), (frames, 4), (frames, 29)
    ):
        raise ValueError("Expected at least two GMR G1 frames with 3 root, 4 rotation, and 29 joint values.")
    if not all(np.isfinite(array).all() for array in (root_pos, root_rot, dof_pos)):
        raise ValueError("GMR trajectory contains non-finite values.")

    dt = 1 / 50
    source_times = np.arange(frames) / fps
    num_frames = int(np.floor(source_times[-1] / dt + 1e-9)) + 1
    if num_frames < 2:
        raise ValueError("GMR motion is too short to produce two frames at 50 Hz.")
    # Keep the final endpoint when it falls on the 50 Hz grid.
    times = np.minimum(np.arange(num_frames) * dt, source_times[-1])
    root_xyzw = root_rot[:, [1, 2, 3, 0]] if quat_order == "wxyz" else root_rot
    sampled_rot = Slerp(source_times, Rotation.from_quat(root_xyzw))(times).as_quat()
    qpos = np.empty((num_frames, 36))
    qpos[:, :3] = np.column_stack([np.interp(times, source_times, axis) for axis in root_pos.T])
    qpos[:, 3:7] = sampled_rot[:, [3, 0, 1, 2]]
    qpos[:, 7:] = np.column_stack([np.interp(times, source_times, joint) for joint in dof_pos.T])
    if zero_root_xy:
        qpos[:, :2] -= qpos[0, :2].copy()

    mappings = _load_g1_mappings()
    joint_order = mappings["G1_MUJOCO_TO_ISAACLAB_DOF"]
    body_names = mappings["G1_ISAACLAB_JOINTS"]
    if not body_indexes or body_indexes[0] != 0 or any(
        index < 0 or index >= len(body_names) for index in body_indexes
    ):
        raise ValueError("Body indexes must start with the G1 pelvis index (0) and stay in range.")
    model = mujoco.MjModel.from_xml_path(str(model_file))
    if (model.nq, model.nv, model.njnt) != (36, 35, 30) or [
        model.body(int(body_id)).name for body_id in model.jnt_bodyid[1:][joint_order]
    ] != body_names[1:]:
        raise ValueError("Expected the 29-DoF Unitree G1 MJCF in SONIC's MuJoCo joint order.")
    body_ids = [model.body(body_names[index]).id for index in body_indexes]
    data = mujoco.MjData(model)
    qvel = np.empty((num_frames, model.nv))
    body_pos = np.empty((num_frames, len(body_ids), 3))
    body_quat = np.empty((num_frames, len(body_ids), 4))
    body_velocity = np.empty((num_frames, len(body_ids), 6))
    for frame in range(num_frames):
        before = max(0, frame - 1)
        after = min(num_frames - 1, frame + 1)
        mujoco.mj_differentiatePos(
            model, qvel[frame], (after - before) * dt, qpos[before], qpos[after]
        )
        data.qpos[:] = qpos[frame]
        data.qvel[:] = qvel[frame]
        mujoco.mj_forward(model, data)
        body_pos[frame] = data.xpos[body_ids]
        body_quat[frame] = data.xquat[body_ids]
        for column, body_id in enumerate(body_ids):
            # XBODY uses the link origin, matching xpos. The result is angular then linear.
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, body_velocity[frame, column], 0
            )

    return {
        "joint_pos": qpos[:, 7:][:, joint_order],
        "joint_vel": qvel[:, 6:][:, joint_order],
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": body_velocity[..., 3:],
        "body_ang_vel_w": body_velocity[..., :3],
        "_body_indexes": np.asarray(body_indexes),
        "time_step_total": num_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export motion_lib or GMR motions to gear_sonic_deploy reference CSVs.",
    )
    parser.add_argument("motion_file", help="Input motion_lib or GMR Unitree G1 PKL.")
    parser.add_argument(
        "--gmr-quat-order",
        choices=("xyzw", "wxyz"),
        help="Read a GMR PKL. Use wxyz for Xsens BVH exports and xyzw for LAFAN1/SMPL-X exports.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Base output dir; one subfolder per motion is created inside it.",
    )
    parser.add_argument("--target-fps", type=int, default=50, help="Deploy control rate.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--zero-root-xy",
        action="store_true",
        help="Shift each motion so root XY starts at the origin.",
    )
    parser.add_argument("--asset-root", default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--asset-file", default=DEFAULT_ASSET_FILE)
    parser.add_argument(
        "--body-indexes",
        default=None,
        help="Comma-separated body indexes; defaults to the 14 deploy bodies.",
    )
    parser.add_argument(
        "--pkl-out",
        default=None,
        help="Also write the intermediate deploy-format PKL here.",
    )
    args = parser.parse_args()

    body_indexes = (
        [int(x) for x in args.body_indexes.split(",")] if args.body_indexes else None
    )

    if args.gmr_quat_order:
        if args.target_fps != 50 or args.device != "cpu":
            parser.error("GMR deployment export uses the CPU and targets 50 Hz.")
        motion_file = Path(args.motion_file)
        if motion_file.stem.startswith("."):
            parser.error("Use a GMR filename that does not start with a dot.")
        try:
            motion = export_gmr_motion(
                motion_file,
                args.gmr_quat_order,
                Path(args.asset_root) / args.asset_file,
                body_indexes if body_indexes is not None else DEPLOY_BODY_INDEXES,
                args.zero_root_xy,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        exported = {motion_file.stem: motion}
        print(f"  {motion_file.stem}: {motion['time_step_total']} frames @ 50 Hz")
    else:
        print(f"Loading {args.motion_file} at target_fps={args.target_fps}")  # noqa: T201
        exported = export_motions(
            motion_file=args.motion_file,
            target_fps=args.target_fps,
            body_indexes=body_indexes,
            device=args.device,
            zero_root_xy=args.zero_root_xy,
            asset_root=args.asset_root,
            asset_file=args.asset_file,
        )
    if not exported:
        print("No motions exported.", file=sys.stderr)  # noqa: T201
        return 1

    pkl_path = args.pkl_out
    if pkl_path is None:
        os.makedirs(args.output_dir, exist_ok=True)
        pkl_path = os.path.join(args.output_dir, "_deploy_export.pkl")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(pkl_path)), exist_ok=True)
    joblib.dump(exported, pkl_path)
    print(f"Wrote intermediate PKL: {pkl_path}")  # noqa: T201

    # Reuse the deploy-side CSV writer verbatim rather than duplicating it.
    repo_root = Path(__file__).resolve().parents[2]
    converter_dir = repo_root / "gear_sonic_deploy" / "reference"
    sys.path.insert(0, str(converter_dir))
    import convert_motions  # noqa: PLC0415

    result = convert_motions.convert_motion_data(pkl_path, args.output_dir)
    if not result or not result[0]:
        return 1
    print(f"\nDone. Reference CSVs under: {args.output_dir}/")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
