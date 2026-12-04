import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from general_motion_retargeting import GeneralMotionRetargeting, KinematicsModel
from general_motion_retargeting.utils.bvh_motion import (
    bvh_robot_choices,
    bvh_source,
    resample_qpos,
    save_bvh_motion,
)
from general_motion_retargeting.utils.lafan1 import BVH_FORMATS, load_bvh_motion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_folder", type=Path, required=True)
    parser.add_argument(
        "--tgt_folder", type=Path, default="../../motion_data/LAFAN1_g1_gmr"
    )
    parser.add_argument("--robot", choices=bvh_robot_choices(), default="unitree_g1")
    parser.add_argument("--format", choices=["auto", *BVH_FORMATS], default="lafan1")
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--target_fps", "--tgt_fps", type=float, default=30)
    parser.add_argument("--human-height", type=float, help="Human height in meters.")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if not args.src_folder.is_dir():
        parser.error("--src_folder must be an existing directory")
    if not np.isfinite(args.target_fps) or args.target_fps <= 0:
        parser.error("--target_fps must be positive and finite")
    if args.human_height is not None and (
        not np.isfinite(args.human_height) or args.human_height <= 0
    ):
        parser.error("--human-height must be positive and finite")
    if args.format != "auto":
        bvh_source(parser, args.format, args.robot)

    files = sorted(args.src_folder.rglob("*.bvh"))
    if not files:
        parser.error(f"No BVH files in {args.src_folder}")
    kinematics = None
    failed = []
    for path in tqdm(files, desc="Retargeting files"):
        target = args.tgt_folder / path.relative_to(args.src_folder).with_suffix(".pkl")
        if target.exists() and not args.override:
            continue
        try:
            frames, height, fps, format = load_bvh_motion(path, args.format)
            source = f"bvh_{format}"
            retargeter = GeneralMotionRetargeting(
                source,
                args.robot,
                actual_human_height=args.human_height or height,
                verbose=False,
            )
            qpos = np.asarray([retargeter.retarget(frame) for frame in frames])
            qpos = resample_qpos(qpos, fps, args.target_fps)

            if kinematics is None:
                kinematics = KinematicsModel(retargeter.xml_file, device=args.device)
            num_frames = len(qpos)
            identity_pos = torch.zeros((num_frames, 3), device=args.device)
            identity_rot = torch.zeros((num_frames, 4), device=args.device)
            identity_rot[:, -1] = 1
            joints = torch.as_tensor(qpos[:, 7:], device=args.device, dtype=torch.float)
            local_body_pos, _ = kinematics.forward_kinematics(
                identity_pos, identity_rot, joints
            )
            save_bvh_motion(
                target,
                qpos,
                args.target_fps,
                local_body_pos.detach().cpu().numpy(),
                kinematics.body_names,
            )
        except (OSError, KeyError, ValueError) as exc:
            failed.append(path)
            tqdm.write(f"{path}: {exc}")

    if failed:
        raise SystemExit(f"Failed to convert {len(failed)} of {len(files)} BVH files.")


if __name__ == "__main__":
    main()
