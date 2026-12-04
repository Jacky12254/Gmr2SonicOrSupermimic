import argparse
from itertools import cycle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from general_motion_retargeting import GeneralMotionRetargeting, RobotMotionViewer
from general_motion_retargeting.utils.bvh_motion import (
    bvh_robot_choices,
    bvh_source,
    save_bvh_motion,
)
from general_motion_retargeting.utils.lafan1 import BVH_FORMATS, load_bvh_motion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bvh_file", type=Path, required=True)
    parser.add_argument("--format", choices=["auto", *BVH_FORMATS], default="lafan1")
    parser.add_argument("--robot", choices=bvh_robot_choices(), default="unitree_g1")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_path", default="videos/example.mp4")
    parser.add_argument("--rate_limit", action="store_true")
    parser.add_argument("--save_path", type=Path)
    parser.add_argument(
        "--motion_fps", type=float, help="Override the BVH playback FPS."
    )
    parser.add_argument("--human-height", type=float, help="Human height in meters.")
    parser.add_argument("--no-viz", action="store_true")
    args = parser.parse_args()
    if args.no_viz and (args.loop or args.record_video):
        parser.error("--no-viz cannot be combined with --loop or --record_video")
    if args.motion_fps is not None and (
        not np.isfinite(args.motion_fps) or args.motion_fps <= 0
    ):
        parser.error("--motion_fps must be positive and finite")
    if args.human_height is not None and (
        not np.isfinite(args.human_height) or args.human_height <= 0
    ):
        parser.error("--human-height must be positive and finite")

    frames, height, fps, format = load_bvh_motion(args.bvh_file, args.format)
    source = bvh_source(parser, format, args.robot)
    fps = args.motion_fps or fps
    retargeter = GeneralMotionRetargeting(
        source, args.robot, actual_human_height=args.human_height or height
    )
    viewer = None
    if not args.no_viz:
        viewer = RobotMotionViewer(
            robot_type=args.robot,
            motion_fps=fps,
            record_video=args.record_video,
            video_path=args.video_path,
        )

    poses = []
    try:
        for frame in tqdm(frames, desc="Retargeting"):
            if viewer is not None and not viewer.viewer.is_running():
                break
            qpos = retargeter.retarget(frame)
            poses.append(qpos)
            if viewer is not None:
                viewer.step(
                    qpos[:3],
                    qpos[3:7],
                    qpos[7:],
                    human_motion_data=retargeter.scaled_human_data,
                    rate_limit=args.rate_limit,
                )

        if args.save_path is not None and poses:
            save_bvh_motion(args.save_path, np.asarray(poses), fps)
            print(f"Saved to {args.save_path}")

        if args.loop:
            for qpos in cycle(poses):
                if not viewer.viewer.is_running():
                    break
                viewer.step(qpos[:3], qpos[3:7], qpos[7:], rate_limit=args.rate_limit)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
