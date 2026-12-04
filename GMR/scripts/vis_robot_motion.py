import argparse
import csv
from itertools import cycle
from pathlib import Path

import mujoco

from general_motion_retargeting import (
    ROBOT_XML_DICT,
    RobotMotionViewer,
    load_robot_motion,
)


def export_joint_csv(path, joints, fps, robot):
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[robot]))
    if model.nq != 7 + joints.shape[1]:
        raise ValueError(f"{robot} and the saved motion have different qpos dimensions")
    names = [f"dof_{i}" for i in range(joints.shape[1])]
    for idx, addr in enumerate(model.jnt_qposadr):
        if addr >= 7 and model.jnt_type[idx] in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            names[addr - 7] = model.joint(idx).name or names[addr - 7]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["frame", "time(s)", *names])
        for idx, row in enumerate(joints[: round(fps)]):
            writer.writerow([idx, idx / fps, *row])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=sorted(ROBOT_XML_DICT), default="unitree_g1")
    parser.add_argument("--robot_motion_path", type=Path, required=True)
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_path", default="videos/example.mp4")
    parser.add_argument(
        "--output_folder",
        type=Path,
        help="Export the first second of joint data as CSV.",
    )
    parser.add_argument("--no-viz", action="store_true")
    args = parser.parse_args()
    if args.no_viz and (args.output_folder is None or args.record_video):
        parser.error("--no-viz requires --output_folder and cannot record video")

    _, fps, positions, rotations, joints, _, _ = load_robot_motion(
        args.robot_motion_path
    )
    if args.output_folder is not None:
        path = args.output_folder / f"{args.robot_motion_path.stem}_first1s_dof.csv"
        export_joint_csv(path, joints, fps, args.robot)
        print(f"Saved to {path}")
    if args.no_viz:
        return

    viewer = RobotMotionViewer(
        args.robot,
        motion_fps=fps,
        camera_follow=False,
        record_video=args.record_video,
        video_path=args.video_path,
    )
    try:
        for pos, rot, dof in cycle(zip(positions, rotations, joints)):
            if not viewer.viewer.is_running():
                break
            viewer.step(pos, rot, dof, rate_limit=True)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
