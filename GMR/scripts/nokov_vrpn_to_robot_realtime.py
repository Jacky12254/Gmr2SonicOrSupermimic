import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np

from general_motion_retargeting import (
    IK_CONFIG_DICT,
    GeneralMotionRetargeting,
    RobotMotionViewer,
)
from general_motion_retargeting.live.nokov import (
    NOKOV_BONES,
    NokovPoseBuffer,
    required_bones,
)
from general_motion_retargeting.utils.bvh_motion import save_bvh_motion
from general_motion_retargeting.utils.lafan1 import load_bvh_file


def run(args, topics, retargeter, on_pose):
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import qos_profile_sensor_data
    except ImportError as exc:
        raise SystemExit(
            "Source your ROS 2 environment and use Python with rclpy and geometry_msgs."
        ) from exc

    required = required_bones(retargeter)
    buffer = NokovPoseBuffer(required, up_axis=args.up_axis, max_age=args.max_pose_age)
    ends = set(topics.values())
    missing = buffer.required - ends
    if missing:
        raise SystemExit(
            f"Missing tracker topics for bones: {', '.join(sorted(missing))}"
        )

    with ExitStack() as cleanup:
        rclpy.init()
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node("gmr_nokov_retarget")
        cleanup.callback(node.destroy_node)
        for topic, name in topics.items():
            node.create_subscription(
                PoseStamped,
                topic,
                partial(buffer.update, name),
                qos_profile_sensor_data,
            )

        def tick():
            frame = buffer.take()
            if frame is not None:
                on_pose(retargeter.retarget(frame))

        node.create_timer(1 / args.fps, tick)
        node.get_logger().info(
            f"Waiting for poses on {len(topics)} Nokov tracker topics"
        )
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        except ExternalShutdownException:
            pass


def main(argv=None, *, numbered=False, named=False):
    parser = argparse.ArgumentParser(
        description="Retarget Nokov ROS 2 PoseStamped data."
    )
    parser.add_argument("--body_name", "--body-name", default="lyl")
    parser.add_argument("--topic_prefix", "--topic-prefix")
    parser.add_argument(
        "--trackers", help="Comma-separated tracker names or tracker:bone pairs."
    )
    parser.add_argument(
        "--num_trackers", type=int, choices=range(1, len(NOKOV_BONES) + 1)
    )
    parser.add_argument("--template_bvh", "--template-bvh", type=Path)
    parser.add_argument(
        "--robot",
        choices=sorted(IK_CONFIG_DICT["bvh_nokov"]),
        default="unitree_g1" if named else "oli",
    )
    parser.add_argument(
        "--human-height",
        "--human_height",
        "--actual_human_height",
        type=float,
        default=1.70,
    )
    parser.add_argument("--fps", type=float, default=100)
    parser.add_argument(
        "--up-axis", choices=["y", "z"], default="z" if numbered else "y"
    )
    parser.add_argument("--max-pose-age", type=float, default=0.1)
    viewer_flags = parser.add_mutually_exclusive_group()
    viewer_flags.add_argument("--no-viz", dest="enable_viewer", action="store_false")
    viewer_flags.add_argument(
        "--enable_viewer", dest="enable_viewer", action="store_true"
    )
    parser.set_defaults(enable_viewer=not numbered)
    parser.add_argument("--save_output", action="store_true")
    parser.add_argument(
        "--output_file", type=Path, default=Path("retargeted_motion.pkl")
    )
    args = parser.parse_args(argv)
    if not all(
        np.isfinite(v) and v > 0
        for v in (args.fps, args.human_height, args.max_pose_age)
    ):
        parser.error("FPS, human height, and max pose age must be positive and finite")
    if args.template_bvh is not None:
        load_bvh_file(args.template_bvh, "nokov")

    if args.trackers:
        topics = {}
        for tracker in args.trackers.split(","):
            name, _, bone = tracker.strip().partition(":")
            inferred = name.rsplit("_", 1)[-1]
            topics[f"/{name.lstrip('/')}/pose"] = bone or inferred
    elif numbered or args.topic_prefix is not None:
        prefix = args.topic_prefix or "/tracker"
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        topics = {
            f"{prefix}{index}/pose": bone
            for index, bone in enumerate(NOKOV_BONES[: args.num_trackers])
        }
    else:
        prefix = ("high" if named else args.body_name).rstrip("_")
        topics = {
            f"/{prefix + '_' if prefix else ''}{bone}/pose": bone
            for bone in NOKOV_BONES
        }

    retargeter = GeneralMotionRetargeting(
        "bvh_nokov", args.robot, actual_human_height=args.human_height, verbose=False
    )
    viewer = None
    poses = []
    with ExitStack() as cleanup:

        def on_pose(qpos):
            nonlocal viewer
            if args.save_output:
                poses.append(qpos)
            if args.enable_viewer:
                if viewer is None:
                    viewer = RobotMotionViewer(args.robot, motion_fps=args.fps)
                    cleanup.callback(viewer.close)
                if not viewer.viewer.is_running():
                    raise KeyboardInterrupt
                viewer.step(
                    qpos[:3],
                    qpos[3:7],
                    qpos[7:],
                    human_motion_data=retargeter.scaled_human_data,
                    rate_limit=False,
                )

        run(args, topics, retargeter, on_pose)
    if args.save_output and poses:
        save_bvh_motion(args.output_file, np.asarray(poses), args.fps)


if __name__ == "__main__":
    main()
