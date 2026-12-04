import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import redis

from general_motion_retargeting import GeneralMotionRetargeting, RobotMotionViewer
from general_motion_retargeting.live.ik_diagnostics import IKDiagnostics
from general_motion_retargeting.live.neuron import (
    LAYOUTS,
    avatar_to_frame,
    load_sdk,
    mimic_observation,
)
from general_motion_retargeting.live.nokov import required_bones
from general_motion_retargeting.utils.lafan1 import load_bvh_file


def stream(args, sdk, retargeter, publisher, on_pose, diagnostics=None):
    required = required_bones(retargeter)
    settings = sdk.MCPSettings()
    settings.set_udp(args.udp_port)
    settings.set_bvh_rotation(2)  # YXZ BVH broadcast from Axis Studio
    app = sdk.MCPApplication()
    app.set_settings(settings)
    success, error = app.open()
    if not success:
        raise RuntimeError(f"MocapApi could not open UDP {args.udp_port}: {error}")
    previous = None
    last_sample = 0.0
    interval = 1 / args.fps
    invalid_bones = None
    try:
        while True:
            tick = monotonic()
            frame = None
            for event in app.poll_next_event():
                if event.event_type == sdk.MCPEventType.AvatarUpdated:
                    avatar = sdk.MCPAvatar(event.event_data.avatar_handle)
                    frame = avatar_to_frame(avatar, args.quat_order)

            if frame is not None:
                missing = required - frame.keys()
                if missing != invalid_bones and missing:
                    print(f"Waiting for Neuron bones: {', '.join(sorted(missing))}")
                invalid_bones = missing
                if not missing:
                    qpos = retargeter.retarget(
                        frame,
                        diagnostics=diagnostics is not None,
                        max_updates=args.max_iter,
                        error_tol=args.error_tol,
                    )
                    if diagnostics is not None:
                        diagnostics.record(retargeter, monotonic() - tick)
                    dt = tick - last_sample
                    if previous is not None and 0 < dt < 1:
                        qpos[7:] = 0.8 * qpos[7:] + 0.2 * previous[7:]
                    observation = mimic_observation(
                        qpos, previous, dt, args.robot, args.layout
                    )
                    publisher.set(
                        args.redis_key,
                        json.dumps(observation.tolist(), allow_nan=False),
                    )
                    previous, last_sample = qpos, tick
                    if not on_pose(qpos):
                        break
            sleep(max(0.0, interval - (monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


def main(argv=None, *, g1_full=False, plot=False):
    parser = argparse.ArgumentParser(
        description="Retarget Perception Neuron BVH broadcasts to Redis."
    )
    parser.add_argument(
        "--sdk-dir", type=Path, default=os.environ.get("NOITOM_SDK_DIR")
    )
    parser.add_argument("--template_bvh", "--template-bvh", type=Path)
    parser.add_argument("--udp_port", "--udp-port", type=int, default=7012)
    parser.add_argument(
        "--robot", choices=sorted(LAYOUTS), default="unitree_g1" if g1_full else "oli"
    )
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--human-height", type=float, default=1.70)
    parser.add_argument("--quat-order", choices=["wxyz", "xyzw"], default="wxyz")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--redis-url", default="redis://localhost:6379/0")
    parser.add_argument("--redis-key")
    parser.add_argument(
        "--layout",
        choices=sorted({name for layouts in LAYOUTS.values() for name in layouts}),
    )
    parser.add_argument("--max_iter", "--max-iter", type=int)
    parser.add_argument("--error_tol", "--error-tol", type=float)
    parser.add_argument(
        "--log-dir", type=Path, default=Path("neuron_ik_logs") if plot else None
    )
    parser.add_argument("--save_plots", "--save-plots", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.udp_port <= 65535:
        parser.error("--udp-port must be between 1 and 65535")
    if not all(np.isfinite(v) and v > 0 for v in (args.fps, args.human_height)):
        parser.error("FPS and human height must be positive and finite")
    if args.max_iter is not None and args.max_iter < 1:
        parser.error("--max-iter must be positive")
    if args.error_tol is not None and (
        not np.isfinite(args.error_tol) or args.error_tol <= 0
    ):
        parser.error("--error-tol must be positive and finite")
    if args.save_plots and args.log_dir is None:
        parser.error("--save-plots requires --log-dir")
    layouts = LAYOUTS[args.robot]
    args.layout = args.layout or (
        layouts[1]
        if (g1_full and args.robot == "unitree_g1") or (plot and args.robot == "oli")
        else layouts[0]
    )
    if args.layout not in layouts:
        parser.error(f"{args.robot} supports these layouts: {', '.join(layouts)}")
    if args.redis_key is None:
        args.redis_key = f"action_mimic_{args.robot}"
        if args.layout != layouts[0]:
            args.redis_key += f"_{args.layout}"

    retargeter = GeneralMotionRetargeting(
        "bvh_neuron", args.robot, actual_human_height=args.human_height, verbose=False
    )
    if args.template_bvh:
        frames, _ = load_bvh_file(args.template_bvh, "neuron")
        missing = required_bones(retargeter) - frames[0].keys()
        if missing:
            parser.error(f"Template BVH is missing bones: {', '.join(sorted(missing))}")

    try:
        sdk = load_sdk(args.sdk_dir)
    except (ImportError, OSError) as exc:
        parser.exit(
            1,
            f"Cannot load Noitom MocapApi. Set --sdk-dir to the SDK directory: {exc}\n",
        )
    with ExitStack() as cleanup:
        publisher = redis.Redis.from_url(
            args.redis_url, socket_timeout=2, socket_connect_timeout=2
        )
        cleanup.callback(publisher.close)
        try:
            publisher.ping()
        except redis.RedisError as exc:
            parser.exit(1, f"Redis is unavailable: {exc}\n")
        diagnostics = (
            IKDiagnostics(args.log_dir, cleanup, args.save_plots)
            if args.log_dir
            else None
        )
        viewer = None

        def on_pose(qpos):
            nonlocal viewer
            if args.no_viz:
                return True
            if viewer is None:
                viewer = RobotMotionViewer(args.robot, motion_fps=args.fps)
                cleanup.callback(viewer.close)
            if not viewer.viewer.is_running():
                return False
            viewer.step(
                qpos[:3],
                qpos[3:7],
                qpos[7:],
                human_motion_data=retargeter.scaled_human_data,
                rate_limit=False,
            )
            return True

        print(
            f"Waiting for Axis Studio on UDP {args.udp_port}. Redis key: {args.redis_key}"
        )
        stream(args, sdk, retargeter, publisher, on_pose, diagnostics)


if __name__ == "__main__":
    main()
