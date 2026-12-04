"""Convert a trusted GMR Unitree G1 pickle into a SuperMimic motion NPZ."""

import argparse
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

GMR_G1_XML = (
    Path(__file__).resolve().parents[1] / "assets/unitree_g1/g1_mocap_29dof.xml"
)
TARGET_FPS = 50


def g1_joint_names(xml_path: Path) -> list[str]:
    """Derive the G1 hinge column order from the model's worldbody."""
    world = ET.parse(xml_path).getroot().find("worldbody")
    if world is None:
        raise ValueError(f"No worldbody in {xml_path}.")
    names = [
        joint.attrib["name"]
        for joint in world.iter("joint")
        if joint.get("type", "hinge") == "hinge"
    ]
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError(f"Expected 29 uniquely named G1 hinge joints in {xml_path}.")
    return names


def convert_motion(
    source: Path, quat_order: str, target_g1_xml: Path | None = None
) -> dict[str, np.ndarray]:
    # Pickle can execute code when loaded. Read only motion files you trust.
    with source.open("rb") as file:
        motion = pickle.load(file)
    fields = ("root_pos", "root_rot", "dof_pos")
    if not isinstance(motion, dict) or not all(
        key in motion for key in (*fields, "fps")
    ):
        raise ValueError(
            "Expected a GMR PKL containing root_pos, root_rot, dof_pos, and fps."
        )
    fps = float(motion["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Input fps must be positive and finite.")

    source_names = g1_joint_names(GMR_G1_XML)
    # The stock mjlab_research G1 has the same joint order as GMR's G1.
    target_names = g1_joint_names(target_g1_xml) if target_g1_xml else source_names
    if set(target_names) != set(source_names):
        raise ValueError(
            "The target G1 model and GMR G1 model must use the same joint names."
        )
    joint_order = [source_names.index(name) for name in target_names]

    root, quat, joints = (np.asarray(motion[key], dtype=np.float64) for key in fields)
    frames = len(root) if root.ndim == 2 else 0
    if frames < 2 or (root.shape, quat.shape, joints.shape) != (
        (frames, 3),
        (frames, 4),
        (frames, len(source_names)),
    ):
        raise ValueError(
            "Expected at least two G1 frames with 3 root, 4 quaternion, and 29 joint values."
        )
    if not all(np.isfinite(array).all() for array in (root, quat, joints)):
        raise ValueError("Motion arrays must contain only finite values.")

    dt = 1.0 / TARGET_FPS
    source_times = np.arange(frames) / fps
    duration = source_times[-1]
    output_frames = int(np.floor(duration * TARGET_FPS + 1e-9)) + 1
    if output_frames < 2:
        raise ValueError("The motion is too short for two frames at 50 Hz.")
    times = np.minimum(np.arange(output_frames) * dt, duration)
    root_pos = np.column_stack(
        [np.interp(times, source_times, axis) for axis in root.T]
    )
    joint_pos = np.column_stack(
        [np.interp(times, source_times, joints[:, index]) for index in joint_order]
    )
    quat_xyzw = quat[:, [1, 2, 3, 0]] if quat_order == "wxyz" else quat
    rotation = Slerp(source_times, Rotation.from_quat(quat_xyzw))(times)

    # A world-frame relative rotation is R_after * inverse(R_before).
    frame = np.arange(output_frames)
    before = np.maximum(frame - 1, 0)
    after = np.minimum(frame + 1, output_frames - 1)
    root_ang_vel = (rotation[after] * rotation[before].inv()).as_rotvec()
    root_ang_vel /= ((after - before) * dt)[:, None]

    return {
        "fps": np.array([TARGET_FPS], dtype=np.float32),
        "joint_names": np.asarray(target_names, dtype=str),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": np.gradient(joint_pos, dt, axis=0).astype(np.float32),
        "root_pos_w": root_pos.astype(np.float32),
        "root_quat_w": rotation.as_quat()[:, [3, 0, 1, 2]].astype(np.float32),
        "root_lin_vel_w": np.gradient(root_pos, dt, axis=0).astype(np.float32),
        "root_ang_vel_w": root_ang_vel.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="GMR 29-DoF Unitree G1 pickle.")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path.")
    parser.add_argument(
        "--quat-order",
        choices=("wxyz", "xyzw"),
        required=True,
        help="GMR root quaternion order. Xsens uses wxyz. LAFAN1, Nokov, and SMPL-X use xyzw.",
    )
    parser.add_argument(
        "--target-g1-xml",
        type=Path,
        help="Optional mjlab_research G1 MJCF to derive the target joint order.",
    )
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    try:
        arrays = convert_motion(args.input, args.quat_order, args.target_g1_xml)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **arrays)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        ET.ParseError,
        pickle.UnpicklingError,
    ) as exc:
        parser.error(str(exc))
    print(
        f"Saved {len(arrays['joint_pos'])} frames at {TARGET_FPS} Hz to {args.output}"
    )


if __name__ == "__main__":
    main()
