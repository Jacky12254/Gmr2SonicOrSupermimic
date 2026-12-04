import importlib
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..utils.lafan1 import Y_UP_TO_Z_UP, add_foot_targets

NEURON_PARENTS = {
    "Hips": None,
    "Spine": "Hips",
    "Spine1": "Spine",
    "Spine2": "Spine1",
}
for side in ("Left", "Right"):
    for parent, child in (
        ("Spine2", "Shoulder"),
        ("Shoulder", "Arm"),
        ("Arm", "ForeArm"),
        ("ForeArm", "Hand"),
        ("Hips", "UpLeg"),
        ("UpLeg", "Leg"),
        ("Leg", "Foot"),
    ):
        NEURON_PARENTS[side + child] = (
            parent if parent in ("Hips", "Spine2") else side + parent
        )

LAYOUTS = {
    "oli": ("oli-39", "oli-31"),
    "unitree_g1": ("g1-33", "g1-39"),
}


def load_sdk(path=None):
    """Load an installed MocapApi or an SDK directory with relative lib paths."""
    if path is None:
        return importlib.import_module("mocap_api")
    path = Path(path).resolve()
    if not (path / "mocap_api.py").is_file():
        raise FileNotFoundError(f"No mocap_api.py under {path}")
    cwd = Path.cwd()
    sys.path.insert(0, str(path))
    try:
        os.chdir(path)
        return importlib.import_module("mocap_api")
    finally:
        os.chdir(cwd)
        sys.path.pop(0)


def avatar_to_frame(avatar, quat_order="wxyz"):
    """Convert Axis Studio's local BVH joints from centimeters to a GMR frame."""
    joints = {joint.get_name(): joint for joint in avatar.get_joints()}
    transforms = {}
    for name, parent in NEURON_PARENTS.items():
        joint = joints.get(name)
        if joint is None or (parent is not None and parent not in transforms):
            continue
        pos = joint.get_local_position()
        quat = joint.get_local_rotation()
        if pos is None or quat is None:
            continue
        pos = np.asarray(pos, dtype=float)
        quat = np.asarray(quat, dtype=float)
        if not np.isfinite(pos).all() or not np.isfinite(quat).all() or not quat.any():
            continue
        rot = Rotation.from_quat(quat, scalar_first=quat_order == "wxyz")
        if parent is not None:
            parent_pos, parent_rot = transforms[parent]
            pos = parent_pos + parent_rot.apply(pos)
            rot = parent_rot * rot
        transforms[name] = pos, rot
    frame = {
        name: [
            Y_UP_TO_Z_UP.apply(pos) / 100,
            (Y_UP_TO_Z_UP * rot).as_quat(scalar_first=True),
        ]
        for name, (pos, rot) in transforms.items()
    }
    add_foot_targets(frame)
    return frame


def mimic_observation(qpos, previous, dt, robot, layout):
    """Encode root state and joints in the selected Redis consumer layout."""
    qpos = np.asarray(qpos, dtype=float)
    if qpos.shape != (36,) or not np.isfinite(qpos).all():
        raise ValueError("Expected finite floating-base qpos for a 29-DoF robot")
    if layout not in LAYOUTS[robot]:
        raise ValueError(f"{layout} is not a valid observation layout for {robot}")

    attitude = Rotation.from_quat(qpos[3:7], scalar_first=True)
    rpy = attitude.as_euler("xyz")
    local_linear = np.zeros(3)
    local_yaw_rate = 0.0
    if previous is not None and 0 < dt < 1:
        local_linear = attitude.inv().apply((qpos[:3] - previous[:3]) / dt)
        last_yaw = Rotation.from_quat(previous[3:7], scalar_first=True).as_euler("xyz")[
            2
        ]
        delta = rpy[2] - last_yaw
        yaw_rate = ((delta + np.pi) % (2 * np.pi) - np.pi) / dt
        local_yaw_rate = attitude.inv().apply([0.0, 0.0, yaw_rate])[2]

    joints = qpos[7:]
    if layout == "g1-33":
        joints = joints[np.r_[0:20, 22:27]]
    elif layout == "g1-39":
        joints = np.r_[joints, 0, 0]
    else:
        active = np.r_[0:19, 22:26]
        if layout == "oli-31":
            joints = joints[active]
        else:
            # The legacy 39-value profile reserves slots for wrists and head.
            padded = np.zeros(31)
            padded[active] = joints[active]
            joints = padded
    return np.r_[qpos[2], rpy, local_linear, local_yaw_rate, joints]
