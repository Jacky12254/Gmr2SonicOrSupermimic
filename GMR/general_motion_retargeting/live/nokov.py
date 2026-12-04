from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ..utils.lafan1 import Y_UP_TO_Z_UP, add_foot_targets

# Tracker index order used by the numbered Xingying bridge.
NOKOV_BONES = (
    "Hips",
    "Spine",
    "Spine1",
    "Spine2",
    "Spine3",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "Neck",
    "Head",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
)


def required_bones(retargeter):
    bones = {retargeter.human_root_name}
    if retargeter.use_ik_match_table1:
        bones.update(retargeter.human_body_to_task1)
    if retargeter.use_ik_match_table2:
        bones.update(retargeter.human_body_to_task2)
    return bones


class NokovPoseBuffer:
    """Collect ROS poses until the required bones form a fresh, complete pose."""

    def __init__(self, required, *, up_axis="y", max_age=0.1):
        self.required = {
            name.removesuffix("Mod") if name.endswith("FootMod") else name
            for name in required
        }
        self.axis_rotation = Y_UP_TO_Z_UP if up_axis == "y" else Rotation.identity()
        self.max_age = max_age
        self.poses = {}
        self.pending = set()

    def update(self, name, msg):
        position = msg.pose.position
        orientation = msg.pose.orientation
        xyz = np.array([position.x, position.y, position.z])
        xyzw = np.array([orientation.x, orientation.y, orientation.z, orientation.w])
        if not np.isfinite(xyz).all() or not np.isfinite(xyzw).all() or not xyzw.any():
            self.poses.pop(name, None)
            self.pending.discard(name)
            return
        self.poses[name] = (
            [
                self.axis_rotation.apply(xyz),
                (self.axis_rotation * Rotation.from_quat(xyzw)).as_quat(
                    scalar_first=True
                ),
            ],
            monotonic(),
        )
        self.pending.add(name)

    def take(self):
        if not self.required <= self.pending:
            return None
        now = monotonic()
        frame = {
            name: pose
            for name, (pose, timestamp) in self.poses.items()
            if now - timestamp <= self.max_age
        }
        if not self.required <= frame.keys():
            self.pending.intersection_update(frame)
            return None
        self.pending.clear()
        add_foot_targets(frame, "ToeBase")
        return frame
