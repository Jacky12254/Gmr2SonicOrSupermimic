"""Calculate wrist IK offsets from the BVH and robot rest poses."""

import argparse

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from general_motion_retargeting import ROBOT_XML_DICT
from general_motion_retargeting.utils.lafan1 import Y_UP_TO_Z_UP
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bvh", required=True)
    parser.add_argument("--robot", choices=["unitree_g1", "oli"], default="unitree_g1")
    args = parser.parse_args()

    skeleton = read_bvh(args.bvh)
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        if f"{side.title()}Hand" not in skeleton.bones:
            parser.error(f"BVH is missing {side.title()}Hand")
        body = model.body(f"{side}_wrist_yaw_link")
        # BVH rest rotations are identity before the Y-up to Z-up conversion.
        robot_rotation = Rotation.from_quat(data.xquat[body.id], scalar_first=True)
        offset = Y_UP_TO_Z_UP.inv() * robot_rotation
        quat = offset.as_quat(scalar_first=True)
        print(f"{body.name}: {np.round(quat, 6).tolist()} (wxyz)")


if __name__ == "__main__":
    main()
