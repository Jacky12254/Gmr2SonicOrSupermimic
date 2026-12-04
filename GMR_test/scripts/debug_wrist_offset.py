"""
Analytically compute the correct offset quaternion for right_wrist_yaw_link
by using the BVH T-pose (all joint rotations = identity).

Usage:
    python scripts/debug_wrist_offset.py --bvh data/abc/xiadun1-lyl.bvh
"""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import mujoco
import general_motion_retargeting.utils.lafan_vendor.utils as bvh_utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from general_motion_retargeting.params import ROBOT_XML_DICT

def get_tpose_orientations(bvh_file):
    """Return world-space bone orientations when all joint rotations = identity (T-pose)."""
    data = read_bvh(bvh_file)

    # Build a single frame with identity quats (T-pose), keep root translation from frame 0
    n_joints = len(data.bones)
    identity_quats = np.zeros((1, n_joints, 4))
    identity_quats[:, :, 0] = 1.0   # [w,x,y,z] scalar_first, w=1

    # Root position from offsets (rest pose position)
    root_pos = np.zeros((1, n_joints, 3))
    root_pos[0, :, :] = data.offsets  # use skeleton offsets as rest position

    global_quats, _ = bvh_utils.quat_fk(identity_quats, root_pos, data.parents)

    # Apply same coordinate transform as load_bvh_file
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    result = {}
    for i, bone in enumerate(data.bones):
        orientation = bvh_utils.quat_mul(rotation_quat, global_quats[0, i])
        result[bone] = orientation  # [w,x,y,z]

    return result, data.bones

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bvh", required=True)
    args = parser.parse_args()

    # ── T-pose BVH bone orientations ─────────────────────────────────────────
    tpose, bones = get_tpose_orientations(args.bvh)

    lh = tpose["LeftHand"]
    rh = tpose["RightHand"]
    lh_R = R.from_quat(lh, scalar_first=True)
    rh_R = R.from_quat(rh, scalar_first=True)

    print("BVH T-pose bone orientations:")
    print(f"  LeftHand  quat [w,x,y,z]: {np.round(lh, 6)}")
    print(f"  RightHand quat [w,x,y,z]: {np.round(rh, 6)}")
    print(f"  LeftHand  euler ZYX deg:  {lh_R.as_euler('ZYX', degrees=True).round(2)}")
    print(f"  RightHand euler ZYX deg:  {rh_R.as_euler('ZYX', degrees=True).round(2)}")

    # ── G1 neutral-pose wrist link orientations ───────────────────────────────
    xml_path = str(ROBOT_XML_DICT["unitree_g1"])
    model = mujoco.MjModel.from_xml_path(xml_path)
    data_mj = mujoco.MjData(model)
    mujoco.mj_forward(model, data_mj)

    def get_link_quat(name):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return data_mj.xquat[bid].copy()

    lw = get_link_quat("left_wrist_yaw_link")
    rw = get_link_quat("right_wrist_yaw_link")
    lw_R = R.from_quat(lw, scalar_first=True)
    rw_R = R.from_quat(rw, scalar_first=True)

    print(f"\nG1 neutral-pose wrist link orientations:")
    print(f"  left_wrist_yaw_link  quat: {np.round(lw, 6)}")
    print(f"  right_wrist_yaw_link quat: {np.round(rw, 6)}")
    print(f"  left_wrist_yaw_link  euler ZYX: {lw_R.as_euler('ZYX', degrees=True).round(2)}")
    print(f"  right_wrist_yaw_link euler ZYX: {rw_R.as_euler('ZYX', degrees=True).round(2)}")

    # ── Correct offsets: offset = inv(human_T_pose) * robot_neutral ───────────
    left_offset_R  = lh_R.inv() * lw_R
    right_offset_R = rh_R.inv() * rw_R

    left_offset_q  = left_offset_R.as_quat(scalar_first=True)
    right_offset_q = right_offset_R.as_quat(scalar_first=True)

    print(f"\nCorrect offsets for JSON (from T-pose):")
    print(f"  left_wrist  offset quat [w,x,y,z]: {np.round(left_offset_q, 6)}")
    print(f"  right_wrist offset quat [w,x,y,z]: {np.round(right_offset_q, 6)}")
    print(f"  left_wrist  euler ZYX deg:  {left_offset_R.as_euler('ZYX', degrees=True).round(2)}")
    print(f"  right_wrist euler ZYX deg:  {right_offset_R.as_euler('ZYX', degrees=True).round(2)}")

    print(f"\nVerification - left_wrist offset should be ~identity [1,0,0,0]:")
    print(f"  Got: {np.round(left_offset_q, 4)}")

    # ── Left-Right BVH convention difference (T-pose) ─────────────────────────
    lr_diff = lh_R.inv() * rh_R
    print(f"\nLeft→Right T-pose rotation (BVH axis convention diff):")
    print(f"  quat [w,x,y,z]: {lr_diff.as_quat(scalar_first=True).round(4)}")
    print(f"  euler ZYX deg:  {lr_diff.as_euler('ZYX', degrees=True).round(2)}")

if __name__ == "__main__":
    main()
