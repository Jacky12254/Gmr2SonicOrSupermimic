import numpy as np
from scipy.spatial.transform import Rotation as R

import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh


def detect_bvh_format(bones):
    """Auto-detect BVH format based on available bone names."""
    bone_set = set(bones)
    if "LeftToeBase" in bone_set and "RightToeBase" in bone_set:
        return "nokov"
    elif "LeftToe" in bone_set and "RightToe" in bone_set:
        return "lafan1"
    else:
        # No toe bones at all — fall back to using foot orientation
        return "no_toe"
    
def load_bvh_file(bvh_file, format="auto"):
    """
    Must return a dictionary with the following structure:
    {
        "Hips": (position, orientation),
        "Spine": (position, orientation),
        ...
    }
    """
    data = read_bvh(bvh_file)
    global_data = utils.quat_fk(data.quats, data.pos, data.parents)

    if format == "auto":
        format = detect_bvh_format(data.bones)

    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    # # 确保 1:1 映射，只处理 Y-up 到机器人的转换
    # # 动捕 X (左右) -> 机器人 Y (左右)
    # # 动捕 Y (上下) -> 机器人 Z (上下)
    # # 动捕 Z (前后) -> 机器人 X (前后)
    # rotation_matrix = np.array([
    #     [0, 0, 1],   # X_robot = Z_mocap (前)
    #     [1, 0, 0],   # Y_robot = X_mocap (左)
    #     [0, 1, 0]    # Z_robot = Y_mocap (上)
    # ])
    # rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    frames = []
    for frame in range(data.pos.shape[0]):
        result = {}
        for i, bone in enumerate(data.bones):
            orientation = utils.quat_mul(rotation_quat, global_data[0][frame, i])
            position = global_data[1][frame, i] @ rotation_matrix.T / 100  # cm to m

            # # 核心修正代码：解决左右交叉 ---
            # # 强制翻转 Y 轴（左右轴）来实现镜像对齐
            # position[1] = -position[1]

            result[bone] = [position, orientation]
            
        if format == "lafan1":
            # Add modified foot pose
            result["LeftFootMod"] = [result["LeftFoot"][0], result["LeftToe"][1]]
            result["RightFootMod"] = [result["RightFoot"][0], result["RightToe"][1]]
        elif format == "nokov":
            result["LeftFootMod"] = [result["LeftFoot"][0], result["LeftToeBase"][1]]
            result["RightFootMod"] = [result["RightFoot"][0], result["RightToeBase"][1]]
        elif format in ("neuron","no_toe"):
            result["LeftFootMod"] = [result["LeftFoot"][0], result["LeftFoot"][1]]
            result["RightFootMod"] = [result["RightFoot"][0], result["RightFoot"][1]]
        else:
            raise ValueError(f"Invalid format: {format}")
            
        frames.append(result)
    
    #human_height = result["Head"][0][2] - min(result["LeftFootMod"][0][2], result["RightFootMod"][0][2])
    #human_height = human_height + 0.2  # cm to m
    #print(human_height)
    human_height = 1.6  # cm to m
  

    src_fps = round(1.0 / data.frametime) if data.frametime else 30

    return frames, human_height, src_fps


