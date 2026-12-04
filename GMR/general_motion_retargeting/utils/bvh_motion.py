import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from ..params import IK_CONFIG_DICT
from .lafan1 import BVH_FORMATS


def bvh_robot_choices():
    return sorted(
        {robot for fmt in BVH_FORMATS for robot in IK_CONFIG_DICT[f"bvh_{fmt}"]}
    )


def bvh_source(parser, format, robot):
    source = f"bvh_{format}"
    supported = IK_CONFIG_DICT[source]
    if robot not in supported:
        parser.error(
            f"BVH format {format} does not support {robot}. "
            f"Choose from: {', '.join(sorted(supported))}."
        )
    return source


def resample_qpos(qpos, source_fps, target_fps):
    """Resample MuJoCo poses with linear translation/joints and SLERP for rotation."""
    if source_fps == target_fps or len(qpos) <= 1:
        return qpos
    source_times = np.arange(len(qpos)) / source_fps
    samples = np.arange(round(source_times[-1] * target_fps) + 1) / target_fps
    samples = np.minimum(samples, source_times[-1])
    result = interp1d(source_times, qpos, axis=0)(samples)
    result[:, 3:7] = Slerp(
        source_times, Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    )(samples).as_quat(scalar_first=True)
    return result


def save_bvh_motion(path, qpos, fps, local_body_pos=None, body_names=None):
    motion = {
        "fps": fps,
        "root_pos": qpos[:, :3],
        "root_rot": qpos[:, [4, 5, 6, 3]],
        "dof_pos": qpos[:, 7:],
        "local_body_pos": local_body_pos,
        "link_body_list": body_names,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            pickle.dump(motion, output)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
