import numpy as np
from scipy.spatial.transform import Rotation

from .lafan_vendor import utils
from .lafan_vendor.extract import read_bvh

BVH_FORMATS = ("lafan1", "nokov", "neuron")
Y_UP_TO_Z_UP = Rotation.from_rotvec([np.pi / 2, 0, 0])


def detect_bvh_format(bones):
    names = set(bones)
    if {"LeftToeBase", "RightToeBase"} <= names:
        return "nokov"
    if {"LeftToe", "RightToe"} <= names:
        return "lafan1"
    return "neuron"


def add_foot_targets(frame, toe_suffix=None):
    for side in ("Left", "Right"):
        foot = frame.get(f"{side}Foot")
        if foot is not None:
            toe = frame.get(f"{side}{toe_suffix}", foot) if toe_suffix else foot
            frame[f"{side}FootMod"] = [foot[0], toe[1]]


def load_bvh_motion(bvh_file, format="auto"):
    """Return poses, nominal human height, source FPS, and resolved BVH format."""
    if format not in ("auto", *BVH_FORMATS):
        raise ValueError(f"Invalid BVH format: {format}")
    data = read_bvh(bvh_file)
    if format == "auto":
        format = detect_bvh_format(data.bones)

    orientations, positions = utils.quat_fk(data.quats, data.pos, data.parents)
    rotated_pos = positions @ Y_UP_TO_Z_UP.as_matrix().T / 100
    rotated_quat = utils.quat_mul(Y_UP_TO_Z_UP.as_quat(scalar_first=True), orientations)
    toe_suffix = {"lafan1": "Toe", "nokov": "ToeBase"}.get(format)
    frames = []
    for positions, orientations in zip(rotated_pos, rotated_quat):
        frame = {
            name: [pos, quat]
            for name, pos, quat in zip(data.bones, positions, orientations)
        }
        add_foot_targets(frame, toe_suffix)
        frames.append(frame)
    if not frames:
        raise ValueError(f"BVH has no frames: {bvh_file}")

    fps = 1 / data.frametime if data.frametime and data.frametime > 0 else 30.0
    # Frame Time is often rounded to a few decimals in the BVH header.
    if abs(fps - round(fps)) < 0.01:
        fps = float(round(fps))
    height = 1.6 if format == "neuron" else 1.75
    return frames, height, fps, format


def load_bvh_file(bvh_file, format="lafan1"):
    """Return poses and nominal human height for existing callers."""
    frames, height, _, _ = load_bvh_motion(bvh_file, format)
    return frames, height
