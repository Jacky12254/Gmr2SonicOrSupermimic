import csv
import json
import pickle
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from general_motion_retargeting import GeneralMotionRetargeting
from general_motion_retargeting.live.neuron import NEURON_PARENTS, mimic_observation
from general_motion_retargeting.live.nokov import NOKOV_BONES, NokovPoseBuffer
from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.bvh_motion import resample_qpos
from general_motion_retargeting.utils.lafan1 import (
    Y_UP_TO_Z_UP,
    load_bvh_file,
    load_bvh_motion,
)
from scripts import bvh_to_robot, bvh_to_robot_dataset, neuron_to_robot_redis
from scripts import nokov_vrpn_to_robot_realtime as nokov_cli

# A small standing skeleton in centimeters, in the Y-up input frame.
OFFSETS = {
    "Hips": (0, 100, 0),
    "Spine": (0, 12, 0),
    "Spine1": (0, 10, 0),
    "Spine2": (0, 10, 0),
}
for side, sign in (("Left", 1), ("Right", -1)):
    OFFSETS.update(
        {
            f"{side}Shoulder": (0, 5, 12 * sign),
            f"{side}Arm": (0, 0, 10 * sign),
            f"{side}ForeArm": (0, 0, 24 * sign),
            f"{side}Hand": (0, 0, 23 * sign),
            f"{side}UpLeg": (0, -5, 10 * sign),
            f"{side}Leg": (0, -41, 0),
            f"{side}Foot": (0, -40, 0),
        }
    )


def write_bvh(path, toe_suffix):
    parents = NEURON_PARENTS.copy()
    if toe_suffix:
        parents.update(
            {f"{side}{toe_suffix}": f"{side}Foot" for side in ("Left", "Right")}
        )

    def joint_lines(name):
        parent = parents[name]
        offset = " ".join(
            map(str, OFFSETS.get(name, (10, 0, 0)) if parent else (0, 0, 0))
        )
        channels = "6 Xposition Yposition Zposition" if parent is None else "3"
        lines = [
            f"{'ROOT' if parent is None else 'JOINT'} {name}",
            "{",
            f"OFFSET {offset}",
            f"CHANNELS {channels} Zrotation Xrotation Yrotation",
        ]
        for child, ancestor in parents.items():
            if ancestor == name:
                lines.extend(joint_lines(child))
        return [*lines, "}"]

    lines = [
        "HIERARCHY",
        *joint_lines("Hips"),
        "MOTION",
        "Frames: 5",
        "Frame Time: 0.01",
    ]
    for index in range(5):
        lines.append(" ".join(map(str, [index, 100, 0] + [0] * (3 * len(parents)))))
    path.write_text("\n".join(lines) + "\n")


def pose_message(xyz, quat=(0, 0, 0, 1)):
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(**dict(zip("xyz", xyz))),
            orientation=SimpleNamespace(**dict(zip("xyzw", quat))),
        )
    )


@pytest.mark.parametrize(
    "suffix,expected", [("Toe", "lafan1"), ("ToeBase", "nokov"), (None, "neuron")]
)
def test_bvh_format_rate_and_legacy_api(tmp_path, suffix, expected):
    sample = tmp_path / "sample.bvh"
    write_bvh(sample, suffix)
    frames, height, fps, detected = load_bvh_motion(sample)
    original_frames, old_height = load_bvh_file(sample, expected)
    assert (len(frames), fps, detected) == (5, 100, expected)
    assert old_height == height
    np.testing.assert_allclose(frames[0]["Hips"][0], [0, 0, 1], atol=1e-15)
    for auto, explicit in zip(
        frames[0]["LeftFootMod"], original_frames[0]["LeftFootMod"]
    ):
        np.testing.assert_array_equal(auto, explicit)
    np.testing.assert_array_equal(frames[0]["LeftFootMod"][0], frames[0]["LeftFoot"][0])


@pytest.mark.parametrize(
    "fmt,robot,toe",
    [
        ("lafan1", "unitree_g1", "Toe"),
        ("nokov", "oli", "ToeBase"),
        ("neuron", "oli", None),
    ],
)
def test_single_bvh_cli(tmp_path, monkeypatch, fmt, robot, toe):
    sample = tmp_path / "sample.bvh"
    target = tmp_path / "out.pkl"
    write_bvh(sample, toe)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bvh_to_robot",
            "--bvh_file",
            str(sample),
            "--robot",
            robot,
            "--format",
            fmt,
            "--no-viz",
            "--save_path",
            str(target),
        ],
    )
    bvh_to_robot.main()
    with target.open("rb") as fd:
        motion = pickle.load(fd)
    assert motion["fps"] == 100
    assert motion["dof_pos"].shape == (5, 29)
    assert np.isfinite(motion["dof_pos"]).all()
    np.testing.assert_allclose(np.linalg.norm(motion["root_rot"], axis=1), 1.0)


def test_oli_batch_export_on_cpu(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    write_bvh(source / "sample.bvh", "ToeBase")
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bvh_to_robot_dataset",
            "--src_folder",
            str(source),
            "--tgt_folder",
            str(output),
            "--format",
            "auto",
            "--robot",
            "oli",
            "--tgt_fps",
            "50",
            "--device",
            "cpu",
        ],
    )
    bvh_to_robot_dataset.main()
    with (output / "sample.pkl").open("rb") as fd:
        motion = pickle.load(fd)
    assert motion["fps"] == 50
    assert motion["dof_pos"].shape == (3, 29)
    assert motion["local_body_pos"].shape == (3, len(motion["link_body_list"]), 3)
    assert np.isfinite(motion["local_body_pos"]).all()


def test_resampling_uses_shortest_quaternion_arc():
    poses = np.zeros((2, 36))
    poses[:, 3:7] = Rotation.from_euler("z", [[170], [190]], degrees=True).as_quat(
        scalar_first=True
    )
    poses[1, 3:7] *= -1
    poses[1, 0] = 2
    result = resample_qpos(poses, 30, 60)
    assert len(result) == 3
    np.testing.assert_allclose(result[1, [0, 3, 4, 5, 6]], [1, 0, 0, 0, 1], atol=1e-14)


@pytest.mark.parametrize("dof", [23, 29, 31])
def test_oli_models(dof):
    xml = ROBOT_XML_DICT["oli"].with_name(f"HU_D04_01_{dof}_dof.xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert model.nq == 7 + dof
    assert model.body("base_link").id > 0


def test_nokov_fresh_bones_and_fallback(monkeypatch):
    now = 1.0
    monkeypatch.setattr("general_motion_retargeting.live.nokov.monotonic", lambda: now)
    buffer = NokovPoseBuffer({"Hips", "LeftFootMod"})
    buffer.update("Hips", pose_message([0, 1, 0]))
    assert buffer.take() is None
    now = 1.2
    buffer.update("LeftFoot", pose_message([0, 0, 0]))
    assert buffer.take() is None
    buffer.update("Hips", pose_message([0, 1, 0], quat=(0, 0, 0, 0)))
    assert buffer.take() is None
    buffer.update("Hips", pose_message([0, 1, 0]))
    frame = buffer.take()
    np.testing.assert_allclose(frame["Hips"][0], [0, 0, 1], atol=1e-15)
    np.testing.assert_array_equal(frame["LeftFootMod"][1], frame["LeftFoot"][1])
    assert buffer.take() is None


@pytest.mark.parametrize("numbered", [False, True])
def test_nokov_main_with_ros_pose_messages(tmp_path, monkeypatch, numbered):
    subscriptions = {}
    events = []
    node = SimpleNamespace(
        create_subscription=lambda _, topic, cb, __: subscriptions.update({topic: cb}),
        create_timer=lambda _, callback: events.append(callback),
        get_logger=lambda: SimpleNamespace(info=lambda msg: None),
        destroy_node=lambda: events.append("destroyed"),
    )

    def spin(_):
        positions = {}
        for bone, parent in NEURON_PARENTS.items():
            positions[bone] = np.asarray(OFFSETS[bone], dtype=float) / 100
            if parent is not None:
                positions[bone] += positions[parent]
            if numbered:
                topic = f"/tracker{NOKOV_BONES.index(bone)}/pose"
                position = Y_UP_TO_Z_UP.apply(positions[bone])
                orientation = Y_UP_TO_Z_UP.as_quat()
            else:
                topic = f"/capture_{bone}/pose"
                position = positions[bone]
                orientation = (0, 0, 0, 1)
            subscriptions[topic](pose_message(position, orientation))
        events[0]()
        events[0]()

    fake_ros = SimpleNamespace(
        init=lambda: None,
        try_shutdown=lambda: events.append("shutdown"),
        create_node=lambda _: node,
        spin=spin,
    )
    monkeypatch.setitem(sys.modules, "rclpy", fake_ros)
    monkeypatch.setitem(
        sys.modules, "rclpy.qos", SimpleNamespace(qos_profile_sensor_data=object())
    )
    monkeypatch.setitem(
        sys.modules,
        "rclpy.executors",
        SimpleNamespace(ExternalShutdownException=RuntimeError),
    )
    monkeypatch.setitem(
        sys.modules, "geometry_msgs.msg", SimpleNamespace(PoseStamped=object())
    )
    output = tmp_path / "out.pkl"
    nokov_cli.main(
        [
            "--body-name",
            "capture",
            "--no-viz",
            "--robot",
            "oli",
            "--save_output",
            "--output_file",
            str(output),
        ],
        numbered=numbered,
    )
    with output.open("rb") as fd:
        motion = pickle.load(fd)
    assert motion["dof_pos"].shape == (1, 29)
    assert np.isfinite(motion["dof_pos"]).all()
    assert events[-2:] == ["destroyed", "shutdown"]


@pytest.mark.parametrize(
    "robot,layout,indices",
    [
        ("unitree_g1", "g1-33", np.r_[0:20, 22:27]),
        ("unitree_g1", "g1-39", np.r_[0:29, 0, 0]),
        ("oli", "oli-31", np.r_[0:19, 22:26]),
        ("oli", "oli-39", np.r_[0:19, 0, 0, 0, 22:26, 0, 0, 0, 0, 0]),
    ],
)
def test_mimic_observation_layout_has_expected_joint_order(robot, layout, indices):
    qpos = np.r_[[0, 0, 1, 1, 0, 0, 0], np.arange(29)]
    observation = mimic_observation(qpos, None, 0, robot, layout)
    np.testing.assert_array_equal(observation[:8], [1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(observation[8:], indices)


class FakeMocapApp:
    def __init__(self):
        self.poll_count = 0
        self.closed = False

    def set_settings(self, settings):
        pass

    def open(self):
        return True, ""

    def poll_next_event(self):
        self.poll_count += 1
        if self.poll_count == 4:
            raise KeyboardInterrupt
        if self.poll_count == 2:
            return []
        return [
            SimpleNamespace(
                event_type=1, event_data=SimpleNamespace(avatar_handle=self.poll_count)
            )
        ]

    def close(self):
        self.closed = True


def test_neuron_main_to_redis_and_ik_diagnostics(tmp_path, monkeypatch):
    app = FakeMocapApp()
    calls = []
    publisher = SimpleNamespace(
        set=lambda key, value: calls.append((key, json.loads(value))),
        ping=lambda: True,
        close=lambda: calls.append("closed"),
    )

    def make_avatar(handle):
        offsets = OFFSETS if handle == 3 else {"Hips": OFFSETS["Hips"]}
        joints = [
            SimpleNamespace(
                get_name=lambda n=name: n,
                get_local_position=lambda p=pos: p,
                get_local_rotation=lambda: (1.0, 0.0, 0.0, 0.0),
            )
            for name, pos in offsets.items()
        ]
        return SimpleNamespace(get_joints=lambda: joints)

    sdk = SimpleNamespace(
        MCPSettings=lambda: SimpleNamespace(
            set_udp=lambda _: None, set_bvh_rotation=lambda _: None
        ),
        MCPApplication=lambda: app,
        MCPAvatar=make_avatar,
        MCPEventType=SimpleNamespace(AvatarUpdated=1),
    )
    monkeypatch.setattr(neuron_to_robot_redis, "load_sdk", lambda _: sdk)
    monkeypatch.setattr(
        neuron_to_robot_redis.redis.Redis, "from_url", lambda *a, **k: publisher
    )
    monkeypatch.setattr(neuron_to_robot_redis, "sleep", lambda _: None)

    neuron_to_robot_redis.main(
        [
            "--robot",
            "oli",
            "--no-viz",
            "--log-dir",
            str(tmp_path),
            "--save-plots",
            "--max-iter",
            "3",
            "--error-tol",
            "0.001",
        ]
    )
    assert app.closed
    assert len(calls) == 2
    key, observation = calls[0]
    assert key == "action_mimic_oli"
    assert len(observation) == 39 and np.isfinite(observation).all()
    assert calls[1] == "closed"
    with (tmp_path / "ik_frames.csv").open() as fd:
        metrics = list(csv.DictReader(fd))
    assert len(metrics) == 2
    assert all(0 <= int(m["updates"]) <= 3 for m in metrics)
    assert (tmp_path / "ik_keypoints.csv").stat().st_size > 100
    assert (tmp_path / "ik_error.png").is_file()


def test_oli_smplx_ik():
    from synthetic_motion import build_frames

    retargeter = GeneralMotionRetargeting("smplx", "oli", verbose=False)
    frames = build_frames()
    qpos = retargeter.retarget(frames[0])
    assert qpos.shape == (36,) and np.isfinite(qpos).all()
