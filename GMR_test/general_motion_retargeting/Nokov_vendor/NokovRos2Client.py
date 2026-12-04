import threading
import queue
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped


@dataclass
class _Pose:
    pos: np.ndarray          # (3,)
    quat_xyzw: np.ndarray    # (4,) ROS: x,y,z,w


class _NokovNode(Node):
    def __init__(self, tracker_names: List[str], out_queue: queue.Queue):
        super().__init__("nokov_vrpn_client")
        self._tracker_names = tracker_names
        self._out_queue = out_queue
        self._lock = threading.Lock()
        self._latest: Dict[str, _Pose] = {}
        self._frame_number = 0
        # ✅ 新增：hips 单独计数（只统计 high_Hips 的回调次数）
        self._hips_count = 0

        for name in tracker_names:
            topic = f"/{name}/pose"
            self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, n=name: self._cb(msg, n),
                10
            )
            self.get_logger().info(f"Subscribed: {topic}")

    def _cb(self, msg: PoseStamped, name: str):
        with self._lock:
            pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32
        )

            quat_xyzw = np.array(
            [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w],
            dtype=np.float32
        )

            # ✅ 更新缓存
            self._latest[name] = _Pose(pos=pos, quat_xyzw=quat_xyzw)

            # ✅ “帧号”用回调次数近似（只加一次，修复你原来的双自增）
            self._frame_number += 1

            # ✅ high_Hips 单独计数，确保稳定输出（每 60 次 hips 更新打印一次）
            if name == "Hips":
                self._hips_count += 1
                if self._hips_count % 60 == 0:
                    print("[DEBUG] high_Hips z =", float(msg.pose.position.z))

            # ✅ 推送“当前全量快照”到队列（保持队列最新）
            snapshot = (self._frame_number, dict(self._latest))
            try:
                if self._out_queue.full():
                    self._out_queue.get_nowait()
                self._out_queue.put_nowait(snapshot)
            except Exception:
                pass


class NokovRos2Client:
    """
    模仿 NatNetClient 的最小接口：
    - run(): spin ROS2
    - connected(): 是否已收到数据
    - get_frame(): 返回 dict[joint_name] = [pos, quat_wxyz]
    - get_frame_number()
    """
    def __init__(self, tracker_names: List[str], name_map: Optional[Dict[str, str]] = None):
        self.tracker_names = tracker_names
        self.name_map = name_map or {}  # 可选：把XINGYING名字映射成GMR期望的名字

        self.data_queue: queue.Queue = queue.Queue(maxsize=5)
        self.latest_frame_number: int = 0
        self._latest_frame: Optional[dict] = None

        self._running = False
        self._node: Optional[_NokovNode] = None

    def run(self):
        rclpy.init()
        self._node = _NokovNode(self.tracker_names, self.data_queue)
        self._running = True
        try:
            while self._running and rclpy.ok():
                rclpy.spin_once(self._node, timeout_sec=0.01)
        finally:
            if self._node is not None:
                self._node.destroy_node()
            rclpy.shutdown()

    def stop(self):
        self._running = False

    def connected(self):
        return self._latest_frame is not None

    def get_frame_number(self):
        return self.latest_frame_number

    def _apply_name_map(self, name: str) -> str:
        return self.name_map.get(name, name)

    def _coord_convert_pos(self, pos: np.ndarray) -> np.ndarray:
        """
        坐标系转换：z-up右手系 -> y-up右手系
        原坐标系: x-right, y-forward, z-up
        目标坐标系: x-right, y-up, z-forward
        转换规则: x'=x, y'=z, z'=y
        """
        return np.array([pos[0], pos[2], pos[1]], dtype=np.float32)

    def _coord_convert_quat_xyzw(self, quat_xyzw: np.ndarray) -> np.ndarray:
        """
        四元数转换：z-up右手系 -> y-up右手系
        绕X轴旋转-90度来实现坐标系变换
        """
        # 绕X轴旋转-90度的四元数: [sin(-45°), 0, 0, cos(-45°)] = [-0.7071, 0, 0, 0.7071]
        # 使用四元数乘法: q_new = q_rot * q_old
        x, y, z, w = quat_xyzw
        # q_rot = [-sqrt(2)/2, 0, 0, sqrt(2)/2]
        # 四元数乘法结果
        sqrt2_2 = 0.7071067811865476
        new_x = sqrt2_2 * x - sqrt2_2 * z
        new_y = sqrt2_2 * y + sqrt2_2 * w
        new_z = sqrt2_2 * z + sqrt2_2 * x
        new_w = sqrt2_2 * w - sqrt2_2 * y
        return np.array([new_x, new_y, new_z, new_w], dtype=np.float32)

    
    def get_frame(self):
        # 阻塞拿最新快照（和NatNetClient一样的使用体验）
        frame_number, latest = self.data_queue.get(block=True)
        self.latest_frame_number = frame_number

        frame = {}
        for tracker_name, pose in latest.items():
            name = self._apply_name_map(tracker_name)

            pos = self._coord_convert_pos(pose.pos)
            quat_xyzw = self._coord_convert_quat_xyzw(pose.quat_xyzw)

            # xyzw -> wxyz
            quat_wxyz = np.roll(quat_xyzw, 1)

            frame[name] = [pos, quat_wxyz]

        # ✅ 兼容：Nokov 没有 ToeBase tracker 时，用 Foot 近似补齐
        if "LeftToeBase" not in frame and "LeftFoot" in frame:
            frame["LeftToeBase"] = frame["LeftFoot"]
        if "RightToeBase" not in frame and "RightFoot" in frame:
            frame["RightToeBase"] = frame["RightFoot"]

        self._latest_frame = frame
        return frame



def setup_nokov_ros2_vrpn(tracker_names: List[str], name_map: Optional[Dict[str, str]] = None):
    return NokovRos2Client(tracker_names=tracker_names, name_map=name_map)
