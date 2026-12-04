#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
neuron_to_robot_redis.py

诺亦腾动捕实时重定向脚本。

数据流:
  诺亦腾硬件 → Axis Studio(BVH数据广播 UDP)
  → mocap_api SDK → GMR重定向
  → Mujoco可视化 + 通过 Redis 发布 mimic_obs

文件需求:
  neuron_to_robot_redis.py  ← 本脚本
  mocap_api.py                    ← 诺亦腾SDK
  lib/                            ← 诺亦腾SDK的 .so 文件夹
  data_utils/                     ← 包含 rot_utils.py

Axis Studio 配置:
  设置 -> BVH数据广播 -> 启用
  目标地址: <Linux电脑IP>:7012
  旋转格式: YXZ

Redis 依赖:
  pip install redis
  sudo apt install redis-server
  redis-server  # 启动Redis服务（只需运行一次）

使用方法:
  python neuron_to_robot_redis.py --template_bvh your_tpose.bvh --robot oli
  python neuron_to_robot_redis.py --template_bvh your_tpose.bvh --robot oli --no-viz
"""

import sys
import os
import time
import json
import csv
import re
import shlex
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

# ===== 诺亦腾SDK路径处理 =====
# mocap_api.py 不在同一目录，需要手动添加路径
# 同时临时切换工作目录确保 ./lib/*.so 能被正确加载
MOCAP_SDK_DIR = '/home/lyl/workspace/action_retargeting/mocap_sdk_linux/'
_original_dir = os.getcwd()
sys.path.insert(0, MOCAP_SDK_DIR)
os.chdir(MOCAP_SDK_DIR)

from mocap_api import (
    MCPApplication,
    MCPSettings,
    MCPAvatar,
    MCPEventType,
)

os.chdir(_original_dir)  # 切回原目录，保证GMR相对路径正常
# ============================

import redis
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.motion_retarget_plot import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.lafan1 import load_bvh_file
import general_motion_retargeting.utils.lafan_vendor.utils as utils
from scipy.spatial.transform import Rotation as R
from data_utils.rot_utils import quatToEuler, quat_rotate_inverse
import argparse


def _extract_action_name_from_bvh(bvh_path: str) -> str:
    stem = os.path.splitext(os.path.basename(bvh_path))[0]
    m = re.match(r"^(.*?)(?:_chr\d+)?$", stem)
    return m.group(1) if m else stem


def save_metrics_csv(metrics_list, csv_path):
    rows = []
    for m in metrics_list:
        row = {
            "frame_idx": m.get("frame_idx"),
            "iter_count": m.get("iter_count"),
            "iter_count_stage1": m.get("iter_count_stage1"),
            "iter_count_stage2": m.get("iter_count_stage2"),
            "max_iter": m.get("max_iter"),
            "error_tol": m.get("error_tol"),
            "final_error": m.get("final_error"),
            "stop_reason_stage1": m.get("stop_reason_stage1"),
            "stop_reason_stage2": m.get("stop_reason_stage2"),
            "error_curve_stage1_json": json.dumps(m.get("error_curve_stage1", []), ensure_ascii=False),
            "error_curve_stage2_json": json.dumps(m.get("error_curve_stage2", []), ensure_ascii=False),
        }
        summary = m.get("keypoint_summary", {})
        all_s = summary.get("all", {})
        ee_s = summary.get("end_effectors", {})
        row.update(
            {
                "all_mean_pos_err_m": all_s.get("mean_pos_err_m"),
                "all_max_pos_err_m": all_s.get("max_pos_err_m"),
                "all_mean_rot_err_rad": all_s.get("mean_rot_err_rad"),
                "all_max_rot_err_rad": all_s.get("max_rot_err_rad"),
                "ee_mean_pos_err_m": ee_s.get("mean_pos_err_m"),
                "ee_max_pos_err_m": ee_s.get("max_pos_err_m"),
                "ee_mean_rot_err_rad": ee_s.get("mean_rot_err_rad"),
                "ee_max_rot_err_rad": ee_s.get("max_rot_err_rad"),
            }
        )
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_keypoint_errors_csv(metrics_list, csv_path, dof_by_frame=None):
    rows = []
    dof_by_frame = dof_by_frame or {}
    dof_cols = [f"dof_{i:02d}" for i in range(23)]
    for m in metrics_list:
        frame_idx = m.get("frame_idx")
        dof = dof_by_frame.get(frame_idx, [np.nan] * 23)
        for robot_body, kv in m.get("keypoint_errors", {}).items():
            row = {
                "frame_idx": frame_idx,
                "robot_body": robot_body,
                "human_body": kv.get("human_body"),
                "pos_err_m": kv.get("pos_err_m"),
                "rot_err_rad": kv.get("rot_err_rad"),
            }
            for i, col in enumerate(dof_cols):
                row[col] = float(dof[i]) if i < len(dof) else np.nan
            rows.append(row)

    fieldnames = ["frame_idx", "robot_body", "human_body", "pos_err_m", "rot_err_rad"] + dof_cols
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class NoitomBVHFrame:
    """
    将诺亦腾SDK骨骼数据转换为GMR期望的帧格式。

    由于UDP广播模式下全局坐标接口返回None，使用局部坐标+FK：
    - Hips的local_pos直接作为全局位置（根骨骼无父节点）
    - 其他骨骼通过FK计算全局位置
    - local_rotation在BVH广播模式下即为全局旋转，直接使用

    GMR期望格式:
      {bone_name: [position_np(米), rotation_scalar_first([w,x,y,z])]}
    """

    # 诺亦腾骨骼父子关系表（BVH标准层级）
    PARENT_MAP = {
        'Hips': None,
        'RightUpLeg': 'Hips', 'RightLeg': 'RightUpLeg', 'RightFoot': 'RightLeg',
        'LeftUpLeg': 'Hips', 'LeftLeg': 'LeftUpLeg', 'LeftFoot': 'LeftLeg',
        'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1',
        'Neck': 'Spine2', 'Neck1': 'Neck', 'Head': 'Neck1',
        'RightShoulder': 'Spine2', 'RightArm': 'RightShoulder',
        'RightForeArm': 'RightArm', 'RightHand': 'RightForeArm',
        'LeftShoulder': 'Spine2', 'LeftArm': 'LeftShoulder',
        'LeftForeArm': 'LeftArm', 'LeftHand': 'LeftForeArm',
        'RightHandThumb1': 'RightHand', 'RightHandThumb2': 'RightHandThumb1',
        'RightHandThumb3': 'RightHandThumb2',
        'RightInHandIndex': 'RightHand', 'RightHandIndex1': 'RightInHandIndex',
        'RightHandIndex2': 'RightHandIndex1', 'RightHandIndex3': 'RightHandIndex2',
        'RightInHandMiddle': 'RightHand', 'RightHandMiddle1': 'RightInHandMiddle',
        'RightHandMiddle2': 'RightHandMiddle1', 'RightHandMiddle3': 'RightHandMiddle2',
        'RightInHandRing': 'RightHand', 'RightHandRing1': 'RightInHandRing',
        'RightHandRing2': 'RightHandRing1', 'RightHandRing3': 'RightHandRing2',
        'RightInHandPinky': 'RightHand', 'RightHandPinky1': 'RightInHandPinky',
        'RightHandPinky2': 'RightHandPinky1', 'RightHandPinky3': 'RightHandPinky2',
        'LeftHandThumb1': 'LeftHand', 'LeftHandThumb2': 'LeftHandThumb1',
        'LeftHandThumb3': 'LeftHandThumb2',
        'LeftInHandIndex': 'LeftHand', 'LeftHandIndex1': 'LeftInHandIndex',
        'LeftHandIndex2': 'LeftHandIndex1', 'LeftHandIndex3': 'LeftHandIndex2',
        'LeftInHandMiddle': 'LeftHand', 'LeftHandMiddle1': 'LeftInHandMiddle',
        'LeftHandMiddle2': 'LeftHandMiddle1', 'LeftHandMiddle3': 'LeftHandMiddle2',
        'LeftInHandRing': 'LeftHand', 'LeftHandRing1': 'LeftInHandRing',
        'LeftHandRing2': 'LeftHandRing1', 'LeftHandRing3': 'LeftHandRing2',
        'LeftInHandPinky': 'LeftHand', 'LeftHandPinky1': 'LeftInHandPinky',
        'LeftHandPinky2': 'LeftHandPinky1', 'LeftHandPinky3': 'LeftHandPinky2',
    }

    def __init__(self):
        self.bone_data = {}  # {name: [global_pos_m, global_rot_sf]}

        # 动捕(X=前,Y=上,Z=左) → GMR坐标系
        # 绕X轴+90度：Y-up转Z-up
        base = R.from_matrix(np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0],
        ], dtype=np.float64))
        # 调整机器人朝向，正常都置0
        yaw_fix = R.from_euler('z', 0, degrees=True) #-90
        roll_fix = R.from_euler('x', 0, degrees=True)  #0
        pitch_fix = R.from_euler('y', 0, degrees=True)  #-180
        final_rot = pitch_fix * roll_fix * yaw_fix * base
        self.rotation_matrix = final_rot.as_matrix()

        # rotation_quat_sf直接从同一个final_rot得到，保证和rotation_matrix完全一致
        rot_quat_xyzw = final_rot.as_quat()  # [x,y,z,w]
        self.rotation_quat_sf = np.array([
            rot_quat_xyzw[3],  # w
            rot_quat_xyzw[0],  # x
            rot_quat_xyzw[1],  # y
            rot_quat_xyzw[2],  # z
        ])

    def update_from_avatar(self, avatar: MCPAvatar):
        """
        从MCPAvatar获取所有骨骼数据，用FK计算全局坐标。
        local_rotation在BVH广播模式下即为全局旋转，直接使用。
        """
        self.bone_data = {}
        joints = avatar.get_joints()

        # 第一步：收集所有骨骼的local_pos和local_rot
        raw = {}
        for joint in joints:
            name = joint.get_name()
            lp = joint.get_local_position()
            lr = joint.get_local_rotation()
            if lp is None or lr is None:
                continue
            raw[name] = {
                'local_pos': np.array(lp, dtype=np.float64),   # cm
                'local_rot': np.array([lr[0], lr[1], lr[2], lr[3]], dtype=np.float64),  # w,x,y,z
            }

        # 第二步：FK计算全局位置，按拓扑顺序处理
        # Hips的local_rotation直接作为全局旋转（根骨骼）
        # 其他骨骼：全局旋转 = 父骨骼全局旋转 × 当前骨骼局部旋转
        global_pos = {}  # cm
        global_rot = {}  # scalar_first [w,x,y,z]

        # 按PARENT_MAP的顺序处理，确保父节点先于子节点
        _debug_printed = False
        process_order = [
            'Hips',
            'Spine', 'Spine1', 'Spine2',
            'Neck', 'Neck1', 'Head',
            'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
            'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand',
            'RightUpLeg', 'RightLeg', 'RightFoot',
            'LeftUpLeg', 'LeftLeg', 'LeftFoot',
        ]

        for name in process_order:
            if name not in raw:
                continue
            parent = self.PARENT_MAP.get(name)
            lp_cm = raw[name]['local_pos']
            lr_sf = raw[name]['local_rot']  # [w,x,y,z]

            if parent is None:
                # Hips：local_pos直接就是全局位置
                global_pos[name] = lp_cm.copy()
            else:
                if parent not in global_pos:
                    continue
                # FK: 全局位置 = 父骨骼全局位置 + 父骨骼全局旋转 × 当前骨骼local_pos
                parent_rot_xyzw = np.array([
                    global_rot[parent][1], global_rot[parent][2],
                    global_rot[parent][3], global_rot[parent][0]
                ])
                rotated_offset = R.from_quat(parent_rot_xyzw).apply(lp_cm)
                global_pos[name] = global_pos[parent] + rotated_offset

            if parent is None:
                # Hips：local_rot直接是全局旋转
                global_rot[name] = lr_sf
            else:
                # 其他骨骼：全局旋转 = 父骨骼全局旋转 × 当前骨骼局部旋转
                global_rot[name] = utils.quat_mul(global_rot[parent], lr_sf)

        # 第三步：坐标系转换，存入bone_data
        for name in global_pos:
            # 位置：cm → m，坐标系转换
            pos_m = global_pos[name] / 100.0
            transformed_pos = pos_m @ self.rotation_matrix.T

            # 旋转：应用坐标系转换
            quat_sf = global_rot[name]
            transformed_quat = utils.quat_mul(self.rotation_quat_sf, quat_sf)

            if name == 'Hips' and not _debug_printed:
                now = time.time()
                if not hasattr(self, '_last_euler_print') or now - self._last_euler_print > 5.0:
                    euler = R.from_quat([transformed_quat[1], transformed_quat[2],
                                         transformed_quat[3], transformed_quat[0]]).as_euler('xyz', degrees=True)
                    print(f'[DEBUG] Hips euler: roll={euler[0]:.1f} pitch={euler[1]:.1f} yaw={euler[2]:.1f}')
                    self._last_euler_print = now
                _debug_printed = True
            self.bone_data[name] = [transformed_pos, transformed_quat]

    def get_frame_dict(self):
        """补充衍生骨骼（FootMod、Spine4）后返回完整帧字典。"""
        frame_dict = self.bone_data.copy()

        # FootMod：诺亦腾BVH没有ToeBase，用Foot自身旋转伪造
        if 'LeftFoot' in frame_dict:
            frame_dict['LeftFootMod'] = [
                frame_dict['LeftFoot'][0].copy(),
                frame_dict['LeftFoot'][1].copy()
            ]
        if 'RightFoot' in frame_dict:
            frame_dict['RightFootMod'] = [
                frame_dict['RightFoot'][0].copy(),
                frame_dict['RightFoot'][1].copy()
            ]

        # Spine4：从Spine2和Neck插值
        if 'Spine2' in frame_dict and 'Neck' in frame_dict and 'Spine4' not in frame_dict:
            frame_dict['Spine4'] = [
                (frame_dict['Spine2'][0] + frame_dict['Neck'][0]) / 2.0,
                frame_dict['Spine2'][1].copy()
            ]
        if 'Spine2' in frame_dict and 'Spine3' not in frame_dict:
            frame_dict['Spine3'] = [
                frame_dict['Spine2'][0].copy(),
                frame_dict['Spine2'][1].copy()
            ]

        return frame_dict


# ========== 借鉴自 server_motion_optitrack_v2 ==========
def _get_mimic_obs(qpos, qdot):
    """
    将 qpos, qdot 转换为 mimic_obs，与 server_motion_optitrack_v2 保持一致。

    参数:
        qpos: [0:3]=根位置(m), [3:7]=根四元数(w,x,y,z), [7:30]=23个关节角
        qdot: [0:3]=世界坐标系线速度, [3:6]=世界坐标系角速度

    mimic_obs结构（共31维）:
        [0]    root_height (z, 1维)
        [1:4]  roll, pitch, yaw (3维)
        [4:7]  机体坐标系线速度 (3维)
        [7]    机体坐标系偏航角速度 (1维)
        [8:31] dof_pos (23维关节角)
    """
    root_pos = qpos[:3]
    dof_pos  = qpos[7:30]
    root_rot = qpos[3:7]  # w,x,y,z

    # quatToEuler 期望 w,x,y,z 格式
    roll, pitch, yaw = quatToEuler(root_rot)
    root_height = root_pos[2:3]

    # 线速度从世界坐标系转换到机体坐标系
    root_vel = qdot[:3]
    # quat_rotate_inverse 期望 x,y,z,w 格式，调整顺序 [1,2,3,0]
    root_rot_xyzw = root_rot.reshape(1, 4)[:, [1, 2, 3, 0]]
    root_vel_relative = quat_rotate_inverse(root_rot_xyzw, root_vel.reshape(1, 3)).reshape(3)

    # 角速度从世界坐标系转换到机体坐标系，只取yaw分量
    root_ang_vel = qdot[3:6]
    root_ang_vel_relative = quat_rotate_inverse(root_rot_xyzw, root_ang_vel.reshape(1, 3)).reshape(3)
    root_ang_vel_relative_yaw = root_ang_vel_relative[2:3]

    mimic_obs = np.concatenate([
        root_height,                # z, 1
        [roll, pitch, yaw],         # roll, pitch, yaw, 3
        root_vel_relative,          # 机体坐标系线速度, 3
        root_ang_vel_relative_yaw,  # 机体坐标系偏航角速度, 1
        dof_pos                     # 关节角, 23
    ])
    return mimic_obs
# =======================================================


class NoitomRealtimeRetargeting:
    #  不再继承ROS2 Node，改为普通Python类

    def __init__(self, args):
        self.args = args
        # ------ 加载模板BVH骨骼结构 ------
        print(f"[INFO] Loading skeleton from: {args.template_bvh}")
        self.template_frames, self.actual_human_height, *_ = load_bvh_file(
            args.template_bvh, format="neuron"
        )
        print(f"[INFO] Human height: {self.actual_human_height:.2f}m")
        if len(self.template_frames) > 0:
            self.required_bones = set(self.template_frames[0].keys())
            print(f"[INFO] Required bones count: {len(self.required_bones)}")

        self.current_frame = NoitomBVHFrame()
        self.data_ready = False

        # ------ 初始化诺亦腾 MCPApplication ------
        print(f"[INFO] Opening MocapApi on UDP port {args.udp_port}...")
        self.mcp_app = MCPApplication()
        mcp_settings = MCPSettings()

        # # ⚠️ 不调用 set_calc_data()，否则UDP广播模式下收不到数据
        # mcp_settings.set_calc_data()

        mcp_settings.set_udp(args.udp_port)
        # YXZ = 2（见 mocap_api.py: MCPBvhRotation: XYZ=0,XZY=1,YXZ=2）
        mcp_settings.set_bvh_rotation(2)

        self.mcp_app.set_settings(mcp_settings)
        success, err_msg = self.mcp_app.open()
        if success:
            print(f"[INFO] MocapApi connected on port {args.udp_port}. Waiting for Axis Studio...")
        else:
            print(f"[ERROR] MocapApi open failed: {err_msg}")

        # ------ 初始化GMR ------
        print(f"[INFO] Initializing GMR for robot: {args.robot}")
        self.retargeter = GMR(
            src_human="bvh_neuron",  # 诺亦腾骨骼规范
            tgt_robot=args.robot,
            actual_human_height=self.actual_human_height if self.actual_human_height is not None else 1.70,
            max_iter=args.max_iter,
            error_tol=args.error_tol,
        )

        # ------ 可视化器 ------
        if not args.no_viz:
            self.viewer = RobotMotionViewer(
                robot_type=args.robot,
                motion_fps=args.fps,
                transparent_robot=0,
            )
        else:
            self.viewer = None
            print("[INFO] Visualization disabled (--no-viz)")

        # ------ Redis连接 ------
        # 本机调试用localhost，使用时改为对应电脑的IP地址
        self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
        # key格式与 server_motion_optitrack_v2 保持一致
        self.redis_key = f"action_mimic_{args.robot}"  # "action_mimic_oli"
        print(f"[INFO] Redis publisher on key: {self.redis_key}")

        # ====== 新增：延时日志与数据保存 ======
        self.log_dir = args.log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.action_name = _extract_action_name_from_bvh(args.template_bvh)
        self.latency_csv_path = os.path.join(self.log_dir, f"latency_log_{ts_str}.csv")
        self.mimic_npy_path = os.path.join(self.log_dir, f"mimic_obs_log_{ts_str}.npy")
        self.metrics_csv_path = os.path.join(self.log_dir, f"{self.action_name}.csv")
        self.keypoints_csv_path = os.path.join(self.log_dir, f"{self.action_name}_keypoints.csv")
        self.summary_txt_path = os.path.join(self.log_dir, f"{self.action_name}.txt")
        self.latency_logs = []          # 每帧延时记录
        self.mimic_obs_list = []        # 每帧 mimic_obs（用于保存数据）
        self.metrics_list = []          # 每帧IK指标（和 bvh_to_robot_plot.py 保持一致）
        self.dof_by_frame = {}          # {frame_idx: 23个关节角}
        print(f"[INFO] 日志将自动保存到: {self.log_dir}（CSV + NPY + 图表）")
        self.save_plots = args.save_plots
        self.plot_trim_ratio = args.plot_trim_ratio
        self.hist_bin_ms = args.hist_bin_ms
        self.cjk_font = args.cjk_font

        # ------ 速度计算 & 平滑 ------
        self.last_qpos = None
        self.last_time = None
        self.last_valid_qpos = None
        self.smoothing_alpha = 0.8

        self.frame_count = 0
        self._first_frame_logged = False

        print("=== Noitom Realtime Retargeting Ready ===")
        print(f"FPS={args.fps}, UDP={args.udp_port}, Robot={args.robot}")

    def retarget_step(self):
        """单步处理：轮询事件 → 重定向 → 可视化 → Redis发送"""
        t0 = time.time()

        # 轮询SDK事件
        try:
            evts = self.mcp_app.poll_next_event()
            if self.frame_count == 0 and len(evts) == 0:
                print(f"[DEBUG] polling, no events yet, t={t0:.1f}")
            for evt in evts:
                if evt.event_type == MCPEventType.AvatarUpdated:
                    avatar = MCPAvatar(evt.event_data.avatar_handle)
                    self.current_frame.update_from_avatar(avatar)
                    self.data_ready = True
        except Exception as e:
            print(f"[ERROR] MocapApi poll error: {e}")
            return

        if not self.data_ready:
            return

        try:
            frame_dict = self.current_frame.get_frame_dict()

            # 第一帧：打印骨骼信息 + Hips位置（验证数据合理性）
            if not self._first_frame_logged:
                received = set(frame_dict.keys())
                missing = self.required_bones - received
                print(f"[INFO] Received {len(received)} bones")
                if missing:
                    print(f"[WARN] Missing bones: {sorted(missing)}")
                if 'Hips' in frame_dict:
                    # 站立T-pose时，全局坐标下Hips高度约0.9m
                    print(
                        f"[DEBUG] Hips position: {frame_dict['Hips'][0]}"
                        " (站立时约 [0, 0.9, 0]，用于验证坐标系)"
                    )
                self._first_frame_logged = True

            if len(frame_dict) < 10:
                if not hasattr(self, '_bone_warn_shown'):
                    print(f"[WARN] Insufficient bones: {len(frame_dict)}")
                    self._bone_warn_shown = True
                return

            # GMR重定向
            qpos_raw = self.retargeter.retarget(frame_dict)
            qpos = self.validate_and_smooth_qpos(qpos_raw)
            if hasattr(self.retargeter, "last_metrics"):
                m = dict(self.retargeter.last_metrics)
                self.metrics_list.append(m)
                self.dof_by_frame[int(m.get("frame_idx", self.frame_count))] = qpos[7:30].copy()

            t1 = time.time()

                        # Mujoco可视化
            if self.viewer is not None:
                self.viewer.step(
                    root_pos=qpos[:3],
                    root_rot=qpos[3:7],
                    dof_pos=qpos[7:],
                    human_motion_data=self.retargeter.scaled_human_data,
                    rate_limit=False,
                    follow_camera=True,
                )

            t2 = time.time()

            # Redis发送 并获取 mimic_obs 用于保存
            mimic_obs = self.publish_mimic_obs_redis(qpos)
            t3 = time.time()

            # 保存 mimic_obs 数据
            if mimic_obs is not None:
                self.mimic_obs_list.append(mimic_obs.tolist())

            # 记录每帧延时
            total_ms = (t3 - t0) * 1000
            retarget_ms = (t1 - t0) * 1000
            viz_ms = (t2 - t1) * 1000
            pub_ms = (t3 - t2) * 1000

            self.latency_logs.append({
                'frame_id': self.frame_count,
                'timestamp': t3,
                'retarget_ms': round(retarget_ms, 2),
                'viz_ms': round(viz_ms, 2),
                'pub_ms': round(pub_ms, 2),
                'total_ms': round(total_ms, 2),
            })

            self.frame_count += 1
            # （下面的 FPS 打印逻辑不变）
            now_fps = time.time()
            if not hasattr(self, '_last_fps_print'):
                self._last_fps_print = now_fps
                self._fps_frame_count = 0
            self._fps_frame_count += 1
            if now_fps - self._last_fps_print >= 5.0:
                actual_fps = self._fps_frame_count / (now_fps - self._last_fps_print)
                print(
                    f"[INFO] Frame {self.frame_count} | "
                    f"ActualFPS:{actual_fps:.1f} | "
                    f"Retarget:{(t1-t0)*1000:.1f}ms | "
                    f"Viz:{(t2-t1)*1000:.1f}ms | "
                    f"Pub:{(t3-t2)*1000:.1f}ms"
                )
                self._last_fps_print = now_fps
                self._fps_frame_count = 0

        except Exception as e:
            import traceback
            print(f"[ERROR] Retargeting error: {e}")
            print(traceback.format_exc())

    def validate_and_smooth_qpos(self, qpos):
        """指数平滑，只平滑关节角度 [7:]，不平滑根位置和朝向。"""
        if self.last_valid_qpos is None:
            self.last_valid_qpos = qpos.copy()
            return qpos
        smoothed = qpos.copy()
        smoothed[7:] = (
            self.smoothing_alpha * qpos[7:] +
            (1 - self.smoothing_alpha) * self.last_valid_qpos[7:]
        )
        self.last_valid_qpos = smoothed.copy()
        return smoothed

    def publish_mimic_obs_redis(self, qpos):
        """
        计算 mimic_obs 并通过 Redis 发送。
        借鉴自 server_motion_optitrack_v2 的 _get_mimic_obs 逻辑。

        速度通过差分计算（世界坐标系），再由 _get_mimic_obs 转换到机体坐标系。

        qpos: [0:3]=根位置, [3:7]=根四元数(w,x,y,z), [7:30]=23个关节角
        """
        try:
            now = time.time()

            # 通过差分计算速度
            if self.last_qpos is not None and self.last_time is not None:
                dt = now - self.last_time
                if 0 < dt < 1.0:
                    # 线速度（世界坐标系）
                    linear_vel = (qpos[:3] - self.last_qpos[:3]) / dt
                    # 角速度（用yaw差分近似，世界坐标系）
                    last_yaw = R.from_quat([
                        self.last_qpos[4], self.last_qpos[5],
                        self.last_qpos[6], self.last_qpos[3]
                    ]).as_euler('xyz')[2]
                    curr_yaw = R.from_quat([
                        qpos[4], qpos[5], qpos[6], qpos[3]
                    ]).as_euler('xyz')[2]
                    yaw_diff = curr_yaw - last_yaw
                    if yaw_diff >  np.pi: yaw_diff -= 2 * np.pi
                    if yaw_diff < -np.pi: yaw_diff += 2 * np.pi
                    ang_vel = np.array([0.0, 0.0, yaw_diff / dt])
                else:
                    linear_vel = np.zeros(3)
                    ang_vel = np.zeros(3)
            else:
                linear_vel = np.zeros(3)
                ang_vel = np.zeros(3)

            # 拼成 qdot 传给 _get_mimic_obs
            qdot = np.concatenate([linear_vel, ang_vel, np.zeros(len(qpos) - 6)])

            # 计算标准格式的 mimic_obs（31维）
            mimic_obs = _get_mimic_obs(qpos, qdot)

            # 序列化为JSON字符串后写入Redis
            # key: "action_mimic_oli"，与 server_motion_optitrack_v2 保持一致
            # mimic_obs.tolist()：把 numpy 数组变成 Python 列表 
            # json.dumps(...)：把列表转成 JSON 字符串
            self.redis_client.set(self.redis_key, json.dumps(mimic_obs.tolist()))
            if self.frame_count <= 3:
                print(f"[DEBUG] Redis写入成功, key={self.redis_key}, obs_shape={mimic_obs.shape}")

            self.last_qpos = qpos.copy()
            self.last_time = now
            return mimic_obs

        except Exception as e:
            import traceback
            print(f"[ERROR] Redis publish error: {e}")
            print(traceback.format_exc())

    # 新增：退出时保存日志 + 自动绘图 + 统计
    def save_logs(self):
        if not self.latency_logs:
            print("[INFO] 无日志数据可保存")
            return

        # 1. 保存 CSV
        with open(self.latency_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.latency_logs[0].keys())
            writer.writeheader()
            writer.writerows(self.latency_logs)
        print(f"[INFO] 延时日志已保存: {self.latency_csv_path}")

        # 2. 保存 mimic_obs NPY（核心数据）
        if self.mimic_obs_list:
            np_mimic = np.array(self.mimic_obs_list)
            np.save(self.mimic_npy_path, np_mimic)
            print(f"[INFO] mimic_obs 数据已保存: {self.mimic_npy_path} shape={np_mimic.shape}")

        # 2.1 保存重定向指标（格式对齐 bvh_to_robot_plot.py）
        if self.metrics_list:
            save_metrics_csv(self.metrics_list, self.metrics_csv_path)
            save_keypoint_errors_csv(self.metrics_list, self.keypoints_csv_path, dof_by_frame=self.dof_by_frame)
            print(f"[INFO] 重定向指标CSV已保存: {self.metrics_csv_path}")
            print(f"[INFO] 关键点+23关节角CSV已保存: {self.keypoints_csv_path}")

        # 3. 统计总结
        totals = np.array([d['total_ms'] for d in self.latency_logs])
        overall_fps = len(totals) / (totals.size > 1 and (self.latency_logs[-1]['timestamp'] - self.latency_logs[0]['timestamp']) or 1)

        print(f"[SUMMARY] 处理延时统计 ({len(totals)} 帧):")
        print(f"  平均总延时: {np.mean(totals):.2f} ms")
        print(f"  标准差:     {np.std(totals):.2f} ms")
        print(f"  最大值:     {np.max(totals):.2f} ms")
        print(f"  95% 分位数: {np.percentile(totals, 95):.2f} ms")
        print(f"  整体 FPS:   {overall_fps:.1f}")

        # 保存 stats.txt（直接复制到论文）
        stats_path = self.latency_csv_path.replace('.csv', '_stats.txt')
        with open(stats_path, 'w', encoding='utf-8') as f:
            f.write(f"延时统计（{len(totals)} 帧）\n")
            f.write(f"平均总处理延时: {np.mean(totals):.2f} ms\n")
            f.write(f"标准差: {np.std(totals):.2f} ms\n")
            f.write(f"最大值: {np.max(totals):.2f} ms\n")
            f.write(f"95% 分位数: {np.percentile(totals, 95):.2f} ms\n")
            f.write(f"整体 FPS: {overall_fps:.1f}\n")
        print(f"[INFO] 统计总结已保存: {stats_path}")

        # 3.1 保存与离线脚本一致的重定向summary（中文）
        if self.metrics_list:
            iter_s1 = np.array([m["iter_count_stage1"] for m in self.metrics_list], dtype=np.int32)
            iter_s2 = np.array([m["iter_count_stage2"] for m in self.metrics_list], dtype=np.int32)
            iter_total = np.array([m["iter_count"] for m in self.metrics_list], dtype=np.int32)
            final_errors = np.array([m["final_error"] for m in self.metrics_list], dtype=np.float64)
            from collections import Counter
            stop1 = Counter([m.get("stop_reason_stage1", "unknown") for m in self.metrics_list])
            stop2 = Counter([m.get("stop_reason_stage2", "unknown") for m in self.metrics_list])

            with open(self.summary_txt_path, "w", encoding="utf-8") as f:
                f.write("Summary:\n")
                f.write(f"  frames={len(self.metrics_list)}\n")
                f.write(f"  stage1 mean={iter_s1.mean():.2f}, max={iter_s1.max()}\n")
                f.write(f"  stage2 mean={iter_s2.mean():.2f}, max={iter_s2.max()}\n")
                f.write(f"  total  mean={iter_total.mean():.2f}, max={iter_total.max()}\n")
                f.write(f"  final error mean={final_errors.mean():.6f}, max={final_errors.max():.6f}\n")
                f.write(f"  stage1 stop reasons: {dict(stop1)}\n")
                f.write(f"  stage2 stop reasons: {dict(stop2)}\n\n")

                f.write("字段含义（中文）:\n")
                f.write("  frames: 本次实际处理并完成重定向的总帧数。\n")
                f.write("  stage1 mean/max: 第1阶段每帧迭代次数的平均值/最大值。\n")
                f.write("  stage2 mean/max: 第2阶段每帧迭代次数的平均值/最大值。\n")
                f.write("  total mean/max: 每帧总迭代次数(stage1+stage2)的平均值/最大值。\n")
                f.write("  final error mean/max: 全部帧最终任务误差的平均值/最大值。\n")
                f.write("  stage1/2 stop reasons: 各阶段停止原因的统计分布。\n\n")

                improve_tol = getattr(self.retargeter, "improve_tol", None)
                f.write("停止原因说明:\n")
                f.write("  tol_reached: 当前误差 <= error_tol，达到误差阈值后停止。\n")
                f.write("  max_iter: 达到该阶段最大迭代次数上限(max_iter)后停止。\n")
                if improve_tol is not None:
                    f.write(
                        f"  no_improve: 本轮迭代在多步长回溯中找不到足够下降步（最佳改进量 <= improve_tol）。\n"
                        f"              当前 improve_tol={improve_tol:.1e}（代码内固定阈值，非命令行参数）。\n"
                    )
                else:
                    f.write("  no_improve: 本轮迭代找不到足够下降步（改进量不足）后提前停止。\n")
                f.write("  备注: 当前版本为“连续两次 no_improve 才停止”。\n\n")

                f.write("本次执行的完整命令:\n")
                f.write(f"  {self.args.run_cmd}\n\n")

                f.write("本次命令参数中文注解:\n")
                f.write(f"  --template_bvh={self.args.template_bvh}\n")
                f.write("    含义: 骨架模板BVH路径，用于骨骼映射和人体尺度参考。\n")
                f.write(f"  --udp_port={self.args.udp_port}\n")
                f.write("    含义: 接收 Axis Studio BVH 广播数据的 UDP 端口。\n")
                f.write(f"  --robot={self.args.robot}\n")
                f.write("    含义: 目标机器人模型。\n")
                f.write(f"  --fps={self.args.fps}\n")
                f.write("    含义: 实时循环目标频率。\n")
                f.write(f"  --max_iter={self.args.max_iter}\n")
                f.write("    含义: 每阶段最大迭代步数。\n")
                f.write(f"  --error_tol={self.args.error_tol}\n")
                f.write("    含义: 误差绝对值阈值，误差<=该值触发 tol_reached。\n")
                f.write(f"  --no-viz={self.args.no_viz}\n")
                f.write("    含义: 是否关闭Mujoco可视化。\n")
                f.write(f"  --log-dir={self.args.log_dir}\n")
                f.write("    含义: 全部输出数据统一保存目录。\n")
                f.write(f"  --save_plots={self.args.save_plots}\n")
                f.write("    含义: 绘图总开关，仅影响延时图生成。\n")
                f.write(f"  --plot_trim_ratio={self.args.plot_trim_ratio}\n")
                f.write("    含义: 延时图去头尾比例。\n")
                f.write(f"  --cjk_font={self.args.cjk_font}\n")
                f.write("    含义: 绘图中文字体。\n")
            print(f"[INFO] 重定向summary已保存: {self.summary_txt_path}")

        # 4. 可选生成图表（仅在总开关开启时）
        if self.save_plots:
            self.generate_plots()
        else:
            print("[INFO] 未开启绘图（--save_plots 未传入），跳过生成图表")

    def generate_plots(self):
        if not self.latency_logs:
            return

        # ===== style (reference: bvh_to_robot_plot.py) =====
        import matplotlib as mpl
        mpl.rcParams["font.family"] = "sans-serif"
        mpl.rcParams["font.sans-serif"] = [
            self.cjk_font, "Noto Sans CJK JP", "Source Han Sans SC", "Microsoft YaHei",
            "SimHei", "WenQuanYi Micro Hei", "DejaVu Sans"
        ]
        mpl.rcParams["axes.unicode_minus"] = False

        def _style_axis(ax, yfmt=None):
            from matplotlib.ticker import FormatStrFormatter
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("black")
                spine.set_linewidth(1.2)
            ax.grid(False)
            ax.tick_params(axis="both", which="major", direction="out", length=3.5, width=0.8, colors="black", labelsize=9)
            if yfmt:
                ax.yaxis.set_major_formatter(FormatStrFormatter(yfmt))

        # 去掉前后各10%（可通过参数调整），并重置横坐标从0开始
        logs = self.latency_logs
        n = len(logs)
        trim = int(np.floor(n * max(0.0, self.plot_trim_ratio)))
        start = min(trim, n)
        end = max(start, n - trim)
        logs_plot = logs[start:end] if end > start else logs
        print(f"[INFO] 绘图帧裁剪: head={self.plot_trim_ratio:.2f}, tail={self.plot_trim_ratio:.2f}, frames {n}->{len(logs_plot)}")

        frames = np.arange(len(logs_plot), dtype=np.int32)
        totals = np.array([d['total_ms'] for d in logs_plot], dtype=np.float64)
        retargets = np.array([d['retarget_ms'] for d in logs_plot], dtype=np.float64)
        vizs = np.array([d['viz_ms'] for d in logs_plot], dtype=np.float64)
        pubs = np.array([d['pub_ms'] for d in logs_plot], dtype=np.float64)

        # 图1: 延时随帧变化（图例放顶部，中文）
        fig, ax = plt.subplots(figsize=(10.0, 3.8))
        me = max(1, len(frames) // 30)
        # 颜色参考 bvh_to_robot_plot.py 的四色主色板
        ax.plot(frames, totals, label='总处理延时', color='#1F77B4', linewidth=1.8, marker='o', markersize=3.4, markevery=me)
        ax.plot(frames, retargets, label='全身运动映射延时', color='#FF7F0E', linewidth=1.8, marker='s', markersize=3.4, markevery=me)
        if not self.args.no_viz:
            ax.plot(frames, vizs, label='可视化延时', color='#2CA02C', linewidth=1.8, marker='^', markersize=3.4, markevery=me)
        ax.plot(frames, pubs, label='发送延时', color='#D62728', linewidth=1.8, marker='D', markersize=3.4, markevery=me)
        ax.set_xlabel('帧数', fontsize=16)
        ax.set_ylabel('延时 (ms)', fontsize=16)
        ax.tick_params(labelsize=13)
        ax.legend(
            loc='lower center',
            bbox_to_anchor=(0.5, 1.02),
            ncol=3 if self.args.no_viz else 4,
            fontsize=15,
            frameon=False,
            handlelength=2.8,
            columnspacing=2.0,
            markerscale=1.2,
        )
        _style_axis(ax, yfmt='%.2f')
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plot1 = self.latency_csv_path.replace('.csv', '_latency_over_time.png')
        fig.savefig(plot1, dpi=300)
        plt.close(fig)
        print(f"[INFO] 延时曲线图已保存: {plot1}")

        # 图2: 总延时直方图（严格按固定区间对齐）
        fig, ax = plt.subplots(figsize=(8.2, 3.8))
        if len(totals) == 0:
            bins = np.array([0.0, float(self.hist_bin_ms)], dtype=np.float64)
        else:
            bw = float(self.hist_bin_ms)
            left = np.floor(np.min(totals) / bw) * bw
            right = np.ceil(np.max(totals) / bw) * bw + bw
            if right <= left:
                right = left + bw
            bins = np.arange(left, right + 1e-9, bw)
        ax.hist(totals, bins=bins, color='#1F51B4', alpha=0.85, label='总处理延时分布', edgecolor='black', linewidth=0.6)
        ax.set_xlabel('总延时 (ms)', fontsize=16)
        ax.set_ylabel('频数', fontsize=16)
        ax.tick_params(labelsize=13)
        # 显示每个区间边界刻度，避免看起来“乱分布”
        ax.set_xticks(bins)
        ax.legend(
            loc='lower center',
            bbox_to_anchor=(0.5, 1.02),
            ncol=1,
            fontsize=15,
            frameon=False,
            handlelength=2.8,
            markerscale=1.2,
        )
        _style_axis(ax, yfmt='%.0f')
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plot2 = self.latency_csv_path.replace('.csv', '_histogram.png')
        fig.savefig(plot2, dpi=300)
        plt.close(fig)
        print(f"[INFO] 延时分布直方图已保存: {plot2}")

    # （其他方法不变）



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_bvh", type=str, required=False,
                        default="/home/lyl/workspace/action_retargeting/GMR_test/data/ymj/ymj002_chr00.bvh",
                        help="诺亦腾T-pose BVH模板文件路径")
    ## 不一定要T-pose,正常站立姿势也可以
    
    parser.add_argument("--udp_port", type=int, default=7012,
                        help="Axis Studio广播目标端口（默认7012）")
    
    parser.add_argument("--robot", type=str, default="oli",
                        choices=["unitree_g1", "unitree_g1_with_hands",
                                 "booster_t1", "fourier_n1", "oli"])
    
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--no-viz", action="store_true", help="禁用Mujoco可视化")
    parser.add_argument("--max_iter", type=int, default=10, help="每阶段最大迭代步数")
    parser.add_argument("--error_tol", type=float, default=1e-3, help="误差绝对值阈值")

    # 新增参数
    parser.add_argument("--log-dir", type=str, default="./log_shenzhan_noviz",
                        help="延时和数据日志保存目录（默认 ./latency_logs）")
    parser.add_argument("--save_plots", action="store_true",
                        help="总开关：传入后才会绘图（不传则只保存CSV/NPY/stats）")
    parser.add_argument("--plot_trim_ratio", type=float, default=0.1,
                        help="绘图时去掉前后比例（默认0.1，即前10%和后10%）")
    parser.add_argument("--hist_bin_ms", type=int, default=10,
                        help="直方图区间宽度(ms)，默认50（例如150-200,200-250）")
    parser.add_argument("--cjk_font", type=str, default="Noto Sans CJK JP",
                        help="绘图中文字体")
    args = parser.parse_args()
    args.run_cmd = "python " + " ".join(shlex.quote(x) for x in sys.argv)

    node = NoitomRealtimeRetargeting(args)

    # 普通while循环替代 rclpy.spin()
    interval = 1.0 / args.fps
    try:
        while True:
            t_start = time.time()
            node.retarget_step()
            elapsed = time.time() - t_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        node.mcp_app.close()
        if node.viewer is not None:
            node.viewer.close()
        # ★★★ 必须在这里调用保存日志 ★★★
        node.save_logs()   # <--- 加这一行
        print("[INFO] 已退出")


if __name__ == '__main__':
    main()
