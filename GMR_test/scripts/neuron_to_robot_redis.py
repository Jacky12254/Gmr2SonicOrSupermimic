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

# ===== 诺亦腾SDK路径处理 =====
# mocap_api.py 不在同一目录，需要手动添加路径
# 同时临时切换工作目录确保 ./lib/*.so 能被正确加载
MOCAP_SDK_DIR = '/home/lyl/workspace/action_retargeting/mocap_sdk_linux'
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
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.lafan1 import load_bvh_file
import general_motion_retargeting.utils.lafan_vendor.utils as utils
import numpy as np
from scipy.spatial.transform import Rotation as R
from data_utils.rot_utils import quatToEuler, quat_rotate_inverse
import argparse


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

# G1: 从29个DOF中选取25个（跳过 wrist_pitch/wrist_yaw）
# 顺序: 左腿(6) 右腿(6) torso(3) 左臂(shoulder×3+elbow+wrist_roll=5) 右臂(5)
_G1_DOF25_INDICES = [
    0, 1, 2, 3, 4, 5,        # left leg
    6, 7, 8, 9, 10, 11,      # right leg
    12, 13, 14,               # torso
    15, 16, 17, 18, 19,      # left arm (wrist_roll=19, skip pitch[20]/yaw[21])
    22, 23, 24, 25, 26,      # right arm (wrist_roll=26, skip pitch[27]/yaw[28])
]

def _get_mimic_obs(qpos, qdot, robot="oli"):
    """
    将 qpos, qdot 转换为 mimic_obs。

    oli:  8维头部 + 31维dof_pos_31 = 39维
          （23个实际DOF扩展至31维，wrist/head位置置零）
    g1:   8维头部 + 25维dof_pos_25 = 33维
          （29个DOF中选25个，跳过wrist_pitch/wrist_yaw）
    """
    root_pos = qpos[:3]
    root_rot = qpos[3:7]  # w,x,y,z

    roll, pitch, yaw = quatToEuler(root_rot)
    root_height = root_pos[2:3]

    root_vel = qdot[:3]
    root_rot_xyzw = root_rot.reshape(1, 4)[:, [1, 2, 3, 0]]
    root_vel_relative = quat_rotate_inverse(root_rot_xyzw, root_vel.reshape(1, 3)).reshape(3)

    root_ang_vel = qdot[3:6]
    root_ang_vel_relative = quat_rotate_inverse(root_rot_xyzw, root_ang_vel.reshape(1, 3)).reshape(3)
    root_ang_vel_relative_yaw = root_ang_vel_relative[2:3]

    if robot == "unitree_g1":
        # 29 DOF → 选25个，输出33维
        dof_pos = qpos[7:][_G1_DOF25_INDICES]
    else:
        # oli: 23 DOF → 扩展至31维，输出39维
        dof_pos_raw = qpos[7:30]
        dof_pos = np.zeros(31)
        wrist_head_ids = [19, 20, 21, 26, 27, 28, 29, 30]
        other_ids = [f for f in range(31) if f not in wrist_head_ids]
        dof_pos[other_ids] = dof_pos_raw

    mimic_obs = np.concatenate([
        root_height,
        [roll, pitch, yaw],
        root_vel_relative,
        root_ang_vel_relative_yaw,
        dof_pos,
    ])
    return mimic_obs
# =======================================================


class NoitomRealtimeRetargeting:
    #  不再继承ROS2 Node，改为普通Python类

    def __init__(self, args):
        # ------ 加载模板BVH骨骼结构 ------
        print(f"[INFO] Loading skeleton from: {args.template_bvh}")
        self.template_frames, self.actual_human_height, _ = load_bvh_file(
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

        self.robot_type = args.robot

        # ------ 初始化GMR ------
        print(f"[INFO] Initializing GMR for robot: {args.robot}")
        self.retargeter = GMR(
            src_human="bvh_neuron",  # 诺亦腾骨骼规范
            tgt_robot=args.robot,
            actual_human_height=1.70,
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
            # if self.frame_count == 0:
            #     print(f"[DEBUG] GMR qpos_raw 总维度: {qpos_raw.shape}")
            #     print(f"[DEBUG] dof部分维度: {len(qpos_raw[7:])}")
            #     print(f"[DEBUG] qpos_raw dof: {qpos_raw[7:]}")
            qpos = self.validate_and_smooth_qpos(qpos_raw)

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

            # Redis发送（替换原ROS2发布）
            self.publish_mimic_obs_redis(qpos)

            t3 = time.time()

            self.frame_count += 1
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

            mimic_obs = _get_mimic_obs(qpos, qdot, self.robot_type)

            # 序列化为JSON字符串后写入Redis
            # key: "action_mimic_oli"，与 server_motion_optitrack_v2 保持一致
            # mimic_obs.tolist()：把 numpy 数组变成 Python 列表 
            # json.dumps(...)：把列表转成 JSON 字符串
            self.redis_client.set(self.redis_key, json.dumps(mimic_obs.tolist()))
            if self.frame_count <= 3:
                print(f"[DEBUG] Redis写入成功, key={self.redis_key}, obs_shape={mimic_obs.shape}")

            self.last_qpos = qpos.copy()
            self.last_time = now

        except Exception as e:
            import traceback
            print(f"[ERROR] Redis publish error: {e}")
            print(traceback.format_exc())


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
    args = parser.parse_args()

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
        print("[INFO] 已退出")


if __name__ == '__main__':
    main()