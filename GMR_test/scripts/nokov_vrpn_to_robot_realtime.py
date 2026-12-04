# nokov_vrpn_to_robot_realtime.py
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.lafan1 import load_bvh_file
import general_motion_retargeting.utils.lafan_vendor.utils as utils
import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse


class NokovBVHFrame:
    """
    构建符合GMR期望的帧数据结构
    """
    def __init__(self):
        # 存储格式: {bone_name: [position_array, rotation_quat_array]}
        self.bone_data = {}
        
        # 坐标系转换矩阵（与 load_bvh_file 保持一致）
        # 这个矩阵将 Y-up 坐标系转换为 GMR 期望的坐标系
        self.rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        self.rotation_quat = R.from_matrix(self.rotation_matrix).as_quat()  # [x,y,z,w]
        
        # 转换为 scalar_first 格式 [w,x,y,z] 用于四元数乘法
        self.rotation_quat_scalar_first = np.array([
            self.rotation_quat[3],  # w
            self.rotation_quat[0],  # x
            self.rotation_quat[1],  # y
            self.rotation_quat[2],  # z
        ])
        
    def update_bone(self, bone_name, position, quaternion):
        """
        更新单个骨骼的位置和旋转
        position: [x, y, z] 单位：米（VRPN默认）
        quaternion: [x, y, z, w] 四元数（VRPN格式）
        """
        # 1. 转换位置：应用旋转矩阵的转置（与 load_bvh_file 一致）
        position_np = np.array(position, dtype=np.float64)
        transformed_position = position_np @ self.rotation_matrix.T
        
        # 2. 转换四元数：VRPN [x,y,z,w] → scalar_first [w,x,y,z]
        quat_scalar_first = np.array([
            quaternion[3],  # w
            quaternion[0],  # x
            quaternion[1],  # y
            quaternion[2],  # z
        ], dtype=np.float64)
        
        # 3. 应用坐标系旋转（与 load_bvh_file 一致）
        transformed_quat = utils.quat_mul(self.rotation_quat_scalar_first, quat_scalar_first)
        
        # 存储为 [position, quaternion] 格式（quaternion 是 scalar_first [w,x,y,z]）
        self.bone_data[bone_name] = [transformed_position, transformed_quat]
    
    def get_frame_dict(self):
        """
        返回符合GMR期望的字典格式
        格式: {bone_name: [position_array, rotation_quat_array]}
        """
        frame_dict = self.bone_data.copy()
        
        # 添加 FootMod 骨骼（模拟 load_bvh_file 的行为）
        if 'LeftFoot' in frame_dict and 'LeftToeBase' in frame_dict:
            frame_dict['LeftFootMod'] = [
                frame_dict['LeftFoot'][0].copy(),
                frame_dict['LeftToeBase'][1].copy()
            ]
        
        if 'RightFoot' in frame_dict and 'RightToeBase' in frame_dict:
            frame_dict['RightFootMod'] = [
                frame_dict['RightFoot'][0].copy(),
                frame_dict['RightToeBase'][1].copy()
            ]
        
        # 如果需要 Spine4，从 Spine3 和 Neck 插值
        if 'Spine3' in frame_dict and 'Neck' in frame_dict and 'Spine4' not in frame_dict:
            spine3_pos = frame_dict['Spine3'][0]
            neck_pos = frame_dict['Neck'][0]
            spine4_pos = (spine3_pos + neck_pos) / 2.0
            frame_dict['Spine4'] = [spine4_pos, frame_dict['Spine3'][1].copy()]
            
        return frame_dict


class NokovRealtimeRetargeting(Node):
    def __init__(self, args):
        super().__init__('nokov_realtime_retargeting')
        
        # 从模板BVH文件加载骨骼结构
        self.get_logger().info(f"Loading skeleton structure from: {args.template_bvh}")
        self.template_frames, self.actual_human_height = load_bvh_file(
            args.template_bvh, 
            format="nokov"
        )
        self.get_logger().info(f"Detected human height: {self.actual_human_height:.2f}m")
        
        # 提取模板中需要的骨骼列表
        if len(self.template_frames) > 0:
            first_frame = self.template_frames[0]
            self.required_bones = set(first_frame.keys())
            self.get_logger().info(f"Required bones: {sorted(self.required_bones)}")
        
        # 初始化当前帧数据
        self.current_frame = NokovBVHFrame()
        
        # Nokov人体骨骼名称映射到BVH骨骼名称
        self.bone_name_mapping = {
            f'{args.body_name}_Hips': 'Hips',
            f'{args.body_name}_Spine': 'Spine',
            f'{args.body_name}_Spine1': 'Spine1',
            f'{args.body_name}_Spine2': 'Spine2',
            f'{args.body_name}_Spine3': 'Spine3',
            f'{args.body_name}_Neck': 'Neck',
            f'{args.body_name}_Head': 'Head',
            f'{args.body_name}_LeftShoulder': 'LeftShoulder',
            f'{args.body_name}_LeftArm': 'LeftArm',
            f'{args.body_name}_LeftForeArm': 'LeftForeArm',
            f'{args.body_name}_LeftHand': 'LeftHand',
            f'{args.body_name}_RightShoulder': 'RightShoulder',
            f'{args.body_name}_RightArm': 'RightArm',
            f'{args.body_name}_RightForeArm': 'RightForeArm',
            f'{args.body_name}_RightHand': 'RightHand',
            f'{args.body_name}_LeftUpLeg': 'LeftUpLeg',
            f'{args.body_name}_LeftLeg': 'LeftLeg',
            f'{args.body_name}_LeftFoot': 'LeftFoot',
            f'{args.body_name}_LeftToeBase': 'LeftToeBase',
            f'{args.body_name}_RightUpLeg': 'RightUpLeg',
            f'{args.body_name}_RightLeg': 'RightLeg',
            f'{args.body_name}_RightFoot': 'RightFoot',
            f'{args.body_name}_RightToeBase': 'RightToeBase',
        }
        
        # 订阅所有骨骼的VRPN话题
        self.vrpn_subscriptions = {}
        for vrpn_name, bvh_name in self.bone_name_mapping.items():
            topic_name = f'/{vrpn_name}/pose'
            self.vrpn_subscriptions[bvh_name] = self.create_subscription(
                PoseStamped,
                topic_name,
                lambda msg, bone=bvh_name: self.bone_callback(msg, bone),
                10
            )
        
        self.get_logger().info(f"Subscribed to {len(self.vrpn_subscriptions)} VRPN topics")
        
        # 初始化GMR（使用固定身高，与离线代码一致）
        self.get_logger().info(f"Initializing GMR for robot: {args.robot}")
        self.retargeter = GMR(
            src_human="bvh_nokov",
            tgt_robot=args.robot,
            actual_human_height=1.70,  # 与离线代码保持一致
        )
        
        # 初始化可视化器
        self.viewer = RobotMotionViewer(
            robot_type=args.robot,
            motion_fps=args.fps,
            transparent_robot=0,
        )
        
        # 创建定时器
        timer_period = 1.0 / args.fps
        self.timer = self.create_timer(timer_period, self.retarget_callback)
        
        self.data_ready = False
        self.frame_count = 0
        
        self.get_logger().info("=== Nokov Realtime Retargeting Started ===")
        self.get_logger().info(f"Target FPS: {args.fps}")
        self.get_logger().info(f"Body name: {args.body_name}")
        self.get_logger().info("Waiting for VRPN data...")
    
    def bone_callback(self, msg: PoseStamped, bone_name: str):
        """接收VRPN骨骼数据并更新当前帧"""
        position = [
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ]
        quaternion = [
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w
        ]
        
        self.current_frame.update_bone(bone_name, position, quaternion)
        
        # 当收到根骨骼数据时，标记数据已就绪
        if bone_name == 'Hips':
            self.data_ready = True
    
    def retarget_callback(self):
        """定时执行重定向和可视化"""
        if not self.data_ready:
            return
        
        try:
            # 获取当前帧数据
            frame_dict = self.current_frame.get_frame_dict()
            
            # 第一次执行时检查骨骼完整性
            if self.frame_count == 0:
                vrpn_bones = set(frame_dict.keys())
                missing_bones = self.required_bones - vrpn_bones
                extra_bones = vrpn_bones - self.required_bones
                
                self.get_logger().info(f"VRPN bones: {sorted(vrpn_bones)}")
                if missing_bones:
                    self.get_logger().warn(f"Missing bones: {sorted(missing_bones)}")
                if extra_bones:
                    self.get_logger().info(f"Extra bones: {sorted(extra_bones)}")
            
            # 检查最小骨骼数量
            if len(frame_dict) < 10:
                if self.frame_count % 30 == 0:
                    self.get_logger().warn(f"Insufficient bone data: {len(frame_dict)} bones")
                return
            
            # 调用重定向（与离线代码完全一致）
            qpos = self.retargeter.retarget(frame_dict)
            
            # 可视化（与离线代码完全一致）
            self.viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=self.retargeter.scaled_human_data,
                rate_limit=False,
                follow_camera=True,
            )
            
            self.frame_count += 1
            if self.frame_count % 100 == 0:
                self.get_logger().info(f"Processed {self.frame_count} frames")
                
        except Exception as e:
            self.get_logger().error(f"Retargeting error: {str(e)}")
            import traceback
            self.get_logger().error(traceback.format_exc())


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_bvh", type=str, required=True,
                       help="Path to a Nokov BVH file (used as skeleton template)")
    parser.add_argument("--body_name", type=str, default="lyl",
                       help="Nokov body name in XINGYING software")
    parser.add_argument("--robot", type=str, default="oli",
                       choices=["unitree_g1", "unitree_g1_with_hands", 
                               "booster_t1", "fourier_n1", "oli"])
    parser.add_argument("--fps", type=int, default=100,
                       help="Target retargeting FPS (default: 100, same as offline)")
    
    args = parser.parse_args()
    
    rclpy.init()
    node = NokovRealtimeRetargeting(args)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.viewer.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()