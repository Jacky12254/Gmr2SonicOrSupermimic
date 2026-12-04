from general_motion_retargeting import RobotMotionViewer, load_robot_motion
import argparse
import os
from tqdm import tqdm
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj

paused = False
motion_num = 0
motion_id = 0
current_motion_id = -1

def keyboard_callback(keycode):
    global paused, motion_id, motion_num
    if chr(keycode) == ' ':
        paused = not paused
    if chr(keycode) == '[':
        motion_id = (motion_id - 1) % motion_num
    if chr(keycode) == ']':
        motion_id = (motion_id + 1) % motion_num

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="unitree_g1")
                        
    parser.add_argument("--robot_motion_folder", type=str, required=True)

    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_path", type=str, 
                        default="videos/example.mp4")
                        
    args = parser.parse_args()
    
    robot_type = args.robot
    robot_motion_folder = args.robot_motion_folder
    
    if not os.path.exists(robot_motion_folder):
        raise FileNotFoundError(f"Motion data dir {robot_motion_folder} does not exist.")
    
    motion_files = [f for f in os.listdir(robot_motion_folder) if f.endswith('.pkl')]
    motion_files = sorted(motion_files)
    motion_num = len(motion_files)
    print(f"Found {motion_num} motion files in {robot_motion_folder}, loading...")
    motion_dataset = []
    for motion_file in tqdm(motion_files):
        motion_path = os.path.join(robot_motion_folder, motion_file)
        motion_data, motion_fps, motion_root_pos, motion_root_rot, motion_dof_pos, motion_local_body_pos, motion_link_body_list = load_robot_motion(motion_path)
        motion_dataset.append({
            "motion_file": motion_file,
            "motion_data": motion_data,
            "motion_fps": motion_fps,
            "motion_root_pos": motion_root_pos,
            "motion_root_rot": motion_root_rot,
            "motion_dof_pos": motion_dof_pos,
            "motion_local_body_pos": motion_local_body_pos,
            "motion_link_body_list": motion_link_body_list,
        })
    print("Loading done.")
    
    env = RobotMotionViewer(robot_type=robot_type,
                            motion_fps=motion_fps,
                            camera_follow=False,
                            record_video=args.record_video, video_path=args.video_path, 
                            keyboard_callback=keyboard_callback)
    
    env.viewer.cam.elevation = -20
    reference_z = motion_dataset[0]["motion_root_pos"][0, 2]
    print(f"基准 Z 高度: {reference_z:.3f}")

    frame_idx = 0
    while True:
        # get current motion
        if current_motion_id != motion_id:
            current_motion_id = motion_id
            frame_idx = 0
            motion_data = motion_dataset[motion_id]
            motion_file = motion_data["motion_file"]
            motion_fps = motion_data["motion_fps"]
            motion_root_rot = motion_data["motion_root_rot"]
            motion_dof_pos = motion_data["motion_dof_pos"]

            motion_root_pos = motion_data["motion_root_pos"].copy()
            # XY 归零
            motion_root_pos[:, 0] -= motion_root_pos[0, 0]
            motion_root_pos[:, 1] -= motion_root_pos[0, 1]
            # ✅ Z 轴：保持帧间相对变化，但首帧强制对齐到 reference_z
            motion_root_pos[:, 2] = motion_root_pos[:, 2] - motion_root_pos[0, 2] + reference_z
            # ✅ 强制把第0帧写入 MuJoCo 并更新，让 data.xpos 立刻正确
            env.data.qpos[:3] = motion_root_pos[0]
            env.data.qpos[3:7] = motion_root_rot[0]
            env.data.qpos[7:] = motion_dof_pos[0]
            mj.mj_forward(env.model, env.data)
            base_pos = env.data.xpos[env.model.body(env.robot_base).id].copy()
            # ✅ 切换动作时立即重置相机到新动作起始位置
            # env.viewer.cam.lookat[:] = [0, 0, reference_z]
            # env.viewer.cam.distance = env.viewer_cam_distance
            # env.viewer.cam.elevation = -10

            print(f"Switched to motion {motion_id}: {motion_file}, fps: {motion_fps}, "
                  f"num_frames: {len(motion_root_pos)}, 首帧Z={motion_root_pos[0,2]:.3f}")
        
        
        if not paused:
            env.step(motion_root_pos[frame_idx], 
                    motion_root_rot[frame_idx], 
                    motion_dof_pos[frame_idx], 
                    rate_limit=True,
                    follow_camera=False,
                    camera_elevation= -20)
            frame_idx += 1
            if frame_idx >= len(motion_root_pos):
                frame_idx = 0
                motion_id += 1
    env.close()