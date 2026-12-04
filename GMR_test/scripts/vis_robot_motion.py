from general_motion_retargeting import RobotMotionViewer, load_robot_motion
import argparse
import os
import csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="unitree_g1")

    parser.add_argument("--robot_motion_path", type=str, required=True)

    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_path", type=str,
                        default="videos/example.mp4")
    parser.add_argument("--output_folder", type=str, default="output")
    parser.add_argument("--vis", action="store_true", help="Enable visualization")

    args = parser.parse_args()

    robot_type = args.robot
    robot_motion_path = args.robot_motion_path

    if not os.path.exists(robot_motion_path):
        raise FileNotFoundError(f"Motion file {robot_motion_path} not found")

    motion_data, motion_fps, motion_root_pos, motion_root_rot, motion_dof_pos, motion_local_body_pos, motion_link_body_list = load_robot_motion(robot_motion_path)

    # Save first 1 second of joint data to output folder
    one_sec_frames = min(int(motion_fps), len(motion_dof_pos))
    first_sec_dof = motion_dof_pos[:one_sec_frames]  # (frames, num_dof)
    num_dof = first_sec_dof.shape[1]

    os.makedirs(args.output_folder, exist_ok=True)
    motion_name = os.path.splitext(os.path.basename(robot_motion_path))[0]
    output_csv = os.path.join(args.output_folder, f"{motion_name}_first1s_dof.csv")

    # Use link_body_list as joint labels if available, otherwise use indices
    if motion_link_body_list is not None and len(motion_link_body_list) >= num_dof:
        joint_names = list(motion_link_body_list[:num_dof])
    else:
        joint_names = [f"dof_{i}" for i in range(num_dof)]

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time(s)"] + joint_names)
        for i, row in enumerate(first_sec_dof):
            writer.writerow([i, round(i / motion_fps, 4)] + row.tolist())

    print(f"Saved first {one_sec_frames} frames ({one_sec_frames/motion_fps:.2f}s) joint data -> {output_csv}")

    if args.vis:
        env = RobotMotionViewer(robot_type=robot_type,
                                motion_fps=motion_fps,
                                camera_follow=False,
                                record_video=args.record_video, video_path=args.video_path)

        frame_idx = 0
        while True:
            env.step(motion_root_pos[frame_idx],
                    motion_root_rot[frame_idx],
                    motion_dof_pos[frame_idx],
                    rate_limit=True)
            frame_idx += 1
            if frame_idx >= len(motion_root_pos):
                frame_idx = 0
        env.close()