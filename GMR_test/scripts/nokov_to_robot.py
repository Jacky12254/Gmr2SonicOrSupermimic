from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
import threading
import argparse
import time

from general_motion_retargeting.Nokov_vendor.NokovRos2Client import setup_nokov_ros2_vrpn


def main(args):
    # trackers 传入的是 XINGYING/vrpn_client_ros 里出现的 tracker 名称
    tracker_names = [x.strip() for x in args.trackers.split(",") if x.strip()]

    # 可选：名字映射（如果GMR期望的关节名与你tracker名不同）
    # 先留空跑起来；如果 retarget 报 KeyError，再补这个映射表
    # ✅ 名字映射：把 Nokov 的 high_ 前缀去掉，让它对齐官方 NatNet 的命名（Hips/Spine/...）
    name_map = {name: name.replace("lyl", "") for name in tracker_names}

    # （可选）如果你的 tracker 名不是 high_ 开头，这行也不会改坏：replace 找不到就原样返回

    client = setup_nokov_ros2_vrpn(tracker_names=tracker_names, name_map=name_map)

    thread = threading.Thread(target=client.run, daemon=True)
    thread.start()


    print("Waiting for Nokov(VRPN->ROS2) data...")

    # ✅ GMR 最低需求的人体关键关节（ToeBase 已在 client 里用 Foot 补齐）
    required = [
    "Hips",
    "Spine", "Spine1", "Spine2", "Spine3",
    "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot",
    "RightUpLeg", "RightLeg", "RightFoot",
]

    while True:
        frame = client.get_frame()

        missing = [k for k in required if k not in frame]
        if not missing:
            break

    if args.debug:
        print("[DEBUG] waiting for trackers, missing:", missing)

    print("Got first usable full frame with keys sample:", list(frame.keys())[:8])
    print("Starting motion retargeting...")






    retarget = GMR(
        src_human="fbx",
        tgt_robot=args.robot,
        actual_human_height=args.human_height,
    )
    viewer = RobotMotionViewer(robot_type=args.robot)

    while True:
        frame = client.get_frame()
        frame_number = client.get_frame_number()

        if args.debug and frame_number % 60 == 0:
            print("frame_number:", frame_number, "keys sample:", list(frame.keys())[:5])

        qpos = retarget.retarget(frame)

        if frame_number % 60 == 0:
            print("[DEBUG] qpos root z =", qpos[2], "first dof =", qpos[7])

        viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            rate_limit=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trackers", type=str, required=False,
                            default="high_Hips,high_Spine,high_Spine1,high_Spine2,high_Spine3,"
                                    "high_Neck,high_Head,high_LeftShoulder,high_LeftArm,high_LeftForeArm,"
                                    "high_LeftHand,high_RightShoulder,high_RightArm,high_RightForeArm,"
                                    "high_RightHand,high_LeftUpLeg,high_LeftLeg,high_LeftFoot,high_RightUpLeg,"
                                    "high_RightLeg,high_RightFoot",
                            help="逗号分隔的tracker名（需与ROS2话题 /<name>/pose 对应），如: Hips,Spine,Head,LeftArm,RightArm"
                        )
    parser.add_argument("--human_height", type=float, default=1.6)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--robot", type=str, default="unitree_g1",)
    args = parser.parse_args()
    main(args)
