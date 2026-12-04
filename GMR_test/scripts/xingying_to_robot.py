from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from xingying_bvh_stream import XingYingBVHStream
import argparse

def main(args):
    print("Starting XingYing BVH online retargeting...")

    # 初始化 BVH 流
    bvh_stream = XingYingBVHStream(
        bvh_path=args.bvh_path,
        fps=args.fps
    )

    retarget = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=1.6,
    )

    viewer = RobotMotionViewer(robot_type=args.robot)

    while True:
        frame = bvh_stream.get_frame()
        qpos = retarget.retarget(frame)

        viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            rate_limit=False,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bvh_path", type=str, required=True)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--robot", type=str, default="unitree_g1")
    args = parser.parse_args()

    main(args)
