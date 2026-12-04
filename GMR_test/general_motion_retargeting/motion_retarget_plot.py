##
import json

import mink
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from .params import IK_CONFIG_DICT, ROBOT_XML_DICT

try:
    from rich import print
except Exception:
    pass


# 将SMPL-X人体动作数据转换为机器人可以执行的关节角度指令，实现"人动机器人动"的仿生控制
class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR) with per-frame plotting metrics."""

    def __init__(
        self,
        src_human: str,
        tgt_robot: str,
        actual_human_height: float = None,
        solver: str = "daqp",
        damping: float = 5e-1,
        verbose: bool = True,
        use_velocity_limit: bool = False,
        max_iter: int = 20,
        error_tol: float = 1e-3,
    ) -> None:
        # load the robot model
        self.xml_file = str(ROBOT_XML_DICT[tgt_robot])
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)

        print("[GMR] Robot Degrees of Freedom (DoF) names and their order:")
        self.robot_dof_names = {}
        for i in range(self.model.nv):
            dof_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            self.robot_dof_names[dof_name] = i
            if verbose:
                print(f"DoF {i}: {dof_name}")

        print("[GMR] Robot Body names and their IDs:")
        self.robot_body_names = {}
        for i in range(self.model.nbody):
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            self.robot_body_names[body_name] = i
            if verbose:
                print(f"Body ID {i}: {body_name}")

        print("[GMR] Robot Motor (Actuator) names and their IDs:")
        self.robot_motor_names = {}
        for i in range(self.model.nu):
            motor_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            self.robot_motor_names[motor_name] = i
            if verbose:
                print(f"Motor ID {i}: {motor_name}")

        # Load the IK config
        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])

        # compute the scale ratio based on given human height and the assumption in the IK config
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0

        # adjust the human scale table
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = ik_config["human_scale_table"][key] * ratio

        # used for retargeting
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]

        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])
        self.max_iter = int(max_iter)
        self.error_tol = float(error_tol)
        # Fixed minimal improvement threshold (thesis-style simple stop rule).
        # If error improvement is too small (or error worsens), stop current stage.
        self.improve_tol = 1e-6
        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}
        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            velocity_limits = {k: 3 * np.pi for k in self.robot_motor_names.keys()}
            self.ik_limits.append(mink.VelocityLimit(self.model, velocity_limits))

        self.setup_retarget_configuration()
        self.ground_offset = 0.0

        # diagnostics per frame
        self.frame_index = -1
        self.last_metrics = {}

        # Use table2 first for keypoint evaluation (usually final tracking table)
        metric_table = self.ik_match_table2 if self.use_ik_match_table2 else self.ik_match_table1
        self.metric_pairs = []
        for robot_body_name, entry in metric_table.items():
            human_body_name = entry[0]
            if robot_body_name in self.robot_body_names:
                self.metric_pairs.append((robot_body_name, human_body_name))

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)

        self.tasks1 = []
        self.tasks2 = []

        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1[body_name] = task
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets1[body_name] = R.from_quat(rot_offset, scalar_first=True)
                self.tasks1.append(task)
                self.task_errors1[task] = []

        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = R.from_quat(rot_offset, scalar_first=True)
                self.tasks2.append(task)
                self.task_errors2[task] = []

    def update_targets(self, human_data, offset_to_ground=False):
        # Keep original behavior for consistency with baseline script:
        # both stages share the same preprocessed human targets.
        human_data = self.to_numpy(human_data)
        human_data = self.scale_human_data(human_data, self.human_root_name, self.human_scale_table)
        human_data = self.offset_human_data(human_data, self.pos_offsets1, self.rot_offsets1)
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        self.scaled_human_data = human_data

        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))

        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))

    def _solve_tasks(self, tasks, error_fn):
        """Solve one task set and return (iterations, error_curve, stop_reason)."""
        if not tasks:
            return 0, [], "no_tasks"

        error_curve = [float(error_fn())]
        if error_curve[-1] <= self.error_tol:
            return 0, error_curve, "tol_reached"

        iterations = 0
        attempted_iters = 0
        no_improve_streak = 0
        stop_reason = "max_iter"
        prev_error = error_curve[-1]
        while attempted_iters < self.max_iter:
            attempted_iters += 1
            dt = self.configuration.model.opt.timestep
            vel = mink.solve_ik(
                self.configuration,
                tasks,
                dt,
                self.solver,
                self.damping,
                self.ik_limits,
            )
            q_prev = self.configuration.data.qpos.copy()
            best_err = np.inf
            best_q = None
            # Backtracking line search: only accept a descent step.
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02):
                self.configuration.data.qpos[:] = q_prev
                mj.mj_forward(self.model, self.configuration.data)
                self.configuration.integrate_inplace(vel * alpha, dt)
                curr_error = float(error_fn())
                if curr_error < best_err:
                    best_err = curr_error
                    best_q = self.configuration.data.qpos.copy()

            # restore to previous pose if no strict improvement can be found
            if best_q is None or best_err >= (prev_error - self.improve_tol):
                self.configuration.data.qpos[:] = q_prev
                mj.mj_forward(self.model, self.configuration.data)
                # consecutive no-improve logic:
                # stop only when no-improve happens twice in a row.
                no_improve_streak += 1
                error_curve.append(prev_error)
                if no_improve_streak >= 2:
                    stop_reason = "no_improve"
                    break
                continue

            self.configuration.data.qpos[:] = best_q
            mj.mj_forward(self.model, self.configuration.data)
            iterations += 1
            error_curve.append(best_err)
            prev_error = best_err
            no_improve_streak = 0

            if best_err <= self.error_tol:
                stop_reason = "tol_reached"
                break

        # Iteration count follows "number of IK solve attempts" convention.
        return attempted_iters, error_curve, stop_reason

    def _quat_angle_error(self, q_robot_wxyz, q_human_wxyz):
        # e_rot = 2 * arccos(|q_rel_w|) ; for unit quaternions equals 2*acos(|dot(q1,q2)|)
        q_robot = np.asarray(q_robot_wxyz, dtype=np.float64)
        q_human = np.asarray(q_human_wxyz, dtype=np.float64)
        denom = np.linalg.norm(q_robot) * np.linalg.norm(q_human)
        if denom < 1e-12:
            return 0.0
        dot = np.dot(q_robot, q_human) / denom
        dot = np.clip(np.abs(dot), 0.0, 1.0)
        return float(2.0 * np.arccos(dot))

    def _compute_keypoint_errors(self):
        """Compute keypoint position/orientation errors for current solved configuration."""
        metrics = {}
        for robot_body_name, human_body_name in self.metric_pairs:
            if human_body_name not in self.scaled_human_data:
                continue
            body_id = self.robot_body_names[robot_body_name]
            p_robot = self.configuration.data.xpos[body_id].copy()
            q_robot = self.configuration.data.xquat[body_id].copy()  # wxyz

            p_human, q_human = self.scaled_human_data[human_body_name]
            pos_err = float(np.linalg.norm(p_robot - p_human))
            rot_err = self._quat_angle_error(q_robot, q_human)

            metrics[robot_body_name] = {
                "human_body": human_body_name,
                "pos_err_m": pos_err,
                "rot_err_rad": rot_err,
            }

        return metrics

    def _summarize_keypoint_errors(self, keypoint_errors):
        if not keypoint_errors:
            return {}

        pos_vals = np.array([v["pos_err_m"] for v in keypoint_errors.values()], dtype=np.float64)
        rot_vals = np.array([v["rot_err_rad"] for v in keypoint_errors.values()], dtype=np.float64)

        end_names = [
            n
            for n in keypoint_errors.keys()
            if ("wrist" in n.lower()) or ("ankle" in n.lower())
        ]
        if end_names:
            end_pos = np.array([keypoint_errors[n]["pos_err_m"] for n in end_names], dtype=np.float64)
            end_rot = np.array([keypoint_errors[n]["rot_err_rad"] for n in end_names], dtype=np.float64)
            end_summary = {
                "mean_pos_err_m": float(np.mean(end_pos)),
                "max_pos_err_m": float(np.max(end_pos)),
                "mean_rot_err_rad": float(np.mean(end_rot)),
                "max_rot_err_rad": float(np.max(end_rot)),
            }
        else:
            end_summary = {}

        return {
            "all": {
                "mean_pos_err_m": float(np.mean(pos_vals)),
                "max_pos_err_m": float(np.max(pos_vals)),
                "mean_rot_err_rad": float(np.mean(rot_vals)),
                "max_rot_err_rad": float(np.max(rot_vals)),
            },
            "end_effectors": end_summary,
        }

    def retarget(self, human_data, offset_to_ground=False):
        # Update the task targets
        self.frame_index += 1
        self.update_targets(human_data, offset_to_ground)

        iter1, curve1, stop1 = 0, [], "disabled"
        if self.use_ik_match_table1:
            iter1, curve1, stop1 = self._solve_tasks(self.tasks1, self.error1)

        iter2, curve2, stop2 = 0, [], "disabled"
        if self.use_ik_match_table2:
            iter2, curve2, stop2 = self._solve_tasks(self.tasks2, self.error2)

        # choose final curve in the same order as solve stage
        final_curve = curve2 if self.use_ik_match_table2 else curve1
        keypoint_errors = self._compute_keypoint_errors()
        keypoint_summary = self._summarize_keypoint_errors(keypoint_errors)

        self.last_metrics = {
            "frame_idx": self.frame_index,
            "max_iter": self.max_iter,
            "error_tol": self.error_tol,
            "iter_count": int(iter1 + iter2),
            "iter_count_stage1": int(iter1),
            "iter_count_stage2": int(iter2),
            "error_curve": [float(x) for x in final_curve],
            "error_curve_stage1": [float(x) for x in curve1],
            "error_curve_stage2": [float(x) for x in curve2],
            "final_error": float(final_curve[-1]) if final_curve else 0.0,
            "stop_reason_stage1": stop1,
            "stop_reason_stage2": stop2,
            "keypoint_errors": keypoint_errors,
            "keypoint_summary": keypoint_summary,
        }

        return self.configuration.data.qpos.copy()

    def error1(self):
        return np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in self.tasks1]))

    def error2(self):
        return np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in self.tasks2]))

    def to_numpy(self, human_data):
        for body_name in human_data.keys():
            human_data[body_name] = [
                np.asarray(human_data[body_name][0]),
                np.asarray(human_data[body_name][1]),
            ]
        return human_data

    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]

        # scale root
        scaled_root_pos = human_scale_table[human_root_name] * root_pos

        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue

            human_data_local[body_name] = (human_data[body_name][0] - root_pos) * human_scale_table[body_name]

        # transform the human data back to the global frame
        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (
                human_data_local[body_name] + scaled_root_pos,
                human_data[body_name][1],
            )

        return human_data_global

    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            if body_name not in pos_offsets or body_name not in rot_offsets:
                continue
            # apply rotation offset first
            updated_quat = (R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]).as_quat(scalar_first=True)
            offset_human_data[body_name][1] = updated_quat

            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)

            offset_human_data[body_name][0] = pos + global_pos_offset

        return offset_human_data

    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]

        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [
                pos - np.array([0, 0, self.ground_offset]),
                quat,
            ]
        return offset_human_data
