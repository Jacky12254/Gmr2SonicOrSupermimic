import csv
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class IKDiagnostics:
    def __init__(self, directory, cleanup, save_plots=False):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.index = 0
        self.save_plots = save_plots
        self.errors = []
        self.frames = csv.writer(
            cleanup.enter_context(
                (directory / "ik_frames.csv").open("w", newline="", buffering=1)
            )
        )
        self.frames.writerow(
            [
                "frame",
                "stage",
                "ms",
                "updates",
                "stop_reason",
                "final_error",
                "error_curve",
            ]
        )
        self.keypoints = csv.writer(
            cleanup.enter_context(
                (directory / "ik_keypoints.csv").open("w", newline="", buffering=1)
            )
        )
        self.keypoints.writerow(
            ["frame", "robot_body", "human_body", "error_m", "error_rad"]
        )
        if self.save_plots:
            cleanup.callback(self.plot)

    def record(self, retargeter, elapsed):
        final = None
        for stage, (curve, updates, reason) in enumerate(
            retargeter.last_stage_metrics, 1
        ):
            if curve:
                final = curve[-1]
            self.frames.writerow(
                [
                    self.index,
                    stage,
                    elapsed * 1000,
                    updates,
                    reason,
                    curve[-1] if curve else "",
                    json.dumps(curve),
                ]
            )
        if self.save_plots and final is not None:
            self.errors.append(final)
        targets = retargeter.scaled_human_data
        data = retargeter.configuration.data
        for robot, entry in (
            retargeter.ik_match_table1 | retargeter.ik_match_table2
        ).items():
            human, position_cost, orientation_cost, *_ = entry
            if human not in targets or not (position_cost or orientation_cost):
                continue
            body = retargeter.robot_body_names[robot]
            pos, rot = targets[human]
            distance = np.linalg.norm(data.xpos[body] - pos)
            angle = (
                Rotation.from_quat(data.xquat[body], scalar_first=True).inv()
                * Rotation.from_quat(rot, scalar_first=True)
            ).magnitude()
            self.keypoints.writerow([self.index, robot, human, distance, angle])
        self.index += 1

    def plot(self):
        if not self.errors:
            return
        image = np.full((400, 760, 3), 255, dtype=np.uint8)
        values = np.asarray(self.errors)
        peak = max(float(values.max()), 1e-9)
        xs = np.linspace(75, 727, len(self.errors))
        ys = 345 - 285 * values / peak
        points = np.column_stack((xs, ys)).astype(np.int32)
        cv2.line(image, (75, 50), (75, 345), (80, 80, 80), 1)
        cv2.line(image, (75, 345), (727, 345), (80, 80, 80), 1)
        cv2.polylines(image, [points], False, (140, 64, 18), 2, cv2.LINE_AA)
        if len(points) == 1:
            cv2.circle(image, tuple(points[0]), 3, (140, 64, 18), -1)
        for label, xy in (
            ("Final IK error by frame", (75, 32)),
            (f"{peak:.3g}", (8, 65)),
            ("0", (47, 348)),
            ("Frame", (370, 380)),
        ):
            cv2.putText(
                image,
                label,
                xy,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )
        if not cv2.imwrite(str(self.directory / "ik_error.png"), image):
            raise OSError(f"Could not write IK error plot in {self.directory}")
