"""Standardization transform for the vicon_robot RLDS dataset.

Loaded by Octo via ModuleSpec:
    standardize_fn=ModuleSpec.create(
        "vicon_robot_transform:vicon_robot_dataset_transform"
    )

Vicon robot raw format:
    observation/image:           variable-shape JPEG
    observation/state/ee_pose:   [7] float32
    observation/state/gripper:   scalar float32
    observation/state/joint_positions: [6] float32
    observation/phase:           text
    action/ee_pose:              [6, 7] float32  (pre-chunked)
    action/gripper:              [6] float32      (pre-chunked)
    action/joint_positions:      [6, 6] float32   (pre-chunked)

Target format (what Octo expects after standardize_fn):
    observation/image:   unchanged (extracted via image_obs_keys)
    observation/proprio: [14] float32 (ee_pose + gripper + joint_positions)
    action:              [7] float32  (joint_positions + gripper, first chunk)
    language_instruction: text (from observation/phase)
"""
from typing import Any, Dict

import tensorflow as tf


def vicon_robot_dataset_transform(
    trajectory: Dict[str, Any],
) -> Dict[str, Any]:
    # --- Action: take first of 6 pre-chunked actions ---
    # joint_positions[:, 0, :] -> [T, 6], gripper[:, 0:1] -> [T, 1]
    joint_pos_action = trajectory["action"]["joint_positions"][:, 0, :]  # [T, 6]
    gripper_action = trajectory["action"]["gripper"][:, 0:1]  # [T, 1]
    trajectory["action"] = tf.concat([joint_pos_action, gripper_action], axis=-1)  # [T, 7]

    # --- Proprio: flatten state dict → single vector ---
    state = trajectory["observation"]["state"]
    ee_pose = state["ee_pose"]  # [T, 7]
    gripper = tf.expand_dims(state["gripper"], axis=-1)  # [T, 1]
    joint_pos = state["joint_positions"]  # [T, 6]
    trajectory["observation"]["proprio"] = tf.concat(
        [ee_pose, gripper, joint_pos], axis=-1
    )  # [T, 14]

    # --- Language: map phase → language_instruction ---
    trajectory["language_instruction"] = trajectory["observation"]["phase"]

    return trajectory
