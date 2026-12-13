"""
Custom observations & rewards for v2 Moving Conveyor 7-DoF UR10e + Festo Rail + VGC10.

Matches rl_controller_node.py (37-D observation vector) 1-to-1:
  [0:7]   joint_pos (7)
  [7:14]  joint_vel (7)
  [14:21] target_pose (7: pos + quat_wxyz)
  [21:24] pos_err (3: target_pos - tcp_pos)
  [24:27] rot_err (3: axis-angle)
  [27:34] last_action (7)
  [34:37] target_vel (3: vx, vy, vz in world/env frame, m/s)
"""
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_conjugate, quat_mul, quat_apply, axis_angle_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Exact VGC10 suction cup tip offset in ur10e_wrist_3_link frame
VGC10_TCP_OFFSET = (0.185616, 0.202550, 0.000001)


def _get_tcp_pose_env(env: ManagerBasedRLEnv, tcp_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    tcp_tf = env.scene[tcp_cfg.name]
    pos_w = tcp_tf.data.target_pos_w[:, 0, :] - env.scene.env_origins
    quat_w = tcp_tf.data.target_quat_w[:, 0, :]
    return pos_w, quat_w


def _get_tcp_lin_vel(
    env: ManagerBasedRLEnv,
    wrist_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["ur10e_wrist_3_link"]),
) -> torch.Tensor:
    """Exact rigid-body linear velocity of VGC10 suction tip: v_tcp = v_w3 + omega_w3 x (R_w3 @ offset)."""
    robot = env.scene[wrist_cfg.name]
    body_id = wrist_cfg.body_ids[0]
    v_w3 = robot.data.body_lin_vel_w[:, body_id, :]
    w_w3 = robot.data.body_ang_vel_w[:, body_id, :]
    q_w3 = robot.data.body_quat_w[:, body_id, :]
    offset = torch.tensor(VGC10_TCP_OFFSET, device=env.device, dtype=v_w3.dtype).unsqueeze(0).expand(env.num_envs, 3)
    r_world = quat_apply(q_w3, offset)
    return v_w3 + torch.cross(w_w3, r_world, dim=-1)


def _get_target_pose_vel(env: ManagerBasedRLEnv, command_name: str):
    cmd = env.command_manager.get_command(command_name)
    return cmd[:, :3], cmd[:, 3:7], cmd[:, 7:10]


# ==================== OBSERVATION TERMS ====================

def target_pose_command(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, :7]


def target_vel_command(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, 7:10]


def tcp_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    tcp_pos, _ = _get_tcp_pose_env(env, tcp_cfg)
    tgt_pos, _, _ = _get_target_pose_vel(env, command_name)
    return tgt_pos - tcp_pos


def tcp_rot_error_axis_angle(
    env: ManagerBasedRLEnv,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    _, tcp_quat = _get_tcp_pose_env(env, tcp_cfg)
    _, tgt_quat, _ = _get_target_pose_vel(env, command_name)
    q_err = quat_mul(tgt_quat, quat_conjugate(tcp_quat))
    return axis_angle_from_quat(q_err)


# ==================== REWARD TERMS ====================

def reward_pos_tracking(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def reward_pos_precision(
    env: ManagerBasedRLEnv,
    std: float = 0.02,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def reward_rot_tracking(
    env: ManagerBasedRLEnv,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    return torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)


def reward_rot_precision(
    env: ManagerBasedRLEnv,
    std: float = 0.35,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    angle = torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)
    return 1.0 - torch.tanh(angle / std)


def reward_pose_precision(
    env: ManagerBasedRLEnv,
    pos_std: float = 0.03,
    rot_std: float = 0.15,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    angle = torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)
    return (1.0 - torch.tanh(dist / pos_std)) * (1.0 - torch.tanh(angle / rot_std))


def reward_pose_success(
    env: ManagerBasedRLEnv,
    pos_tol: float = 0.01,
    rot_tol: float = 0.08,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    angle = torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)
    return ((dist < pos_tol) & (angle < rot_tol)).float()


def reward_vel_matching(
    env: ManagerBasedRLEnv,
    vel_std: float = 0.12,
    prox_std: float = 0.12,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
    wrist_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["ur10e_wrist_3_link"]),
) -> torch.Tensor:
    """Proximity-gated TCP velocity matching for smooth moving-conveyor interception."""
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    _, _, tgt_vel = _get_target_pose_vel(env, command_name)
    tcp_vel = _get_tcp_lin_vel(env, wrist_cfg)
    vel_err = torch.norm(tgt_vel - tcp_vel, dim=-1)
    proximity_gate = torch.exp(-dist / prox_std)
    return proximity_gate * (1.0 - torch.tanh(vel_err / vel_std))
