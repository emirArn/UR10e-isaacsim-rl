"""
Custom observation and reward helpers for 7-DoF UR10e + Festo Rail + VGC10 Vacuum Gripper.
Matches rl_controller_node.py (--gripper vgc10, 34-D observation vector) 1-to-1.
"""
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_conjugate, quat_mul, axis_angle_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_tcp_pose_env(env: ManagerBasedRLEnv, tcp_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    tcp_tf = env.scene[tcp_cfg.name]
    pos_w = tcp_tf.data.target_pos_w[:, 0, :] - env.scene.env_origins
    quat_w = tcp_tf.data.target_quat_w[:, 0, :]
    return pos_w, quat_w


def _get_target_pose_env(env: ManagerBasedRLEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command(command_name)
    return cmd[:, :3], cmd[:, 3:7]


def target_pose_command(env: ManagerBasedRLEnv, command_name: str = "ee_pose") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, :7]


def tcp_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    tcp_pos, _ = _get_tcp_pose_env(env, tcp_cfg)
    tgt_pos, _ = _get_target_pose_env(env, command_name)
    return tgt_pos - tcp_pos


def tcp_rot_error_axis_angle(
    env: ManagerBasedRLEnv,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    _, tcp_quat = _get_tcp_pose_env(env, tcp_cfg)
    _, tgt_quat = _get_target_pose_env(env, command_name)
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
    std: float = 0.05,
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
    pos_std: float = 0.08,
    rot_std: float = 0.35,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    """Joint position + orientation precision reward (prevents ignoring orientation)."""
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    angle = torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)
    return (1.0 - torch.tanh(dist / pos_std)) * (1.0 - torch.tanh(angle / rot_std))


def reward_pose_success(
    env: ManagerBasedRLEnv,
    pos_tol: float = 0.02,
    rot_tol: float = 0.15,
    command_name: str = "ee_pose",
    tcp_cfg: SceneEntityCfg = SceneEntityCfg("vacuum_tcp"),
) -> torch.Tensor:
    """Binary bonus only when BOTH <2 cm AND <0.15 rad are satisfied."""
    dist = torch.norm(tcp_pos_error(env, command_name, tcp_cfg), dim=-1)
    angle = torch.norm(tcp_rot_error_axis_angle(env, command_name, tcp_cfg), dim=-1)
    return ((dist < pos_tol) & (angle < rot_tol)).float()
