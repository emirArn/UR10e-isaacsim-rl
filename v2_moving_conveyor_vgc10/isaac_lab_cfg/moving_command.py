"""
Custom Moving Conveyor Pose Command for Isaac Lab (v2).

Outputs a 10-D command tensor per environment:
  [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z, vel_x, vel_y, vel_z]

- 75% of resamples: moving target flowing along +Y conveyor at vy in [0.05, 0.35] m/s,
  with random mid-episode speed changes (variable-speed conveyor).
- 25% of resamples: static target (vel = 0) across the full workspace (including toolkit1-4)
  so the policy preserves 4 mm static Pick & Place precision.
"""
from __future__ import annotations

import math
from dataclasses import MISSING
from typing import Sequence, TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_unique

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class MovingConveyorPoseCommand(CommandTerm):
    """Command generator producing 6-DoF target pose + 3-D linear velocity."""

    cfg: MovingConveyorPoseCommandCfg

    def __init__(self, cfg: MovingConveyorPoseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # 10-D buffer: [pos(3), quat_wxyz(4), vel(3)] in env local frame
        self.pose_vel_command = torch.zeros(self.num_envs, 10, device=self.device)
        self.pose_vel_command[:, 3] = 1.0  # valid unit quat
        self._is_moving = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.pose_vel_command

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        r = torch.empty(n, device=self.device)

        # Decide which envs get moving conveyor targets vs static workspace targets
        is_moving = r.uniform_(0.0, 1.0) >= self.cfg.static_prob
        self._is_moving[env_ids] = is_moving

        # Sample static targets over full workspace
        px = torch.empty(n, device=self.device).uniform_(*self.cfg.pos_x)
        py = torch.empty(n, device=self.device).uniform_(*self.cfg.pos_y)
        pz = torch.empty(n, device=self.device).uniform_(*self.cfg.pos_z)

        # Overwrite moving targets to start on the conveyor belt
        if is_moving.any():
            m_count = int(is_moving.sum().item())
            px[is_moving] = torch.empty(m_count, device=self.device).uniform_(*self.cfg.belt_x)
            py[is_moving] = torch.empty(m_count, device=self.device).uniform_(*self.cfg.belt_start_y)
            pz[is_moving] = torch.empty(m_count, device=self.device).uniform_(*self.cfg.belt_z)

        self.pose_vel_command[env_ids, 0] = px
        self.pose_vel_command[env_ids, 1] = py
        self.pose_vel_command[env_ids, 2] = pz

        # Strictly top-down VGC10 orientation
        roll = torch.empty(n, device=self.device).uniform_(*self.cfg.roll)
        pitch = torch.empty(n, device=self.device).uniform_(*self.cfg.pitch)
        yaw = torch.empty(n, device=self.device).uniform_(*self.cfg.yaw)
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        self.pose_vel_command[env_ids, 3:7] = quat_unique(quat)

        # Linear velocity: [0, vy, 0] for moving, [0, 0, 0] for static
        vel = torch.zeros(n, 3, device=self.device)
        if is_moving.any():
            m_count = int(is_moving.sum().item())
            vel[is_moving, 1] = torch.empty(m_count, device=self.device).uniform_(*self.cfg.belt_vy)
        self.pose_vel_command[env_ids, 7:10] = vel

    def _update_command(self):
        dt = self._env.step_dt
        # Integrate target position along velocity
        self.pose_vel_command[:, 0:3] += self.pose_vel_command[:, 7:10] * dt

        # Random mid-episode speed perturbation on moving targets (variable-speed conveyor)
        if self.cfg.speed_change_prob_per_step > 0.0:
            change_mask = self._is_moving & (
                torch.rand(self.num_envs, device=self.device) < self.cfg.speed_change_prob_per_step
            )
            if change_mask.any():
                c_count = int(change_mask.sum().item())
                self.pose_vel_command[change_mask, 8] = torch.empty(
                    c_count, device=self.device
                ).uniform_(*self.cfg.belt_vy)

        # Clamp at end of rail reach (y_max) and stop velocity there
        at_end = self.pose_vel_command[:, 1] >= self.cfg.belt_y_max
        if at_end.any():
            self.pose_vel_command[at_end, 1] = self.cfg.belt_y_max
            self.pose_vel_command[at_end, 7:10] = 0.0
            self._is_moving[at_end] = False


@configclass
class MovingConveyorPoseCommandCfg(CommandTermCfg):
    """Configuration for MovingConveyorPoseCommand."""

    class_type: type = MovingConveyorPoseCommand

    # Fraction of commands that are stationary (preserves static Pick & Place + toolkit1-4)
    static_prob: float = 0.25

    # Full workspace ranges (static targets)
    pos_x: tuple[float, float] = (0.25, 0.85)
    pos_y: tuple[float, float] = (0.10, 1.75)
    pos_z: tuple[float, float] = (0.82, 1.45)

    # Moving conveyor belt ranges
    belt_x: tuple[float, float] = (0.50, 0.78)
    belt_start_y: tuple[float, float] = (0.10, 0.80)
    belt_z: tuple[float, float] = (0.85, 1.15)
    belt_y_max: float = 1.75
    belt_vy: tuple[float, float] = (0.05, 0.35)

    # ~1 speed change every 2.5 s at 30 Hz (1 / 75)
    speed_change_prob_per_step: float = 1.0 / 75.0

    # VGC10 strictly vertical top-down orientation
    roll: tuple[float, float] = (-math.pi / 2.0 - 0.05, -math.pi / 2.0 + 0.05)
    pitch: tuple[float, float] = (1.00, 1.10)
    yaw: tuple[float, float] = (-math.pi, math.pi)
