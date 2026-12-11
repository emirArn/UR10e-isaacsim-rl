"""
Gymnasium registration for 7-DoF UR10e + Festo Rail + OnRobot 2FG7 Reach-Pose task.
"""
import gymnasium as gym

from . import rsl_rl_ppo_cfg, ur10e_7dof_reach_env_cfg

gym.register(
    id="Isaac-Reach-UR10e-7DoF-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_reach_env_cfg.UR10e7DoFReachEnvCfg,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10e7DoFReachPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Reach-UR10e-7DoF-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_reach_env_cfg.UR10e7DoFReachEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10e7DoFReachPPORunnerCfg,
    },
)
