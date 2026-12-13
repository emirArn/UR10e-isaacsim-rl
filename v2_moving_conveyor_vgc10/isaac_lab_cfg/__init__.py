"""
Gymnasium registration for v2 Moving Conveyor 7-DoF UR10e + Festo Rail + VGC10 task.
"""
import gymnasium as gym

from . import rsl_rl_ppo_cfg, ur10e_7dof_vgc10_v2_env_cfg

gym.register(
    id="Isaac-Conveyor-UR10e-VGC10-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_vgc10_v2_env_cfg.UR10eVGC10V2EnvCfg,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10eVGC10V2PPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Conveyor-UR10e-VGC10-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_vgc10_v2_env_cfg.UR10eVGC10V2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10eVGC10V2PPORunnerCfg,
    },
)
