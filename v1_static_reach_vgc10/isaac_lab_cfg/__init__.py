"""
Gymnasium registration for 7-DoF UR10e + Festo Rail + VGC10 Vacuum Gripper Reach-Pose task.
"""
import gymnasium as gym

from . import rsl_rl_ppo_cfg, ur10e_7dof_vgc10_env_cfg

gym.register(
    id="Isaac-Reach-UR10e-VGC10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_vgc10_env_cfg.UR10eVGC10ReachEnvCfg,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10eVGC10ReachPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Reach-UR10e-VGC10-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ur10e_7dof_vgc10_env_cfg.UR10eVGC10ReachEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.UR10eVGC10ReachPPORunnerCfg,
    },
)
