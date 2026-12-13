"""
Isaac Lab 2.0 / 3.0 Environment Config for v2 Moving Conveyor 7-DoF UR10e + Festo Rail + VGC10.

Key upgrades over v1 (4 mm static):
  - MovingConveyorPoseCommand: 75% moving (+Y at 0.05..0.35 m/s with variable-speed changes),
    25% static (preserves 4 mm Pick & Place and toolkit1..4 precision)
  - 37-D Observation: v1's exact 34-D + target_vel(3) at the end [34:37]
  - Proximity-gated TCP velocity-matching reward (reward_vel_matching)
  - replicate_physics=True enabled by default for ~100k+ steps/s on GPU

NOTE FOR TRAINING:
  Update USD_PATH below to your lightweight training USD (with 4 static box colliders).
"""
from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as mdp

# Compatible with both Isaac Lab 2.x (AdditiveUniformNoiseCfg) and 3.0 (UniformNoiseCfg)
try:
    from isaaclab.utils.noise import UniformNoiseCfg as Unoise
except ImportError:
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from . import mdp_custom_v2
from .moving_command import MovingConveyorPoseCommandCfg


# ==============================================================================
# >>> UPDATE THIS PATH TO YOUR LIGHTWEIGHT VGC10 TRAINING USD <<<
# ==============================================================================
USD_PATH = "/home/KULLANICI_ADIN/ur10e-7dof-isaac-rl/ur10e_ifarlab_vgc10.usd"

JOINT_NAMES_7DOF = [
    "ur10e_base_to_robot_mount",
    "ur10e_shoulder_pan_joint",
    "ur10e_shoulder_lift_joint",
    "ur10e_elbow_joint",
    "ur10e_wrist_1_joint",
    "ur10e_wrist_2_joint",
    "ur10e_wrist_3_joint",
]


UR10E_VGC10_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "ur10e_base_to_robot_mount": 1.0,
            "ur10e_shoulder_pan_joint": 0.0,
            "ur10e_shoulder_lift_joint": -1.57,
            "ur10e_elbow_joint": 1.57,
            "ur10e_wrist_1_joint": -1.57,
            "ur10e_wrist_2_joint": -1.57,
            "ur10e_wrist_3_joint": 0.0,
        },
    ),
    actuators={
        "ur10e_arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "ur10e_shoulder_pan_joint",
                "ur10e_shoulder_lift_joint",
                "ur10e_elbow_joint",
                "ur10e_wrist_1_joint",
                "ur10e_wrist_2_joint",
                "ur10e_wrist_3_joint",
            ],
            velocity_limit_sim=1.50,
            effort_limit_sim=330.0,
            stiffness=800.0,
            damping=40.0,
        ),
        "linear_rail": DelayedPDActuatorCfg(
            joint_names_expr=["ur10e_base_to_robot_mount"],
            velocity_limit_sim=0.75,
            effort_limit_sim=1000.0,
            stiffness=1500.0,
            damping=120.0,
            min_delay=1,
            max_delay=3,
        ),
    },
)


@configclass
class UR10eVGC10V2SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot: ArticulationCfg = UR10E_VGC10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    vacuum_tcp: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur10e_wrist_3_link",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/ur10e_wrist_3_link",
                name="vacuum_tcp",
                offset=OffsetCfg(
                    pos=(0.185616, 0.202550, 0.000001),
                    rot=(1.0, 0.0, 0.0, 0.0),
                ),
            ),
        ],
    )


@configclass
class CommandsCfg:
    ee_pose = MovingConveyorPoseCommandCfg(
        resampling_time_range=(4.0, 5.0),
        debug_vis=False,
        static_prob=0.25,
        pos_x=(0.25, 0.85),
        pos_y=(0.10, 1.75),
        pos_z=(0.82, 1.45),
        belt_x=(0.50, 0.78),
        belt_start_y=(0.10, 0.80),
        belt_z=(0.85, 1.15),
        belt_y_max=1.75,
        belt_vy=(0.05, 0.35),
        speed_change_prob_per_step=1.0 / 75.0,
        roll=(-math.pi / 2.0 - 0.05, -math.pi / 2.0 + 0.05),
        pitch=(1.00, 1.10),
        yaw=(-math.pi, math.pi),
    )


@configclass
class ActionsCfg:
    arm_and_rail = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES_7DOF,
        preserve_order=True,
        scale={
            "ur10e_base_to_robot_mount": 0.02,
            "ur10e_shoulder_pan_joint": 0.05,
            "ur10e_shoulder_lift_joint": 0.05,
            "ur10e_elbow_joint": 0.05,
            "ur10e_wrist_1_joint": 0.05,
            "ur10e_wrist_2_joint": 0.05,
            "ur10e_wrist_3_joint": 0.05,
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Exact 37-D order matched with rl_controller_node.py:
        # [q(7), qd(7), target_pose(7), pos_err(3), rot_err(3), last_action(7), target_vel(3)]
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True)},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        target_pose = ObsTerm(
            func=mdp_custom_v2.target_pose_command,
            params={"command_name": "ee_pose"},
        )
        pos_err = ObsTerm(
            func=mdp_custom_v2.tcp_pos_error,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.0015, n_max=0.0015),
        )
        rot_err = ObsTerm(
            func=mdp_custom_v2.tcp_rot_error_axis_angle,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.008, n_max=0.008),
        )
        last_action = ObsTerm(func=mdp.last_action)
        target_vel = ObsTerm(
            func=mdp_custom_v2.target_vel_command,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.015, n_max=0.015),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True),
            "position_range": (-0.25, 0.25),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


@configclass
class RewardsCfg:
    pos_tracking = RewTerm(
        func=mdp_custom_v2.reward_pos_tracking,
        weight=2.0,
        params={"std": 0.5, "command_name": "ee_pose"},
    )
    pos_precision = RewTerm(
        func=mdp_custom_v2.reward_pos_precision,
        weight=3.0,
        params={"std": 0.02, "command_name": "ee_pose"},
    )
    rot_tracking = RewTerm(
        func=mdp_custom_v2.reward_rot_tracking,
        weight=-0.5,
        params={"command_name": "ee_pose"},
    )
    rot_precision = RewTerm(
        func=mdp_custom_v2.reward_rot_precision,
        weight=2.0,
        params={"std": 0.35, "command_name": "ee_pose"},
    )
    pose_precision = RewTerm(
        func=mdp_custom_v2.reward_pose_precision,
        weight=3.0,
        params={"pos_std": 0.03, "rot_std": 0.15, "command_name": "ee_pose"},
    )
    pose_success = RewTerm(
        func=mdp_custom_v2.reward_pose_success,
        weight=2.0,
        params={"pos_tol": 0.01, "rot_tol": 0.08, "command_name": "ee_pose"},
    )
    vel_matching = RewTerm(
        func=mdp_custom_v2.reward_vel_matching,
        weight=2.0,
        params={"vel_std": 0.12, "prox_std": 0.12, "command_name": "ee_pose"},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,  # Softer so rail can smoothly cruise at 0.35 m/s
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True)},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -0.05, "num_steps": 4500},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -0.004, "num_steps": 4500},
    )


@configclass
class UR10eVGC10V2EnvCfg(ManagerBasedRLEnvCfg):
    scene: UR10eVGC10V2SceneCfg = UR10eVGC10V2SceneCfg(
        num_envs=2048, env_spacing=5.0, replicate_physics=True
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.episode_length_s = 12.0


@configclass
class UR10eVGC10V2EnvCfg_PLAY(UR10eVGC10V2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
