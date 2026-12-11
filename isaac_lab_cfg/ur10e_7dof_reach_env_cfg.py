"""
Isaac Lab 2.0+ Environment Configuration for 7-DoF UR10e + Festo Linear Rail + OnRobot 2FG7.

100% matched with rl_controller_node.py:
  - Control rate : 30 Hz (sim.dt = 1/120, decimation = 4)
  - 7 joints     : exact order preserved
  - Action       : RelativeJointPositionAction (q_target = q_curr + a * scale)
  - TCP          : ur10e_wrist_3_link + offset (0.156492, 0.185430, 0.000002)
  - Obs (34-D)   : [q(7), q_dot(7), target_pose(7), pos_err(3), rot_err(3), last_action(7)]

ARKADASININ DUZELTECEGI TEK SATIR:
  Asagidaki USD_PATH degiskenine kendi bilgisayarindaki ur10e_ifarlab_cell.usd yolunu yaz!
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
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab.envs.mdp as mdp

from . import mdp_custom


# ==============================================================================
# >>> SADECE BU SATIRI KENDI PC'NDEKI .usd DOSYA YOLUNA GORE GUNCELLE <<<
# ==============================================================================
USD_PATH = "/home/KULLANICI_ADIN/ur10e_ifarlab_urdf/ur10e_ifarlab_cell.usd"

# Kesin 7 eklem sirasi (rl_controller_node.py ile birebir ayni)
JOINT_NAMES_7DOF = [
    "ur10e_base_to_robot_mount",
    "ur10e_shoulder_pan_joint",
    "ur10e_shoulder_lift_joint",
    "ur10e_elbow_joint",
    "ur10e_wrist_1_joint",
    "ur10e_wrist_2_joint",
    "ur10e_wrist_3_joint",
]


# ==============================================================================
# 1. ROBOT & SAHNE TANIMI
# ==============================================================================
UR10E_7DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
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
            "ur10e_gripper_joint": 0.0,
            "ur10e_right_finger_joint": 0.0,
        },
    ),
    actuators={
        # Grup 1: UR10e 6 doner eklem (hizli PD)
        "ur10e_arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "ur10e_shoulder_pan_joint",
                "ur10e_shoulder_lift_joint",
                "ur10e_elbow_joint",
                "ur10e_wrist_1_joint",
                "ur10e_wrist_2_joint",
                "ur10e_wrist_3_joint",
            ],
            velocity_limit_sim=2.09,
            effort_limit_sim=330.0,
            stiffness=800.0,
            damping=40.0,
        ),
        # Grup 2: Festo CMMT lineer ray (1-3 adim gecikmeli, gercek Modbus + atalet icin)
        "linear_rail": DelayedPDActuatorCfg(
            joint_names_expr=["ur10e_base_to_robot_mount"],
            velocity_limit_sim=1.25,
            effort_limit_sim=1000.0,
            stiffness=1500.0,
            damping=120.0,
            min_delay=1,
            max_delay=3,
        ),
        # Grup 3: OnRobot 2FG7 parmaklari (Faz 1'de sabit kilitli, sallanmasin)
        "gripper_fingers": ImplicitActuatorCfg(
            joint_names_expr=[
                "ur10e_gripper_joint",
                "ur10e_right_finger_joint",
            ],
            velocity_limit_sim=1.0,
            effort_limit_sim=200.0,
            stiffness=2000.0,
            damping=100.0,
        ),
    },
)


@configclass
class UR10e7DoFSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot: ArticulationCfg = UR10E_7DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 2FG7 parmak uclarinin tam kavrama merkezi (ur10e_wrist_3_link uzerinden exact offset)
    gripper_tcp: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur10e_wrist_3_link",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/ur10e_wrist_3_link",
                name="gripper_tcp",
                offset=OffsetCfg(
                    pos=(0.156492, 0.185430, 0.000002),
                    rot=(1.0, 0.0, 0.0, 0.0),
                ),
            ),
        ],
    )


# ==============================================================================
# 2. HEDEF KOMUTLARI (Sabit world ekseninde rastgele 6-DoF poz)
# ==============================================================================
@configclass
class CommandsCfg:
    # NOT: pos_x, pos_y, pos_z araliklarini play.py'de 3D izleyerek masa/konveyor
    # calisma alanina gore daraltabilir veya genisletebilirsiniz.
    ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="ur10e_wrist_3_link",
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.85),
            pos_y=(0.35, 1.70),
            pos_z=(0.90, 1.45),
            roll=(-0.5, 0.5),
            pitch=(math.pi - 0.5, math.pi + 0.5),  # agirlikli asagi/acili yaklasim
            yaw=(-math.pi, math.pi),
        ),
    )


# ==============================================================================
# 3. EYLEM UZAYI (7-DoF Relative Joint Position — rl_controller_node.py ile ayni)
# ==============================================================================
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


# ==============================================================================
# 4. GOZLEM UZAYI (34 Boyut — rl_controller_node.py ile birebir ayni sira!)
# ==============================================================================
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True
                )
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True
                )
            },
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        target_pose = ObsTerm(
            func=mdp_custom.target_pose_command,
            params={"command_name": "ee_pose"},
        )
        pos_err = ObsTerm(
            func=mdp_custom.tcp_pos_error,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        )
        rot_err = ObsTerm(
            func=mdp_custom.tcp_rot_error_axis_angle,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.02, n_max=0.02),
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ==============================================================================
# 5. DOMAIN RANDOMIZATION & RESET
# ==============================================================================
@configclass
class EventCfg:
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True
            ),
            "position_range": (-0.25, 0.25),
            "velocity_range": (0.0, 0.0),
        },
    )
    # Motor / ray stiffness-damping sapmasi (Sim-to-Real dayanikliligi)
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True
            ),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


# ==============================================================================
# 6. ODUL FONKSIYONU (Pozisyon + Hassasiyet + Yonelim + Titreme Cezasi)
# ==============================================================================
@configclass
class RewardsCfg:
    pos_tracking = RewTerm(
        func=mdp_custom.reward_pos_tracking,
        weight=2.0,
        params={"std": 0.5, "command_name": "ee_pose"},
    )
    pos_precision = RewTerm(
        func=mdp_custom.reward_pos_precision,
        weight=3.0,
        params={"std": 0.05, "command_name": "ee_pose"},
    )
    rot_tracking = RewTerm(
        func=mdp_custom.reward_rot_tracking,
        weight=1.0,
        params={"std": 0.5, "command_name": "ee_pose"},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.002,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=JOINT_NAMES_7DOF, preserve_order=True
            )
        },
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
        params={"term_name": "joint_vel", "weight": -0.01, "num_steps": 4500},
    )


# ==============================================================================
# 7. ANA ORTAM CONFIG'LERI (Train ve Play)
# ==============================================================================
@configclass
class UR10e7DoFReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: UR10e7DoFSceneCfg = UR10e7DoFSceneCfg(num_envs=2048, env_spacing=5.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        # 120 Hz fizik / 4 decimation = TAM 30 Hz kontrol frekansi
        self.decimation = 4
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.episode_length_s = 12.0


@configclass
class UR10e7DoFReachEnvCfg_PLAY(UR10e7DoFReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
