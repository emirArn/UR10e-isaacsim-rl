#!/usr/bin/env python3
"""
30 Hz Sim-to-Real RL Controller Node + 3-Layer Safety Wrapper + 2FG7 Hybrid Pick
for 7-Axis UR10e + Festo Linear Rail + OnRobot 2FG7.

Matches the exact Isaac Lab training contract:
  - Control rate : 30 Hz (dt = 1/30 s, trajectory horizon = 2 * dt)
  - 7 joints     : [ur10e_base_to_robot_mount, ur10e_shoulder_pan_joint,
                    ur10e_shoulder_lift_joint, ur10e_elbow_joint,
                    ur10e_wrist_1_joint, ur10e_wrist_2_joint, ur10e_wrist_3_joint]
  - TCP frame    : ur10e_gripper_tcp (in fixed 'world' frame)
  - Obs (34-D)   : [q(7), q_dot(7), target_pos(3), target_quat_wxyz(4),
                    pos_err(3), rot_err_axis_angle(3), last_action(7)]
  - Action (7-D) : normalized [-1, 1] delta joint targets * action_scale

Usage (Gazebo dummy test before policy.pt arrives):
  /usr/bin/python3 /home/emirhan/isaac_ur10e_export/rl_controller_node.py --sim

Usage (With trained policy.pt):
  /usr/bin/python3 /home/emirhan/isaac_ur10e_export/rl_controller_node.py --sim --policy /path/to/policy.pt
"""
import argparse
import math
import subprocess
import time
from typing import Optional

import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import tf2_ros


BASE_JOINT_NAMES = [
    "ur10e_base_to_robot_mount",
    "ur10e_shoulder_pan_joint",
    "ur10e_shoulder_lift_joint",
    "ur10e_elbow_joint",
    "ur10e_wrist_1_joint",
    "ur10e_wrist_2_joint",
    "ur10e_wrist_3_joint",
]

# Conservative software limits inside the URDF hardware limits
JOINT_LIMITS_LOW = np.array([0.08, -6.10, -6.10, -3.05, -6.10, -6.10, -6.10], dtype=np.float64)
JOINT_LIMITS_HIGH = np.array([1.92,  6.10,  6.10,  3.05,  6.10,  6.10,  6.10], dtype=np.float64)


# Exact static TCP offsets from wrist_3_link (matches Isaac Lab FrameTransformerCfg)
TCP_OFFSETS = {
    "vgc10": np.array([0.185616, 0.202550, 0.000001], dtype=np.float64),
    "2fg7":  np.array([0.156492, 0.185430, 0.000002], dtype=np.float64),
}


def quat_rotate_vec_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by unit quaternion q=(w, x, y, z)."""
    q_v = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul_wxyz(quat_mul_wxyz(q, q_v), quat_conj_wxyz(q))[1:4]


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_error_axis_angle(q_target_wxyz: np.ndarray, q_curr_wxyz: np.ndarray) -> np.ndarray:
    """Return 3-D axis-angle rotation error from q_curr to q_target."""
    q_err = quat_mul_wxyz(q_target_wxyz, quat_conj_wxyz(q_curr_wxyz))
    if q_err[0] < 0.0:
        q_err = -q_err
    v = q_err[1:4]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(v_norm, float(np.clip(q_err[0], -1.0, 1.0)))
    return (angle / v_norm) * v


class SafetyWrapper:
    """3-layer Sim-to-Real safety filter: EMA + velocity/step clamp + joint/geofence limits."""

    def __init__(
        self,
        dt: float,
        ema_alpha: float = 0.35,
        max_rail_vel: float = 0.10,
        max_joint_vel: float = 0.25,
        z_min: float = 0.05,
    ):
        self.dt = dt
        self.ema_alpha = ema_alpha
        self.max_vel = np.array([max_rail_vel] + [max_joint_vel] * 6, dtype=np.float64)
        self.z_min = z_min
        self.a_filt = np.zeros(7, dtype=np.float64)

    def reset(self):
        self.a_filt[:] = 0.0

    def filter_and_compute_target(
        self,
        a_raw: np.ndarray,
        q_curr: np.ndarray,
        action_scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (q_target, qd_target, a_filt)."""
        # 1. Isaac Lab RelativeJointPositionAction does NOT clip raw PPO actions to [-1, 1];
        #    only guard against extreme outliers (+/- 6.0) and apply EMA smoothing.
        a_safe = np.clip(a_raw, -12.0, 12.0)
        self.a_filt = self.ema_alpha * a_safe + (1.0 - self.ema_alpha) * self.a_filt

        # 2. Compute desired delta and clamp by per-step velocity limit
        delta_q = self.a_filt * action_scale
        max_step = self.max_vel * self.dt
        delta_q = np.clip(delta_q, -max_step, max_step)

        # 3. Clamp target joint positions within safe hardware limits
        q_target = np.clip(q_curr + delta_q, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        qd_target = (q_target - q_curr) / self.dt
        return q_target, qd_target, self.a_filt.copy()


class RLControllerNode(Node):
    def __init__(self, args):
        super().__init__("rl_controller_node")
        self.args = args
        self.dt = 1.0 / args.rate
        self.horizon = args.horizon if args.horizon > 0 else 3.0 * self.dt

        prefix = "sim_" if args.sim else ""
        self.joint_names = [f"{prefix}{n}" for n in BASE_JOINT_NAMES]
        self.wrist3_frame = f"{prefix}ur10e_wrist_3_link"
        self.world_frame = "world"
        self.tcp_offset = TCP_OFFSETS[args.gripper]

        joint_states_topic = "/sim/joint_states" if args.sim else "/joint_states"
        traj_topic = (
            "/sim/sim_scaled_joint_trajectory_controller/joint_trajectory"
            if args.sim
            else "/scaled_joint_trajectory_controller/joint_trajectory"
        )
        self.gripper_topic = (
            "/sim/sim_gripper_controller/joint_trajectory"
            if args.sim
            else "/gripper_controller/joint_trajectory"
        )
        self.gripper_joint = f"{prefix}ur10e_gripper_joint"

        # Action scale (rail m, 6 UR10e joints rad)
        self.action_scale = np.array(
            [args.rail_scale] + [args.joint_scale] * 6, dtype=np.float64
        )

        # Load TorchScript policy or run in dummy (zero-action) mode
        self.policy: Optional[torch.jit.ScriptModule] = None
        self.obs_dim: int = 34
        if args.policy:
            self.policy = torch.jit.load(args.policy, map_location="cpu")
            self.policy.eval()
            if not args.keep_gravity_shift and hasattr(self.policy, "stiffness"):
                # Real UR10e and Gazebo position controllers already compensate gravity;
                # disabling Isaac Lab PD gravity_shift removes the ~6 cm +Z steady-state offset.
                self.policy.stiffness.fill_(1e9)
                self.get_logger().info(
                    "Disabled redundant Isaac PD gravity_shift (stiffness=1e9) for stiff position controller."
                )
            # Auto-detect v1 (34-D) vs v2 moving-conveyor (37-D with target_vel)
            for candidate_dim in (37, 34):
                try:
                    with torch.no_grad():
                        self.policy(torch.zeros(1, candidate_dim, dtype=torch.float32))
                    self.obs_dim = candidate_dim
                    break
                except Exception:
                    pass
            mode_tag = "v2 (37-D + target_vel)" if self.obs_dim == 37 else "v1 (34-D static)"
            self.get_logger().info(f"Loaded TorchScript policy: {args.policy} | mode={mode_tag}")
        else:
            self.get_logger().warn(
                "No --policy provided: running in DUMMY mode (zero action, safe hold)."
            )

        self.safety = SafetyWrapper(
            dt=self.dt,
            ema_alpha=args.ema_alpha,
            max_rail_vel=args.max_rail_vel,
            max_joint_vel=args.max_joint_vel,
            z_min=args.z_min,
        )

        # State buffers
        self.q_map: dict[str, float] = {}
        self.qd_map: dict[str, float] = {}
        self.last_js_time: float = 0.0
        self.last_action = np.zeros(7, dtype=np.float64)

        self.target_pos: Optional[np.ndarray] = None
        self.target_quat_wxyz: Optional[np.ndarray] = None
        self.target_vel = np.zeros(3, dtype=np.float64)
        self.last_vel_time: float = 0.0

        # Hybrid Pick state machine
        self.in_tolerance_since: Optional[float] = None
        self.pick_state = "REACHING"  # REACHING -> CLOSING -> LIFTING -> DONE
        self.pick_timer_start: float = 0.0
        self.last_log_time: float = 0.0

        # TF2 listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ROS interfaces
        self.js_sub = self.create_subscription(
            JointState, joint_states_topic, self._js_cb, 10
        )
        self.target_sub = self.create_subscription(
            PoseStamped, "/target_pose", self._target_cb, 10
        )
        self.target_vel_sub = self.create_subscription(
            Vector3Stamped, "/target_vel", self._target_vel_cb, 10
        )
        self.traj_pub = self.create_publisher(JointTrajectory, traj_topic, 10)
        self.gripper_pub = self.create_publisher(JointTrajectory, self.gripper_topic, 10)
        self.suction_pub = self.create_publisher(Bool, "/suction/enable", 10)
        self.timer = self.create_timer(self.dt, self._control_loop)

        self.get_logger().info(
            f"RLControllerNode ready | rate={args.rate:.1f} Hz | sim={args.sim} | "
            f"gripper={args.gripper} | wrist3={self.wrist3_frame} (+TCP offset) | "
            f"pub={traj_topic} | waiting for /target_pose..."
        )

    def _js_cb(self, msg: JointState):
        for i, name in enumerate(msg.name):
            if name in self.joint_names:
                self.q_map[name] = msg.position[i]
                if i < len(msg.velocity):
                    self.qd_map[name] = msg.velocity[i]
                else:
                    self.qd_map[name] = 0.0
        self.last_js_time = time.monotonic()

    def _target_vel_cb(self, msg: Vector3Stamped):
        self.target_vel = np.array(
            [msg.vector.x, msg.vector.y, msg.vector.z], dtype=np.float64
        )
        self.last_vel_time = time.monotonic()

    def _target_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        if p.z < self.args.z_min:
            self.get_logger().error(
                f"GEOFENCE REJECTED /target_pose: z={p.z:.3f} m < z_min={self.args.z_min:.3f} m"
            )
            return
        quat = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
        norm = np.linalg.norm(quat)
        if norm < 1e-6:
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            quat /= norm

        prev_pos = self.target_pos
        self.target_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.target_quat_wxyz = quat
        self.pick_state = "REACHING"
        self.in_tolerance_since = None
        if prev_pos is None or float(np.linalg.norm(self.target_pos - prev_pos)) > 0.05:
            self.get_logger().info(
                f"New /target_pose accepted: pos={np.round(self.target_pos, 3)}, "
                f"quat_wxyz={np.round(self.target_quat_wxyz, 3)}"
            )

    def _lookup_tcp(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        try:
            tf = self.tf_buffer.lookup_transform(
                self.world_frame, self.wrist3_frame, Time()
            )
            t = tf.transform.translation
            r = tf.transform.rotation
            w3_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
            w3_quat = np.array([r.w, r.x, r.y, r.z], dtype=np.float64)
            tcp_pos = w3_pos + quat_rotate_vec_wxyz(w3_quat, self.tcp_offset)
            return tcp_pos, w3_quat
        except Exception as e:
            self._last_tf_err = str(e)
            return None

    def _command_gripper(self, close: bool, duration_s: float = 0.6):
        if self.args.gripper == "vgc10":
            self.suction_pub.publish(Bool(data=close))
            return
        pos_m = 0.025 if close else 0.0
        traj = JointTrajectory()
        traj.joint_names = [self.gripper_joint]
        pt = JointTrajectoryPoint()
        pt.positions = [pos_m]
        sec = int(duration_s)
        nsec = int((duration_s - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points = [pt]
        self.gripper_pub.publish(traj)

    def _publish_arm(self, q_target: np.ndarray, qd_target: np.ndarray):
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = q_target.tolist()
        # Omit pt.velocities: passing noisy finite-diff velocities to
        # scaled_joint_trajectory_controller causes cubic-spline overshoot/chatter.
        sec = int(self.horizon)
        nsec = int((self.horizon - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points = [pt]
        self.traj_pub.publish(traj)

    def _control_loop(self):
        now = time.monotonic()

        # Watchdog: require fresh joint states on all 7 joints
        if len(self.q_map) < len(self.joint_names) or (now - self.last_js_time) > 0.5:
            return

        if self.target_pos is None or self.target_quat_wxyz is None:
            return

        tcp = self._lookup_tcp()
        if tcp is None:
            if now - self.last_log_time > 2.0:
                self.get_logger().warn(
                    f"Waiting for TF {self.world_frame} -> {self.wrist3_frame}: "
                    f"{getattr(self, '_last_tf_err', '')}"
                )
                self.last_log_time = now
            return

        tcp_pos, tcp_quat = tcp

        # Geofence check on live TCP
        if tcp_pos[2] < self.args.z_min:
            self.get_logger().error(
                f"GEOFENCE TRIGGERED: TCP z={tcp_pos[2]:.3f} m < {self.args.z_min:.3f} m. Holding."
            )
            return

        q_curr = np.array([self.q_map[n] for n in self.joint_names], dtype=np.float64)
        qd_curr = np.array([self.qd_map[n] for n in self.joint_names], dtype=np.float64)

        pos_err = self.target_pos - tcp_pos
        rot_err = quat_error_axis_angle(self.target_quat_wxyz, tcp_quat)

        # Optional Z compensation for policies trained with Isaac Lab PD gravity sag
        policy_target_pos = self.target_pos + np.array([0.0, 0.0, self.args.z_offset], dtype=np.float64)
        policy_pos_err = policy_target_pos - tcp_pos

        # Expire stale /target_vel back to zero so static targets always get v=0
        active_vel = self.target_vel if (now - self.last_vel_time) < 0.25 else np.zeros(3, dtype=np.float64)

        # Build exact 34-D (v1) or 37-D (v2) observation vector
        obs_parts = [
            q_curr,                  # 7
            qd_curr,                 # 7
            policy_target_pos,       # 3
            self.target_quat_wxyz,   # 4
            policy_pos_err,          # 3
            rot_err,                 # 3
            self.last_action,        # 7
        ]
        if self.obs_dim == 37:
            obs_parts.append(active_vel)  # 3
        obs = np.concatenate(obs_parts).astype(np.float32)

        # Hybrid Pick state machine
        if self.args.auto_pick and self.pick_state == "REACHING":
            if np.linalg.norm(pos_err) < 0.02 and np.linalg.norm(rot_err) < 0.15:
                if self.in_tolerance_since is None:
                    self.in_tolerance_since = now
                elif (now - self.in_tolerance_since) >= 0.5:
                    self.get_logger().info(f"Target reached! Activating {self.args.gripper} gripper...")
                    self._command_gripper(True, duration_s=0.6)
                    self.pick_state = "CLOSING"
                    self.pick_timer_start = now
            else:
                self.in_tolerance_since = None
        elif self.pick_state == "CLOSING":
            if (now - self.pick_timer_start) >= 0.8:
                self.target_pos = self.target_pos + np.array([0.0, 0.0, 0.15])
                self.pick_state = "LIFTING"
                self.get_logger().info(
                    f"Gripper closed. Lifting to z={self.target_pos[2]:.3f} m..."
                )
            return  # Hold arm still while fingers close

        # Deadband: when locked onto a STATIC target (<8 mm & <0.04 rad), hold rock-steady
        pos_err_norm = float(np.linalg.norm(pos_err))
        rot_err_norm = float(np.linalg.norm(rot_err))
        target_speed = float(np.linalg.norm(active_vel))
        if target_speed < 0.01 and pos_err_norm < 0.008 and rot_err_norm < 0.04:
            self.safety.reset()
            self.last_action[:] = 0.0
            if now - self.last_log_time >= 1.0:
                self.get_logger().info(
                    f"[{self.pick_state} | LOCKED] pos_err={pos_err_norm*100:.2f} cm | "
                    f"rot_err={rot_err_norm:.3f} rad | tcp={np.round(tcp_pos, 3)}"
                )
                self.last_log_time = now
            return

        # Policy inference (<1 ms on CPU)
        t0 = time.perf_counter()
        if self.policy is not None:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0)
                a_raw = self.policy(obs_t).squeeze(0).cpu().numpy().astype(np.float64)
        else:
            a_raw = np.zeros(7, dtype=np.float64)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # 3-layer Safety Wrapper
        q_target, qd_target, a_filt = self.safety.filter_and_compute_target(
            a_raw, q_curr, self.action_scale
        )
        # Feed raw policy action into last_action (matches Isaac Lab mdp.last_action)
        self.last_action = a_raw.copy()

        if not self.args.dry_run:
            self._publish_arm(q_target, qd_target)

        if now - self.last_log_time >= 1.0:
            self.get_logger().info(
                f"[{self.pick_state}] pos_err={np.linalg.norm(pos_err)*100:.1f} cm | "
                f"rot_err={np.linalg.norm(rot_err):.2f} rad | "
                f"tcp={np.round(tcp_pos, 3)} | infer={infer_ms:.2f} ms\n"
                f"    q={np.round(q_curr, 2)} | a_raw={np.round(a_raw, 2)} | q_tgt={np.round(q_target, 2)}"
            )
            self.last_log_time = now


def main():
    parser = argparse.ArgumentParser(description="30 Hz RL Controller Node + Safety Wrapper")
    parser.add_argument("--sim", action="store_true", help="Run against Gazebo /sim controllers")
    parser.add_argument("--gripper", choices=["vgc10", "2fg7"], default="vgc10", help="Active end-effector")
    parser.add_argument("--policy", type=str, default="", help="Path to TorchScript policy.pt")
    parser.add_argument("--rate", type=float, default=30.0, help="Control loop rate (Hz)")
    parser.add_argument("--horizon", type=float, default=0.0, help="Trajectory horizon (s); 0 => 3x dt")
    parser.add_argument("--rail-scale", type=float, default=0.02, help="Action scale for linear rail (m)")
    parser.add_argument("--joint-scale", type=float, default=0.05, help="Action scale for UR10e joints (rad)")
    parser.add_argument("--ema-alpha", type=float, default=0.35, help="EMA low-pass filter alpha")
    parser.add_argument("--max-rail-vel", type=float, default=0.10, help="Safety rail speed limit (m/s)")
    parser.add_argument("--max-joint-vel", type=float, default=0.25, help="Safety UR10e joint speed limit (rad/s)")
    parser.add_argument("--z-min", type=float, default=0.05, help="Geofence minimum Z height (m)")
    parser.add_argument("--z-offset", type=float, default=0.0, help="Z target compensation for Isaac PD sag (m), e.g. -0.065")
    parser.add_argument("--auto-pick", action="store_true", help="Enable 2FG7 Hybrid Pick when within 2 cm")
    parser.add_argument("--keep-gravity-shift", action="store_true", help="Keep Isaac PD gravity_shift inside policy")
    parser.add_argument("--dry-run", action="store_true", help="Compute obs/safety without publishing commands")
    args, remaining = parser.parse_known_args()

    if args.sim:
        subprocess.run(["pkill", "-f", "real_to_sim_bridge"], check=False)

    rclpy.init(args=list(remaining))
    node = RLControllerNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
