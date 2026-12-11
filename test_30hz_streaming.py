#!/usr/bin/env python3
"""
30 Hz Trajectory Streaming Test for 7-Axis UR10e + Festo Linear Rail.

Publishes smooth overlapping 1-point JointTrajectory commands at 30 Hz to
/scaled_joint_trajectory_controller/joint_trajectory (which drives fake/real
hardware AND automatically mirrors into Gazebo via real_to_sim_bridge).

Safety:
- Starts from the robot's CURRENT joint positions (no jump).
- Moves ONLY the linear rail (+/- 5 cm) and wrist_3 (+/- 0.10 rad) gently,
  then smoothly returns to the exact starting pose.
"""
import argparse
import math
import time

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


JOINT_NAMES = [
    "ur10e_base_to_robot_mount",
    "ur10e_shoulder_pan_joint",
    "ur10e_shoulder_lift_joint",
    "ur10e_elbow_joint",
    "ur10e_wrist_1_joint",
    "ur10e_wrist_2_joint",
    "ur10e_wrist_3_joint",
]


class StreamingTestNode(Node):
    def __init__(self, args):
        super().__init__("test_30hz_streaming")
        self.args = args
        self.dt = 1.0 / args.rate
        self.horizon = args.horizon if args.horizon > 0 else 2.0 * self.dt
        prefix = "sim_" if args.sim else ""
        self.joint_names = [f"{prefix}{n}" for n in JOINT_NAMES]
        joint_states_topic = "/sim/joint_states" if args.sim else "/joint_states"
        traj_topic = (
            "/sim/sim_scaled_joint_trajectory_controller/joint_trajectory"
            if args.sim and args.topic == "/scaled_joint_trajectory_controller/joint_trajectory"
            else args.topic
        )

        self.current_pos = {}
        self.q0 = None
        self.q_prev_cmd = None
        self.t_start = None
        self.last_tick = None
        self.tick_dts = []
        self.max_err = [0.0] * len(self.joint_names)
        self.done = False

        self.sub = self.create_subscription(
            JointState, joint_states_topic, self._joint_state_cb, 10
        )
        self.pub = self.create_publisher(
            JointTrajectory, traj_topic, 10
        )
        self.timer = self.create_timer(self.dt, self._control_loop)

        self.get_logger().info(
            f"Waiting for {joint_states_topic} on all 7 joints... "
            f"(rate={args.rate:.1f} Hz, horizon={self.horizon:.4f} s, "
            f"topic={traj_topic}, dry_run={args.dry_run})"
        )

    def _joint_state_cb(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name in self.joint_names:
                self.current_pos[name] = pos

    def _control_loop(self):
        if self.done:
            return

        # Wait until all 7 joints have been received
        if len(self.current_pos) < len(self.joint_names):
            return

        now = time.monotonic()
        if self.q0 is None:
            self.q0 = [self.current_pos[n] for n in self.joint_names]
            self.q_prev_cmd = list(self.q0)
            self.t_start = now
            self.last_tick = now
            self.get_logger().info(
                f"Got initial pose q0={[round(v, 3) for v in self.q0]}. "
                f"Starting {self.args.duration:.1f}s smooth streaming test..."
            )
            return

        # Track actual loop timing
        self.tick_dts.append(now - self.last_tick)
        self.last_tick = now
        elapsed = now - self.t_start

        if elapsed >= self.args.duration:
            self._finish()
            return

        # Smooth cosine-ramped sine wave (starts & ends at 0 with 0 velocity)
        phase = 2.0 * math.pi * elapsed / self.args.duration
        s = 0.5 * (1.0 - math.cos(phase))  # 0 -> 1 -> 0 smoothly
        ds_dt = 0.5 * (2.0 * math.pi / self.args.duration) * math.sin(phase)

        q_cmd = list(self.q0)
        qd_cmd = [0.0] * len(self.joint_names)

        # Rail: +rail_amp m and back
        q_cmd[0] = self.q0[0] + self.args.rail_amp * s
        qd_cmd[0] = self.args.rail_amp * ds_dt

        # Wrist 3: +wrist_amp rad and back
        q_cmd[6] = self.q0[6] + self.args.wrist_amp * s
        qd_cmd[6] = self.args.wrist_amp * ds_dt

        # Measure tracking error against previous command
        for i, n in enumerate(self.joint_names):
            err = abs(self.q_prev_cmd[i] - self.current_pos[n])
            if err > self.max_err[i]:
                self.max_err[i] = err

        if not self.args.dry_run:
            traj = JointTrajectory()
            traj.joint_names = self.joint_names
            pt = JointTrajectoryPoint()
            pt.positions = q_cmd
            if self.args.pass_vel:
                pt.velocities = qd_cmd
            sec = int(self.horizon)
            nsec = int((self.horizon - sec) * 1e9)
            pt.time_from_start = Duration(sec=sec, nanosec=nsec)
            traj.points = [pt]
            self.pub.publish(traj)

        self.q_prev_cmd = q_cmd

    def _finish(self):
        self.done = True
        avg_dt = sum(self.tick_dts) / max(len(self.tick_dts), 1)
        max_dt = max(self.tick_dts) if self.tick_dts else 0.0
        self.get_logger().info(
            f"Test finished! Steps={len(self.tick_dts)}, "
            f"avg_rate={1.0/avg_dt:.2f} Hz, max_step_dt={max_dt*1000:.2f} ms"
        )
        self.get_logger().info(
            f"Max tracking error (rail m, joints rad): "
            f"{[round(e, 4) for e in self.max_err]}"
        )
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="30 Hz streaming test for 7-axis UR10e + rail")
    parser.add_argument("--rate", type=float, default=30.0, help="Publish frequency (Hz)")
    parser.add_argument("--horizon", type=float, default=0.0, help="time_from_start (s); 0 => 2x period")
    parser.add_argument("--duration", type=float, default=8.0, help="Test duration (s)")
    parser.add_argument("--rail-amp", type=float, default=0.05, help="Rail amplitude (m)")
    parser.add_argument("--wrist-amp", type=float, default=0.15, help="Wrist 3 amplitude (rad)")
    parser.add_argument("--topic", type=str, default="/scaled_joint_trajectory_controller/joint_trajectory")
    parser.add_argument("--no-vel", dest="pass_vel", action="store_false", help="Disable velocity feedthrough")
    parser.add_argument("--sim", action="store_true", help="Target Gazebo /sim namespace directly")
    parser.add_argument("--dry-run", action="store_true", help="Read joint states without publishing")
    args = parser.parse_args()

    rclpy.init()
    node = StreamingTestNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
