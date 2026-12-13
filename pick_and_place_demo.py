#!/usr/bin/env python3
"""
Autonomous 7-DoF RL Pick & Place Demo (Gazebo Harmonic) — supports VGC10 Vacuum (default) & 2FG7.

Drives the running rl_controller_node.py via /target_pose and commands:
  - vgc10: /suction/enable (std_msgs/Bool)
  - 2fg7 : /sim/sim_gripper_controller/joint_trajectory (JointTrajectory)
"""
import argparse
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import tf2_ros


TCP_OFFSETS = {
    "vgc10": np.array([0.185616, 0.202550, 0.000001], dtype=np.float64),
    "2fg7":  np.array([0.156492, 0.185430, 0.000002], dtype=np.float64),
}
TOP_DOWN_QUATS = {
    "vgc10": (0.6830, -0.1830, 0.6830, -0.1830),
    "2fg7":  (0.6577, -0.2598, 0.6577, -0.2598),
}


def quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_rotate(q, v):
    qv = np.array([0.0, v[0], v[1], v[2]])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return quat_mul_wxyz(quat_mul_wxyz(q, qv), qc)[1:4]


class PickPlaceDemo(Node):
    def __init__(self, args):
        super().__init__("pick_and_place_demo")
        self.args = args
        self.tcp_offset = TCP_OFFSETS[args.gripper]
        self.top_down_quat = TOP_DOWN_QUATS[args.gripper]
        self.pose_pub = self.create_publisher(PoseStamped, "/target_pose", 10)
        self.suction_pub = self.create_publisher(Bool, "/suction/enable", 10)
        self.grip_pub = self.create_publisher(
            JointTrajectory, "/sim/sim_gripper_controller/joint_trajectory", 10
        )
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

    def get_tcp_pos(self):
        try:
            tf = self.tf_buffer.lookup_transform("world", "sim_ur10e_wrist_3_link", Time())
            t = tf.transform.translation
            r = tf.transform.rotation
            p = np.array([t.x, t.y, t.z])
            q = np.array([r.w, r.x, r.y, r.z])
            return p + quat_rotate(q, self.tcp_offset)
        except Exception:
            return None

    def send_pose(self, xyz, quat_wxyz=None):
        q = quat_wxyz or self.top_down_quat
        msg = PoseStamped()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(xyz[0])
        msg.pose.position.y = float(xyz[1])
        msg.pose.position.z = float(xyz[2])
        msg.pose.orientation.w = float(q[0])
        msg.pose.orientation.x = float(q[1])
        msg.pose.orientation.y = float(q[2])
        msg.pose.orientation.z = float(q[3])
        self.pose_pub.publish(msg)

    def set_gripper(self, grab: bool, duration_s: float = 0.6):
        if self.args.gripper == "vgc10":
            for _ in range(5):
                self.suction_pub.publish(Bool(data=grab))
                time.sleep(0.03)
            return
        pos_m = 0.024 if grab else 0.0
        traj = JointTrajectory()
        traj.joint_names = ["sim_ur10e_gripper_joint"]
        pt = JointTrajectoryPoint()
        pt.positions = [pos_m]
        sec = int(duration_s)
        nsec = int((duration_s - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points = [pt]
        self.grip_pub.publish(traj)

    def move_and_wait(self, label: str, xyz, tol: float = 0.03, timeout: float = 10.0):
        self.get_logger().info(f"--> [{label}] Target: {np.round(xyz, 3)}")
        self.send_pose(xyz)
        t0 = time.monotonic()
        settled_since = None
        while time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            tcp = self.get_tcp_pos()
            if tcp is None:
                continue
            err = float(np.linalg.norm(np.array(xyz) - tcp))
            if err < tol:
                if settled_since is None:
                    settled_since = time.monotonic()
                elif time.monotonic() - settled_since >= 0.6:
                    self.get_logger().info(f"    [{label}] Reached (err={err*100:.1f} cm)")
                    return True
            else:
                settled_since = None
        self.get_logger().warn(f"    [{label}] Timeout (proceeding anyway)")
        return False

    def sleep_spin(self, seconds: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self):
        px, py, pz = self.args.pick_x, self.args.pick_y, self.args.pick_z
        dx, dy, dz = self.args.place_x, self.args.place_y, self.args.place_z

        self.sleep_spin(1.0)

        self.get_logger().info(f"1/7 Releasing {self.args.gripper} gripper...")
        self.set_gripper(False, 0.5)
        self.sleep_spin(0.8)

        self.move_and_wait("2/7 Pre-Grasp", [px, py, pz + 0.16])
        self.move_and_wait("3/7 Grasp", [px, py, pz])

        self.get_logger().info(f"4/7 Activating {self.args.gripper} gripper (GRAB)...")
        self.set_gripper(True, 0.8)
        self.sleep_spin(1.2)

        self.move_and_wait("5/7 Lift", [px, py, min(pz + 0.22, 1.40)], tol=0.04)
        self.move_and_wait("6/7 Move to Place Zone", [dx, dy, min(dz + 0.14, 1.42)], tol=0.04)
        self.move_and_wait("6b/7 Lower to Place", [dx, dy, dz], tol=0.03)

        self.get_logger().info(f"7/7 Releasing {self.args.gripper} gripper...")
        self.set_gripper(False, 0.6)
        self.sleep_spin(1.0)

        self.move_and_wait("Retreat", [dx, dy, min(dz + 0.14, 1.42)], tol=0.04)
        self.get_logger().info("Pick & Place Demo COMPLETE!")


REDCUBE_TOP_Z_OFFSET = 0.0075
PLACE_TARGETS = {
    "toolkit1": (0.8397, 0.9942, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit2": (0.8397, 1.2062, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit3": (0.8397, 1.4182, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit4": (0.8397, 1.6302, 1.2175 + REDCUBE_TOP_Z_OFFSET),
}


def main():
    parser = argparse.ArgumentParser(description="7-DoF RL Pick & Place Demo (VGC10 / 2FG7)")
    parser.add_argument("--gripper", choices=["vgc10", "2fg7"], default="vgc10")
    parser.add_argument("--pick-x", type=float, default=0.649)
    parser.add_argument("--pick-y", type=float, default=0.35)
    parser.add_argument("--pick-z", type=float, default=0.878)
    parser.add_argument("--target", choices=list(PLACE_TARGETS.keys()), default="toolkit1",
                        help="Preset toolkit bin (toolkit1..toolkit4)")
    parser.add_argument("--place-x", type=float, default=None)
    parser.add_argument("--place-y", type=float, default=None)
    parser.add_argument("--place-z", type=float, default=None)
    args = parser.parse_args()

    tx, ty, tz = PLACE_TARGETS[args.target]
    if args.place_x is None:
        args.place_x = tx
    if args.place_y is None:
        args.place_y = ty
    if args.place_z is None:
        args.place_z = tz

    rclpy.init()
    node = PickPlaceDemo(args)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
