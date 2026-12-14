#!/usr/bin/env python3
"""
v2: Variable-Speed Conveyor Dynamic Intercept & Pick-and-Place (Gazebo Harmonic).

Works directly with our running rl_controller_node.py (30 Hz):
  1. Starts the Gazebo conveyor belt via /CONVEYORPOWER (optionally varying speed!).
  2. Streams live 3D pose of the moving object (e.g. GraspCylinder) directly from
     Gazebo (/world/cem/dynamic_pose/info) and estimates live belt velocity v_obj.
  3. Publishes 30 Hz predictive /target_pose (p_obj + v_obj * lead_time) so the
     7-DoF UR10e + 2m linear rail slides synchronously with the moving belt.
  4. Executes: TRACK (above) -> DESCEND (moving) -> CLOSE 2FG7 (while tracking!)
     -> LIFT -> MOVE TO BIN -> RELEASE.
"""
import argparse
import math
import re
import subprocess
import threading
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, Vector3Stamped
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


class GazeboObjectTracker:
    """Background reader for live object pose from `gz topic -e -t /world/cem/dynamic_pose/info`."""

    def __init__(self, target_name: str, world_name: str = "cem"):
        self.target_name = target_name
        self.world_name = world_name
        self.lock = threading.Lock()
        self.pos = None
        self.vel = np.zeros(3, dtype=np.float64)
        self.last_t = 0.0
        self.running = True
        self.proc = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        cmd = ["gz", "topic", "-e", "-t", f"/world/{self.world_name}/dynamic_pose/info"]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        in_target = False
        in_pos = False
        coords = {}
        for line in self.proc.stdout:
            if not self.running:
                break
            s = line.strip()
            if s.startswith("name:"):
                m = re.search(r'"([^"]+)"', s)
                in_target = (m is not None and m.group(1) == self.target_name)
                in_pos = False
                coords = {}
            elif in_target and s.startswith("position {"):
                in_pos = True
                coords = {}
            elif in_target and in_pos:
                if s.startswith("}"):
                    in_pos = False
                    if "x" in coords and "y" in coords and "z" in coords:
                        now = time.monotonic()
                        new_p = np.array([coords["x"], coords["y"], coords["z"]], dtype=np.float64)
                        with self.lock:
                            if self.pos is not None and (now - self.last_t) >= 0.025:
                                raw_v = (new_p - self.pos) / (now - self.last_t)
                                raw_v = np.clip(raw_v, -0.5, 0.5)
                                self.vel = 0.10 * raw_v + 0.90 * self.vel
                                self.pos = new_p
                                self.last_t = now
                            elif self.pos is None:
                                self.pos = new_p
                                self.last_t = now
                else:
                    for axis in ("x", "y", "z"):
                        if s.startswith(f"{axis}:"):
                            try:
                                coords[axis] = float(s.split(":")[1].strip())
                            except ValueError:
                                pass

    def get_state(self):
        with self.lock:
            if self.pos is None:
                return None, None
            return self.pos.copy(), self.vel.copy()

    def stop(self):
        self.running = False
        if self.proc is not None:
            self.proc.terminate()


class ConveyorInterceptNode(Node):
    def __init__(self, args):
        super().__init__("conveyor_rl_intercept")
        self.args = args
        self.tcp_offset = TCP_OFFSETS[args.gripper]
        self.top_down_quat = TOP_DOWN_QUATS[args.gripper]
        self.pose_pub = self.create_publisher(PoseStamped, "/target_pose", 10)
        self.vel_pub = self.create_publisher(Vector3Stamped, "/target_vel", 10)
        self.suction_pub = self.create_publisher(Bool, "/suction/enable", 10)
        self.grip_pub = self.create_publisher(
            JointTrajectory, "/sim/sim_gripper_controller/joint_trajectory", 10
        )
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tracker = GazeboObjectTracker(args.object_name)

        self.state = "WAIT_OBJ"  # WAIT_OBJ -> TRACK -> DESCEND -> CLOSE -> LIFT -> PLACE -> RELEASE -> DONE
        self.state_t0 = time.monotonic()
        self.last_log = 0.0
        self.last_speed_change = time.monotonic()
        self.grasp_xyz = None

        self.timer = self.create_timer(1.0 / 30.0, self._loop)
        self.get_logger().info(
            f"ConveyorInterceptNode ready | object={args.object_name} | "
            f"power={args.power} | variable_speed={args.variable_speed} | lead={args.lead_time}s"
        )

    def set_conveyor_power(self, power: float):
        # Auto-detect whether the service is /CONVEYORPOWER or /sim/CONVEYORPOWER
        srv_name = "/CONVEYORPOWER"
        for name, _ in self.get_service_names_and_types():
            if name.endswith("CONVEYORPOWER"):
                srv_name = name
                break
        cmd = (
            "source /opt/ros/humble/setup.bash && "
            "for ws in \"${COLCON_WS:-}\" \"$HOME/colcon_ws\" /root/colcon_ws /ros2_ws /ws; do "
            "  [ -f \"$ws/install/setup.bash\" ] && source \"$ws/install/setup.bash\" && break; "
            "done; "
            f"ros2 service call {srv_name} conveyorbelt_msgs/srv/ConveyorBeltControl '{{power: {power:.2f}}}'"
        )
        self.get_logger().info(f"[CONVEYOR] Calling {srv_name} power={power:.2f}")
        subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def set_gripper(self, grab: bool, duration_s: float = 0.5):
        if self.args.gripper == "vgc10":
            for _ in range(5):
                self.suction_pub.publish(Bool(data=grab))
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

    def send_pose(self, xyz, quat_wxyz=None, vel=None):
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

        v_msg = Vector3Stamped()
        v_msg.header.frame_id = "world"
        if vel is not None:
            v_msg.vector.x = float(vel[0])
            v_msg.vector.y = float(vel[1])
            v_msg.vector.z = float(vel[2])
        self.vel_pub.publish(v_msg)

    def get_tcp_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform("world", "sim_ur10e_wrist_3_link", Time())
            t = tf.transform.translation
            r = tf.transform.rotation
            q = np.array([r.w, r.x, r.y, r.z], dtype=np.float64)
            pos = np.array([t.x, t.y, t.z], dtype=np.float64) + quat_rotate(q, self.tcp_offset)
            return pos, q
        except Exception:
            return None, None

    def _enter(self, new_state: str):
        self.state = new_state
        self.state_t0 = time.monotonic()
        self.get_logger().info(f"=== STATE -> {new_state} ===")

    def _loop(self):
        now = time.monotonic()
        obj_pos, obj_vel = self.tracker.get_state()
        tcp, tcp_q = self.get_tcp_pose()

        if self.state == "WAIT_OBJ":
            if obj_pos is not None and tcp is not None:
                self.set_gripper(False, 0.4)
                self.set_conveyor_power(0.0)
                self._enter("READY")
            return

        if obj_pos is None or tcp is None:
            return

        if self.state == "READY":
            ready_tgt = np.array([obj_pos[0], float(np.clip(obj_pos[1], 0.28, 1.70)), obj_pos[2] + 0.16])
            self.send_pose(ready_tgt)
            dot = abs(float(np.dot(tcp_q, np.array(self.top_down_quat))))
            rot_err = 2.0 * math.acos(min(1.0, dot))
            if (float(np.linalg.norm(ready_tgt - tcp)) < 0.05 and rot_err < 0.25) or (now - self.state_t0) > 5.0:
                if self.args.power != 0:
                    self.set_conveyor_power(self.args.power)
                self.last_speed_change = now
                self._enter("TRACK")
            return

        # Optional variable-speed perturbation every 2.5 s while tracking
        if self.args.variable_speed and self.state in ("TRACK", "DESCEND"):
            if now - self.last_speed_change > 2.5:
                new_p = self.args.power * (0.6 if int(now) % 2 == 0 else 1.4)
                self.set_conveyor_power(new_p)
                self.get_logger().info(f"[VAR SPEED] Conveyor power -> {new_p:.2f}")
                self.last_speed_change = now

        # Abort cleanly if object fell off the conveyor belt
        if self.state in ("TRACK", "DESCEND") and obj_pos[2] < 0.70:
            self.get_logger().warn(f"Object fell off conveyor (z={obj_pos[2]:.2f} m)! Stopping belt.")
            self.set_conveyor_power(0.0)
            self._enter("DONE")
            return

        # Predictive intercept target: current pos + velocity * lead_time
        raw_pred = obj_pos + obj_vel * self.args.lead_time
        # Clamp Y inside safe rail reach for robot command
        pred = raw_pred.copy()
        pred[1] = float(np.clip(pred[1], 0.14, 1.80))

        if self.state == "TRACK":
            tgt = np.array([pred[0], pred[1], pred[2] + 0.14])
            self.send_pose(tgt, vel=obj_vel)
            # Measure XY error against ACTUAL (unclamped) object so robot waits until cube enters reach!
            xy_err = float(np.linalg.norm(raw_pred[:2] - tcp[:2]))
            z_err = abs(tgt[2] - tcp[2])
            # Also verify gripper is pointing straight down before descending!
            dot = abs(float(np.dot(tcp_q, np.array(self.top_down_quat))))
            rot_err = 2.0 * math.acos(min(1.0, dot))
            in_zone = obj_pos[1] >= self.args.grasp_min_y
            if in_zone and xy_err < 0.03 and z_err < 0.04 and rot_err < 0.18 and (now - self.state_t0) > 0.5:
                self._enter("DESCEND")

        elif self.state == "DESCEND":
            z_grasp = 0.005 if self.args.gripper == "vgc10" else 0.015
            tgt = np.array([pred[0], pred[1], pred[2] + z_grasp])
            self.send_pose(tgt, vel=obj_vel)
            actual_tgt = np.array([raw_pred[0], raw_pred[1], raw_pred[2] + z_grasp])
            err = float(np.linalg.norm(actual_tgt - tcp))
            if err < 0.025 or (now - self.state_t0) > 3.5:
                self.set_gripper(True, 0.5)
                self._enter("CLOSE")

        elif self.state == "CLOSE":
            # Keep tracking moving belt while gripping & continuously enable suction!
            z_grasp = 0.005 if self.args.gripper == "vgc10" else 0.015
            tgt = np.array([pred[0], pred[1], pred[2] + z_grasp])
            self.send_pose(tgt, vel=obj_vel)
            if self.args.gripper == "vgc10":
                self.suction_pub.publish(Bool(data=True))
            if (now - self.state_t0) > 0.7:
                self.grasp_xyz = tcp.copy()
                self._enter("LIFT")

        elif self.state == "LIFT":
            tgt = np.array([self.grasp_xyz[0], self.grasp_xyz[1], min(self.grasp_xyz[2] + 0.24, 1.40)])
            self.send_pose(tgt)
            if abs(tgt[2] - tcp[2]) < 0.04 or (now - self.state_t0) > 3.0:
                self._enter("PLACE_APPROACH")

        elif self.state == "PLACE_APPROACH":
            z_above = min(self.args.place_z + 0.14, 1.42)
            tgt = np.array([self.args.place_x, self.args.place_y, z_above])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.035 or (now - self.state_t0) > 6.0:
                self.place_settled_t0 = None
                self._enter("PLACE")

        elif self.state == "PLACE":
            tgt = np.array([self.args.place_x, self.args.place_y, self.args.place_z])
            self.send_pose(tgt)
            err = float(np.linalg.norm(tgt - tcp))
            if err < 0.025:
                if self.place_settled_t0 is None:
                    self.place_settled_t0 = now
            else:
                self.place_settled_t0 = None
            settled = self.place_settled_t0 is not None and (now - self.place_settled_t0) >= 0.35
            if settled or (now - self.state_t0) > 5.0:
                self.set_gripper(False, 0.5)
                self._enter("RELEASE")

        elif self.state == "RELEASE":
            if (now - self.state_t0) > 0.6:
                self._enter("RETREAT")

        elif self.state == "RETREAT":
            z_above = min(self.args.place_z + 0.14, 1.42)
            tgt = np.array([self.args.place_x, self.args.place_y, z_above])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.04 or (now - self.state_t0) > 3.0:
                self.set_conveyor_power(0.0)
                self._enter("DONE")
                self.get_logger().info("Dynamic Conveyor Intercept COMPLETE!")

        if now - self.last_log >= 1.0 and self.state != "DONE":
            self.get_logger().info(
                f"[{self.state}] obj={np.round(obj_pos, 3)} | v={np.round(obj_vel, 3)} | tcp={np.round(tcp, 3)}"
            )
            self.last_log = now


REDCUBE_TOP_Z_OFFSET = 0.0075
PLACE_TARGETS = {
    "toolkit1": (0.8397, 0.9942, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit2": (0.8397, 1.2062, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit3": (0.8397, 1.4182, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit4": (0.8397, 1.6302, 1.2175 + REDCUBE_TOP_Z_OFFSET),
}


def main():
    parser = argparse.ArgumentParser(description="v2 Moving Conveyor Dynamic Intercept (VGC10 / 2FG7)")
    parser.add_argument("--gripper", choices=["vgc10", "2fg7"], default="vgc10")
    parser.add_argument("--object-name", type=str, default="RedCube")
    parser.add_argument("--power", type=float, default=3.0, help="Conveyor belt power (0=stationary)")
    parser.add_argument("--variable-speed", action="store_true", help="Vary conveyor speed mid-intercept")
    parser.add_argument("--lead-time", type=float, default=0.18, help="Predictive lead time (s)")
    parser.add_argument("--v2", action="store_true", help="Use pure v2 velocity-aware mode (sets lead-time=0.0)")
    parser.add_argument("--grasp-min-y", type=float, default=0.16,
                        help="Minimum object Y (m) before descending to grasp (e.g. 0.55 to track along belt)")
    parser.add_argument("--target", choices=list(PLACE_TARGETS.keys()), default="toolkit1",
                        help="Preset toolkit bin (toolkit1..toolkit4)")
    parser.add_argument("--place-x", type=float, default=None)
    parser.add_argument("--place-y", type=float, default=None)
    parser.add_argument("--place-z", type=float, default=None)
    args = parser.parse_args()

    if args.v2:
        args.lead_time = 0.0

    tx, ty, tz = PLACE_TARGETS[args.target]
    if args.place_x is None:
        args.place_x = tx
    if args.place_y is None:
        args.place_y = ty
    if args.place_z is None:
        args.place_z = tz

    rclpy.init()
    node = ConveyorInterceptNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.tracker.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
