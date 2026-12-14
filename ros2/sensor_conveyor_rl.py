#!/usr/bin/env python3
"""
Industrial Dual-Sensor (sensor_start -> sensor_end) Conveyor Tracking & Pick-and-Place
driven by 30 Hz Saf RL (v2 37-D velocity-aware policy, NO Gazebo ground-truth cheating!).

Workflow:
  1. HOVER_START : Move robot to hover above sensor_start zone, then start conveyor belt.
  2. WAIT_START  : Wait for sensor_start (/sensor_start_scan < 0.25m in sim, DIN3 in real).
  3. TRACK_BELT  : Stream 30 Hz dead-reckoned pose + exact belt velocity (/target_vel) so
                   the v2 RL policy matches belt speed and tracks the cube until sensor_end.
  4. GRAB_AT_END : On sensor_end trigger (/sensor_end_scan < 0.25m in sim, DIN4 in real),
                   stop belt (belt ends ~3 cm past sensor_end), descend straight onto cube,
                   activate VGC10 vacuum (/suction/enable), lift, and place into toolkit1..4.

Auto-starts ros_gz_bridge for /sensor_start_scan and /sensor_end_scan in --sim mode.
"""
import argparse
import math
import subprocess
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
import tf2_ros

try:
    from conveyorbelt_msgs.srv import ConveyorBeltControl
except ImportError:
    ConveyorBeltControl = None


VGC10_TCP_OFFSET = np.array([0.185616, 0.202550, 0.000001], dtype=np.float64)
VGC10_TOP_DOWN_QUAT = (0.6830, -0.1830, 0.6830, -0.1830)

# Exact sensor Y coordinates from simrobot_my_robot_cell_macro.xacro
SENSOR_START_Y = -0.2065
SENSOR_END_Y = 0.5115
BELT_CENTER_X = 0.649

REDCUBE_TOP_Z_OFFSET = 0.0075
PLACE_TARGETS = {
    "toolkit1": (0.8397, 0.9942, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit2": (0.8397, 1.2062, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit3": (0.8397, 1.4182, 1.2175 + REDCUBE_TOP_Z_OFFSET),
    "toolkit4": (0.8397, 1.6302, 1.2175 + REDCUBE_TOP_Z_OFFSET),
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


class SensorConveyorRLNode(Node):
    def __init__(self, args):
        super().__init__("sensor_conveyor_rl")
        self.args = args

        # Calibrated Gazebo belt speed (~0.00905 m/s per power unit, measured via start->end sensors)
        self.belt_vel_y = float(args.power) * float(args.vel_scale)
        self.bridge_proc = None

        if args.sim and not args.no_bridge:
            self._start_sensor_bridge()

        self.wrist3_frame = "sim_ur10e_wrist_3_link" if args.sim else "ur10e_wrist_3_link"
        self.pose_pub = self.create_publisher(PoseStamped, "/target_pose", 10)
        self.vel_pub = self.create_publisher(Vector3Stamped, "/target_vel", 10)
        self.suction_pub = self.create_publisher(Bool, "/suction/enable", 10)

        # Fast native ROS 2 client (<2 ms) so conveyor stops INSTANTLY at sensor_end!
        self.conveyor_client = None
        if ConveyorBeltControl is not None:
            self.conveyor_client = self.create_client(ConveyorBeltControl, "/CONVEYORPOWER")

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Sensor trigger flags
        self.start_triggered = False
        self.end_triggered = False
        self.start_trigger_t0 = 0.0

        self.sub_start = self.create_subscription(
            LaserScan, "/sensor_start_scan", self._start_scan_cb, qos_profile_sensor_data
        )
        self.sub_end = self.create_subscription(
            LaserScan, "/sensor_end_scan", self._end_scan_cb, qos_profile_sensor_data
        )

        self.state = "SAFE_APPROACH"
        self.state_t0 = time.monotonic()
        self.last_log = 0.0
        self.place_settled_t0 = None
        self.grasp_y = args.end_grasp_y
        self.conveyor_running = False
        self.end_trigger_t0 = 0.0

        self.timer = self.create_timer(1.0 / 30.0, self._loop)
        self.get_logger().info(
            f"SensorConveyorRL ready | sim={args.sim} | power={args.power} "
            f"(v_belt={self.belt_vel_y:.3f} m/s) | target={args.target} "
            f"| hover_y={args.hover_y:.2f} -> end_grasp_y={args.end_grasp_y:.2f}"
        )

    def _start_sensor_bridge(self):
        cmd = [
            "ros2", "run", "ros_gz_bridge", "parameter_bridge",
            "/sensor_start_scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/sensor_end_scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        ]
        self.get_logger().info("Starting ros_gz_bridge for /sensor_start_scan & /sensor_end_scan...")
        self.bridge_proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def stop_bridge(self):
        if self.bridge_proc is not None:
            self.bridge_proc.terminate()
            self.bridge_proc = None

    def _start_scan_cb(self, msg: LaserScan):
        if self.state != "WAIT_START" or len(msg.ranges) == 0:
            return
        r = msg.ranges[0]
        if not math.isnan(r) and not math.isinf(r) and r < self.args.sensor_thresh:
            self.start_triggered = True
            self.start_trigger_t0 = time.monotonic()
            self.get_logger().info(f"[SENSOR_START] Box detected! range={r:.3f} m -> Tracking belt!")

    def _end_scan_cb(self, msg: LaserScan):
        if self.state != "TRACK_BELT" or len(msg.ranges) == 0:
            return
        r = msg.ranges[0]
        if not math.isnan(r) and not math.isinf(r) and r < self.args.sensor_thresh:
            self.end_triggered = True
            self.get_logger().info(f"[SENSOR_END] Box reached end sensor! range={r:.3f} m -> Grasping!")

    def set_conveyor_power(self, power: float):
        if self.conveyor_client is not None and self.conveyor_client.service_is_ready():
            req = ConveyorBeltControl.Request()
            req.power = float(power)
            self.conveyor_client.call_async(req)
            self.get_logger().info(f"[CONVEYOR] /CONVEYORPOWER power={power:.2f} (native <2ms)")
            return
        srv_name = "/CONVEYORPOWER"
        for name, _ in self.get_service_names_and_types():
            if name.endswith("CONVEYORPOWER"):
                srv_name = name
                break
        cmd = (
            "source /opt/ros/humble/setup.bash && "
            "([ -f ~/colcon_ws/install/setup.bash ] && source ~/colcon_ws/install/setup.bash || true) && "
            f"ros2 service call {srv_name} conveyorbelt_msgs/srv/ConveyorBeltControl "
            f"\"{{power: {power:.2f}}}\""
        )
        self.get_logger().info(f"[CONVEYOR] {srv_name} power={power:.2f}")
        subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def set_vacuum(self, enable: bool, repeat: int = 5):
        for _ in range(repeat):
            self.suction_pub.publish(Bool(data=enable))

    def send_pose(self, xyz, vel=None):
        msg = PoseStamped()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(xyz[0])
        msg.pose.position.y = float(xyz[1])
        msg.pose.position.z = float(xyz[2])
        msg.pose.orientation.w = VGC10_TOP_DOWN_QUAT[0]
        msg.pose.orientation.x = VGC10_TOP_DOWN_QUAT[1]
        msg.pose.orientation.y = VGC10_TOP_DOWN_QUAT[2]
        msg.pose.orientation.z = VGC10_TOP_DOWN_QUAT[3]
        self.pose_pub.publish(msg)

        v_msg = Vector3Stamped()
        v_msg.header.frame_id = "world"
        if vel is not None:
            v_msg.vector.x = float(vel[0])
            v_msg.vector.y = float(vel[1])
            v_msg.vector.z = float(vel[2])
        self.vel_pub.publish(v_msg)

    def get_tcp(self):
        try:
            tf = self.tf_buffer.lookup_transform("world", self.wrist3_frame, Time())
            t, r = tf.transform.translation, tf.transform.rotation
            q = np.array([r.w, r.x, r.y, r.z], dtype=np.float64)
            pos = np.array([t.x, t.y, t.z], dtype=np.float64) + quat_rotate(q, VGC10_TCP_OFFSET)
            return pos, q
        except Exception:
            return None, None

    def _enter(self, new_state: str):
        self.state = new_state
        self.state_t0 = time.monotonic()
        self.get_logger().info(f"=== STATE -> {new_state} ===")

    def _loop(self):
        now = time.monotonic()
        tcp, _ = self.get_tcp()
        if tcp is None:
            return

        bx = self.args.belt_x
        z_safe = 1.30
        z_track = self.args.grasp_z + 0.12  # ~0.994 m: comfortable height above box during entire track
        tx, ty, tz = PLACE_TARGETS[self.args.target]

        if self.state == "SAFE_APPROACH":
            # Move high above conveyor first so arm NEVER hits the belt from home pose!
            self.set_vacuum(False, repeat=1)
            tgt = np.array([bx, self.args.hover_y, z_safe])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.05 or (now - self.state_t0) > 6.0:
                self._enter("HOVER_START")

        elif self.state == "HOVER_START":
            self.set_vacuum(False, repeat=1)
            tgt = np.array([bx, self.args.hover_y, z_track])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.035 or (now - self.state_t0) > 4.0:
                self.start_triggered = False
                self.end_triggered = False
                if not self.conveyor_running:
                    self.set_conveyor_power(self.args.power)
                    self.conveyor_running = True
                self._enter("WAIT_START")

        elif self.state == "WAIT_START":
            tgt = np.array([bx, self.args.hover_y, z_track])
            self.send_pose(tgt)
            if self.start_triggered:
                self._enter("TRACK_BELT")

        elif self.state == "TRACK_BELT":
            # Track moving cube at constant safe height z_track, matching exact belt velocity!
            elapsed = now - self.start_trigger_t0
            y_est = (SENSOR_START_Y - self.args.cube_half_len) + self.belt_vel_y * elapsed
            y_cmd = float(np.clip(y_est, self.args.hover_y, 0.54))
            vel = np.array([0.0, self.belt_vel_y, 0.0]) if y_est >= self.args.hover_y else np.zeros(3)
            self.send_pose([bx, y_cmd, z_track], vel=vel)

            if self.end_triggered:
                # Conveyor keeps running! Descend straight down & grab on the fly!
                self.end_trigger_t0 = now
                self.set_vacuum(True, repeat=5)
                self._enter("GRAB_ON_FLY")

        elif self.state == "GRAB_ON_FLY":
            # Descend from z_track -> grasp_z while still matching v_belt!
            dt_end = now - self.end_trigger_t0
            y_now = float(np.clip(self.args.end_grasp_y + self.belt_vel_y * dt_end, self.args.hover_y, 0.56))
            self.send_pose([bx, y_now, self.args.grasp_z], vel=[0.0, self.belt_vel_y, 0.0])
            self.set_vacuum(True, repeat=1)
            if dt_end >= self.args.grab_time:
                self.grasp_y = y_now
                self._enter("LIFT")

        elif self.state == "LIFT":
            tgt = np.array([bx, self.grasp_y, min(self.args.grasp_z + 0.24, 1.38)])
            self.send_pose(tgt)
            if abs(tgt[2] - tcp[2]) < 0.04 or (now - self.state_t0) > 2.5:
                self._enter("PLACE_APPROACH")

        elif self.state == "PLACE_APPROACH":
            tgt = np.array([tx, ty, min(tz + 0.14, 1.42)])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.035 or (now - self.state_t0) > 6.0:
                self.place_settled_t0 = None
                self._enter("PLACE")

        elif self.state == "PLACE":
            tgt = np.array([tx, ty, tz])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.025:
                if self.place_settled_t0 is None:
                    self.place_settled_t0 = now
            else:
                self.place_settled_t0 = None
            settled = self.place_settled_t0 is not None and (now - self.place_settled_t0) >= 0.35
            if settled or (now - self.state_t0) > 5.0:
                self.set_vacuum(False, repeat=5)
                self._enter("RELEASE")

        elif self.state == "RELEASE":
            if (now - self.state_t0) > 0.6:
                self._enter("RETREAT")

        elif self.state == "RETREAT":
            tgt = np.array([tx, ty, min(tz + 0.14, 1.42)])
            self.send_pose(tgt)
            if float(np.linalg.norm(tgt - tcp)) < 0.04 or (now - self.state_t0) > 3.0:
                self._enter("DONE")
                self.get_logger().info(f"Dual-Sensor RL Pick & Place -> {self.args.target} COMPLETE!")

        if now - self.last_log >= 1.0 and self.state != "DONE":
            self.get_logger().info(f"[{self.state}] tcp={np.round(tcp, 3)}")
            self.last_log = now


def main():
    parser = argparse.ArgumentParser(description="Dual-Sensor (start->end) Conveyor RL Tracking")
    parser.add_argument("--sim", action="store_true", default=True, help="Gazebo simulation mode (default: True)")
    parser.add_argument("--no-bridge", action="store_true", help="Skip launching ros_gz_bridge for sensors")
    parser.add_argument("--power", type=float, default=10.0, help="Conveyor power (10.0 -> 0.10 m/s)")
    parser.add_argument("--target", choices=list(PLACE_TARGETS.keys()), default="toolkit1")
    parser.add_argument("--belt-x", type=float, default=BELT_CENTER_X)
    parser.add_argument("--hover-y", type=float, default=-0.20, help="Initial hover Y right above sensor_start")
    parser.add_argument("--end-grasp-y", type=float, default=0.47, help="Cube center Y when front hits sensor_end")
    parser.add_argument("--grasp-z", type=float, default=0.874, help="VGC10 grasp height (m)")
    parser.add_argument("--grab-time", type=float, default=0.70, help="Seconds to descend & vacuum on the fly at sensor_end")
    parser.add_argument("--vel-scale", type=float, default=0.00905, help="Measured belt m/s per power unit")
    parser.add_argument("--cube-half-len", type=float, default=0.070, help="Half-length of RedCube along Y (m)")
    parser.add_argument("--sensor-thresh", type=float, default=0.25, help="LaserScan trigger distance (m)")
    args = parser.parse_args()

    rclpy.init()
    node = SensorConveyorRLNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_bridge()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
