import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from .gicp_wrapper import GICP_Registration as ICP_Algorithm
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from sensor_msgs_py import point_cloud2
import numpy as np


class LidarOdomNode(Node):
    # Lidar odometry with ICP, seeded by the fused wheel/IMU odom

    def __init__(self):
        super().__init__('lidar_odom_node')

        # declare and get parameters
        self.lidar_topic = self.declare_parameter('lidar_topic', '/sensors/lidar').value
        self.gt_odom_topic = self.declare_parameter('gt_odom_topic', '/ground_truth/odom').value
        self.wheel_odom_topic = self.declare_parameter('wheel_odom_topic', '/wheel_encoder/odom').value
        self.lidar_odom_topic = self.declare_parameter('lidar_odom_topic', '/lidar/odom').value

        self.odom_pub = self.create_publisher(Odometry, self.lidar_odom_topic, 10)

        self.scan_buf = []          # last 3 scans: (stamp, msg)
        self.odom_hist = []         # ground-truth poses (time, 4x4), diagnostics only
        self.enc_hist = []          # fused wheel/IMU poses (time, 4x4), used for the guess

        self.icp_algo = ICP_Algorithm()
        self.T_global = np.eye(4)

        self.lidar_sub = self.create_subscription(
            PointCloud2, self.lidar_topic, self.lidar_callback, 10)
        self.gt_sub = self.create_subscription(
            Odometry, self.gt_odom_topic, self.odom_cb, 50)
        self.enc_sub = self.create_subscription(
            Odometry, self.wheel_odom_topic, self.enc_cb, 50)

    # ---------- helpers ----------
    @staticmethod
    def pose_to_T(p):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(
            [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
        ).as_matrix()
        T[:3, 3] = [p.position.x, p.position.y, p.position.z]
        return T

    @staticmethod
    def stamp_sec(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def odom_cb(self, msg):
        self.odom_hist.append((self.stamp_sec(msg.header.stamp), self.pose_to_T(msg.pose.pose)))
        self.odom_hist = self.odom_hist[-200:]

    def enc_cb(self, msg):
        self.enc_hist.append((self.stamp_sec(msg.header.stamp), self.pose_to_T(msg.pose.pose)))
        self.enc_hist = self.enc_hist[-200:]

    def odom_at(self, t):
        best = min(self.odom_hist, key=lambda x: abs(x[0] - t))
        return best[1], abs(best[0] - t)

    def motion_guess(self, t0, t1):
        # Returns the ICP-direction guess (prev -> curr), the worst stamp gap,
        # and whether both lookups hit the same sample (guess would be identity)
        if len(self.enc_hist) < 2:
            return np.eye(3), np.zeros(3), 9.9, True
        s0 = min(self.enc_hist, key=lambda x: abs(x[0] - t0))
        s1 = min(self.enc_hist, key=lambda x: abs(x[0] - t1))
        gap = max(abs(s0[0] - t0), abs(s1[0] - t1))
        same = s0[0] == s1[0]
        T_guess = np.linalg.inv(np.linalg.inv(s0[1]) @ s1[1])
        return T_guess[:3, :3], T_guess[:3, 3], gap, same

    @staticmethod
    def to_points(msg):
        cloud = point_cloud2.read_points(
            msg, field_names=('x', 'y', 'z'), skip_nans=True)
        return np.column_stack(
            (cloud['x'], cloud['y'], cloud['z'])).astype(np.float32)

    # ---------- main callback ----------
    def lidar_callback(self, msg):
        self.scan_buf.append((self.stamp_sec(msg.header.stamp), msg))
        if len(self.scan_buf) < 3:
            return
        self.scan_buf = self.scan_buf[-3:]

        # Process the OLDER pair: the odom for both of its stamps has arrived by now
        (t_prev, prev_msg), (t_cur, cur_msg) = self.scan_buf[0], self.scan_buf[1]

        prev_points = self.to_points(prev_msg)
        curr_points = self.to_points(cur_msg)

        R_guess, t_guess, enc_gap, same = self.motion_guess(t_prev, t_cur)
        if same:
            self.get_logger().warn('guess is identity: both lookups hit the same encoder sample')

        t0 = time.perf_counter()
        try:
            R, t, rmse, ratio = self.icp_algo.run(
                prev_points, curr_points, init_R=R_guess, init_t=t_guess)
        except Exception as e:
            self.get_logger().warn(f'ICP failed: {e}')
            return
        proc_ms = (time.perf_counter() - t0) * 1000

        # ---- diagnostic: compare guess and ICP with ground-truth motion ----
        if self.odom_hist:
            dt_scan = t_cur - t_prev
            T_prev, g1 = self.odom_at(t_prev)
            T_curr, g2 = self.odom_at(t_cur)
            T_rel_gt = np.linalg.inv(T_prev) @ T_curr
            T_gt_icp = np.linalg.inv(T_rel_gt)          # ICP direction (prev -> curr)

            guess_err = np.linalg.norm(t_guess - T_gt_icp[:3, 3])
            icp_err = np.linalg.norm(t - T_gt_icp[:3, 3])

            self.get_logger().info(
                f'dt={dt_scan:.3f}s gt={np.linalg.norm(T_rel_gt[:3, 3]):.3f} m | '
                f'icp={np.linalg.norm(t):.3f} m | '
                f'guess_err={guess_err:.3f} icp_err={icp_err:.3f} | '
                f'rmse={rmse:.3f} ratio={ratio:.2f} proc={proc_ms:.0f} ms '
                f'gt_gap={max(g1, g2):.3f}s enc_gap={enc_gap:.3f}s'
            )

        # ICP maps prev -> curr; the sensor motion is the inverse
        T_relative = np.eye(4)
        T_relative[:3, :3] = R.T
        T_relative[:3, 3] = -R.T @ t
        self.T_global = self.T_global @ T_relative

        self.odom_pub.publish(self.create_odom(
            self.T_global[:3, :3], self.T_global[:3, 3], cur_msg.header.stamp))

    def create_odom(self, R, t, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"

        odom.pose.pose.position.x = float(t[0])
        odom.pose.pose.position.y = float(t[1])
        odom.pose.pose.position.z = float(t[2])

        q = Rotation.from_matrix(R).as_quat()
        odom.pose.pose.orientation.x = float(q[0])
        odom.pose.pose.orientation.y = float(q[1])
        odom.pose.pose.orientation.z = float(q[2])
        odom.pose.pose.orientation.w = float(q[3])
        return odom


def main(args=None):
    rclpy.init(args=args)
    node = LidarOdomNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()