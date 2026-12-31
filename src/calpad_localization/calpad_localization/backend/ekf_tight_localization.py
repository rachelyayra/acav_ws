import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation

import numpy as np

from .ekf_tight_algorithm import EKF, voxel_downsample


class EKFTightFusionNode(Node):

    def __init__(self):
        super().__init__('ekf_tight_node')

        # Subscribers
        self.declare_parameter('lidar_sensor_topic', '/sensors/lidar')
        self.declare_parameter('camera_odom_topic', '/camera/odom')
        self.declare_parameter('wheel_odom_topic', '/wheel_encoder/odom')


        # Publisher
        self.declare_parameter('ekf_topic', '/ekf_tight/odom')

        self.declare_parameter('sig_v', 0.001)
        self.declare_parameter('sig_omega', 0.0005)

        self.declare_parameter('sync_tolerance', 0.110)




        # Subscribers
        self.lidar_sensor_topic = self.get_parameter('lidar_sensor_topic').value
        self.camera_odom_topic = self.get_parameter('camera_odom_topic').value
        self.wheel_odom_topic = self.get_parameter('wheel_odom_topic').value

        self.ekf_topic = self.get_parameter('ekf_topic').value

        self.sig_v = self.get_parameter('sig_v').value
        self.sig_omega = self.get_parameter('sig_omega').value

        self.sync_tolerance = self.get_parameter('sync_tolerance').value


        self.lidar_sub = self.create_subscription(
            PointCloud2,
            self.lidar_sensor_topic,
            self.lidar_cb,
            50
        )

        self.enc_sub = self.create_subscription(
            Odometry,
            self.wheel_odom_topic
            self.enc_cb,
            50
        )

        # Publisher
        self.ekf_pub = self.create_publisher(
            Odometry,
            self.ekf_topic,
            50
        )

        # EKF (it keeps the previous scan and the cloned pose internally)
        self.ekf = EKF(plane_ratio=0.15, max_nn_dist=1.0, k=5, min_points=15)

        # Encoder/IMU input covariance (placeholder)
        self.R_input = np.diag([self.sig_v**2, self.sig_omega**2])

        # CHANGED: 3D point settings (the points stay 3D)
        self.min_range = 0.5     # drop points closer than this [m]
        self.max_range = 20.0    # drop far points [m]
        self.voxel = 0.1         # 3D downsampling cell [m]

        # CHANGED: LiDAR -> base_link extrinsics (full 3D).
        # base_link is the planar frame the EKF pose lives in.
        lidar_xyz = np.array([0.0, 0.0, 2.0])
        lidar_rpy = np.array([0.0, 0.0, 0.0])   # roll, pitch, yaw [rad]
        self.R_ext = Rotation.from_euler('xyz', lidar_rpy).as_matrix()
        self.t_ext = lidar_xyz

        # Latest measurements
        self.lidar_queue = []

        self.enc_odom = None

        # Encoder/IMU measurements
        self.v_enc = None
        self.omega_imu = None
        self.enc_stamp = None    # CHANGED: initialised

        # Previous encoder timestamp
        self.prev_enc_stamp = None



    # CHANGED: returns (N,3) float64 points in base_link, filtered + downsampled
    def to_points(self, msg):

        cloud = point_cloud2.read_points(
            msg, field_names=('x', 'y', 'z'), skip_nans=True)

        pts = np.column_stack((
            np.asarray(cloud['x'], dtype=np.float64),
            np.asarray(cloud['y'], dtype=np.float64),
            np.asarray(cloud['z'], dtype=np.float64)
        ))

        # Range filter (in the LiDAR frame)
        rng = np.linalg.norm(pts, axis=1)
        pts = pts[(rng > self.min_range) & (rng < self.max_range)]

        # LiDAR frame -> base_link
        pts = pts @ self.R_ext.T + self.t_ext
        pts = pts[pts[:, 2] > 0.3]

        # One point per voxel
        return voxel_downsample(pts, self.voxel)

    # --------------------------------------------------
    # ENCODER / IMU CALLBACK
    # --------------------------------------------------

    def enc_cb(self, msg):

        self.enc_odom = msg

        self.v_enc = msg.twist.twist.linear.x
        self.omega_imu = msg.twist.twist.angular.z

        self.enc_stamp = msg.header.stamp

        self.fusion()

    # --------------------------------------------------
    # LIDAR CALLBACK
    # --------------------------------------------------

    # CHANGED: renamed from odom_cb; converts the cloud here, not in fusion
    def lidar_cb(self, msg):

        t_lidar = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        pts = self.to_points(msg)

        # Store incoming scan (3D points) with timestamp
        self.lidar_queue.append((t_lidar, pts))

        # Keep queue ordered by timestamp
        self.lidar_queue.sort(key=lambda item: item[0])

        # Limit queue size
        if len(self.lidar_queue) > 50:
            self.lidar_queue.pop(0)

    # --------------------------------------------------
    # FUSION
    # --------------------------------------------------

    def fusion(self):

        # CHANGED: removed "if not(self.prev_scan): return". It blocked the
        # prediction until a scan had been stored, but the scan was only
        # stored after a prediction, so nothing ever ran. The EKF now handles
        # the first scan itself.

        if self.enc_odom is None or self.prev_enc_stamp is None:
            self.prev_enc_stamp = self.enc_stamp
            return

        # Encoder/IMU input
        u = np.array([
            self.v_enc,
            self.omega_imu
        ])

        # Calculate dt using encoder timestamps
        t_prev = (
            self.prev_enc_stamp.sec
            + self.prev_enc_stamp.nanosec * 1e-9
        )

        t_cur = (
            self.enc_stamp.sec
            + self.enc_stamp.nanosec * 1e-9
        )

        dt = t_cur - t_prev

        if dt <= 0.0:
            self.get_logger().warning(
                'Invalid encoder timestamp interval'
            )
            return

        self.prev_enc_stamp = self.enc_stamp

        # --------------------------------------------------
        # EKF PREDICTION
        # --------------------------------------------------

        x, P = self.ekf.predict(
            u,
            dt,
            self.R_input
        )

        # --------------------------------------------------
        # CHECK LIDAR SYNCHRONIZATION
        # --------------------------------------------------

        lidar_updated = False

        self.get_logger().debug(f"Before while loop")

        while self.lidar_queue:
            

            t_lidar, curr_scan = self.lidar_queue[0]

            self.get_logger().debug(f"times_lidar {t_lidar} and times curr {t_cur}")
            time_difference = t_lidar - t_cur

            # LiDAR measurement is too old
            if time_difference < -self.sync_tolerance:

                self.lidar_queue.pop(0)

                self.get_logger().warning(
                    'Discarding unsynchronized LiDAR measurement'
                )

                continue

            # LiDAR measurement is from the future:
            # wait for a later encoder callback
            if time_difference > self.sync_tolerance:
                break

            # Measurement is within synchronization tolerance
            self.lidar_queue.pop(0)

            # CHANGED: the cloud was already converted in lidar_cb, and the
            # EKF keeps the previous scan itself, so only the current scan
            # is passed in.
            x, P = self.ekf.lidar_update(curr_scan)

            lidar_updated = self.ekf.updated
            d = self.ekf.diag
            if d.get('reason') == 'updated':
                self.get_logger().info(
                    f"upd pts={d['points']} planes={d['planes']} inf={d['informative']} "
                    f"rms {d['rms_before']*1000:.1f}->{d['rms_after']*1000:.1f} mm "
                    f"corr {d['corr_pos']*1000:.1f} mm {d['corr_yaw']:.4f} rad"
                )
            else:
                self.get_logger().warning(f"skip: {d}")
            break

        # --------------------------------------------------
        # PUBLISH
        # --------------------------------------------------
        # self.get_logger().info(f"This is the gain {self.ekf.K}")

        # If LiDAR was not synchronized, x and P are the
        # prediction-only estimate.
        odom_msg = self.create_odom(
            x,
            P,
            self.enc_stamp
        )

        self.ekf_pub.publish(odom_msg)

        if not lidar_updated:
            self.get_logger().debug(
                'Prediction-only update: LiDAR unavailable, unsynchronized or skipped'
            )
        # self.get_logger().info(f'This is the predicted yaw {x[2]}')

    # --------------------------------------------------
    # CREATE FUSED ODOMETRY
    # --------------------------------------------------

    def create_odom(self, x, P, stamp):

        odom = Odometry()

        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'

        # Position
        odom.pose.pose.position.x = float(x[0])
        odom.pose.pose.position.y = float(x[1])
        odom.pose.pose.position.z = 0.0

        # Orientation
        q = Rotation.from_euler(
            'z', x[2]
        ).as_quat()

        odom.pose.pose.orientation.x = float(q[0])
        odom.pose.pose.orientation.y = float(q[1])
        odom.pose.pose.orientation.z = float(q[2])
        odom.pose.pose.orientation.w = float(q[3])

        # Velocity corrected for estimated encoder bias
        odom.twist.twist.linear.x = float(
            self.v_enc - x[4]
        )

        # Angular velocity corrected for estimated gyro bias
        odom.twist.twist.angular.z = float(
            self.omega_imu - x[3]
        )

        # ROS pose covariance order:
        # x, y, z, roll, pitch, yaw
        pose_indices = [0, 1, 5]
        state_indices = [0, 1, 2]

        for i, ri in enumerate(pose_indices):
            for j, rj in enumerate(pose_indices):
                odom.pose.covariance[ri * 6 + rj] = float(
                    P[state_indices[i], state_indices[j]]
                )

        # ROS twist covariance
        odom.twist.covariance[0] = float(P[4, 4])
        odom.twist.covariance[35] = float(P[3, 3])

        return odom


def main(args=None):

    rclpy.init(args=args)

    node = EKFTightFusionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()