import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation

import numpy as np

from .ekf_algorithm import EKF


class EKFLooseFusionNode(Node):

    def __init__(self):
        super().__init__('ekf_loose_node')

        # Declare Parameters
        # subscriber topic
        self.declare_parameter('lidar_odom_topic', '/lidar/odom')
        self.declare_parameter('camera_odom_topic', '/camera/odom')
        self.declare_parameter('lidar_feat_odom_topic', '/lidar_feat/odom')
        self.declare_parameter('wheel_odom_topic', '/wheel_encoder/odom')

        # publisher topic
        self.declare_parameter('ekf_topic', '/ekf/odom')
        self.declare_parameter('ekf_feat_topic', '/ekf_feat/odom')

        #
        self.declare_parameter('lidar_sig_xy', 0.05)
        self.declare_parameter('lidar_sig_yaw', 2)

        self.declare_parameter('visual_sig_xy', 0.05)
        self.declare_parameter('visual_sig_yaw', np.deg2rad(2))

        self.declare_parameter('sig_v', 0.001)
        self.declare_parameter('sig_omega', 0.0005)

        self.declare_parameter('sync_tolerance', 0.110)
 

        # Get Parameters
        self.lidar_odom_topic = self.get_parameter('lidar_odom_topic').value
        self.camera_odom_topic = self.get_parameter('camera_odom_topic').value
        self.lidar_feat_odom_topic = self.get_parameter('lidar_feat_odom_topic').value
        self.wheel_odom_topic = self.get_parameter('wheel_odom_topic').value

        self.ekf_topic = self.get_parameter('ekf_topic').value
        self.ekf_feat_topic = self.get_parameter('ekf_feat_topic').value

        self.lidar_sig_xy = self.get_parameter('lidar_sig_xy').value
        self.lidar_sig_yaw = self.get_parameter('lidar_sig_yaw').value
        self.lidar_sig_yaw = np.deg2rad(self.lidar_sig_yaw)

        self.visual_sig_xy = self.get_parameter('visual_sig_xy').value
        self.visual_sig_yaw = self.get_parameter('visual_sig_yaw').value
        self.visual_sig_yaw = np.deg2rad(self.visual_sig_yaw)

        self.sig_v = self.get_parameter('sig_v').value
        self.sig_omega = self.get_parameter('sig_omega').value

        self.sync_tolerance = self.get_parameter('sync_tolerance').value

        # Subscribers
        self.lidar_sub = self.create_subscription(
            Odometry,
            self.lidar_odom_topic,
            self.odom_cb,
            50
        )
        self.visual_sub = self.create_subscription(
            Odometry,
            self.camera_odom_topic,
            self.camera_cb,
            50
        )

        self.lidar_feat_sub = self.create_subscription(
            Odometry,
            self.lidar_feat_odom_topic,
            self.odom_feat_cb,
            50
        )

        self.enc_sub = self.create_subscription(
            Odometry,
            self.wheel_odom_topic,
            self.enc_cb,
            50
        )

        # Publisher
        self.ekf_pub = self.create_publisher(
            Odometry,
            self.ekf_topic,
            50
        )

        # CHANGED: separate topic so the two filters don't interleave
        self.ekf_feat_pub = self.create_publisher(
            Odometry,
            self.ekf_feat_topic,
            50
        )

        # EKF
        self.ekf = EKF()
        self.ekf_feat = EKF()

        # LiDAR absolute pose covariance   
        self.R_icp = np.diag([self.lidar_sig_xy**2, self.lidar_sig_xy**2, self.lidar_sig_yaw**2])

        # Vision absolute pose covariance
        self.R_visual = np.diag([
            self.visual_sig_xy**2,
            self.visual_sig_xy**2,
            self.visual_sig_yaw**2
            ])

        # Encoder/IMU input covariance (placeholder)
                 
        self.R_input = np.diag([self.sig_v**2, self.sig_omega**2])

        # Latest measurements
        self.lidar_queue = []

        self.lidar_feat_queue = []

        self.visual_queue = []

        self.enc_odom = None

        # Encoder/IMU measurements
        self.v_enc = None
        self.omega_imu = None

        # CHANGED: previous encoder time as a float (seconds),
        # updated in ONE place only (enc_cb)
        self.prev_enc_time = None
        self.enc_stamp = None



    # --------------------------------------------------
    # ENCODER / IMU CALLBACK
    # --------------------------------------------------

    def enc_cb(self, msg):

        self.enc_odom = msg

        self.v_enc = msg.twist.twist.linear.x
        self.omega_imu = msg.twist.twist.angular.z

        self.enc_stamp = msg.header.stamp

        # CHANGED: dt is computed once here and shared by both filters
        t_cur = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        # First message: just store the time
        if self.prev_enc_time is None:
            self.prev_enc_time = t_cur
            return

        dt = t_cur - self.prev_enc_time

        if dt <= 0.0:
            self.get_logger().warning(
                'Invalid encoder timestamp interval'
            )
            return

        self.prev_enc_time = t_cur

        self.fusion(dt, t_cur)
        self.fusion_feat(dt, t_cur)

    def camera_cb(self, msg):

        t_visual = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        self.visual_queue.append((t_visual, msg))
        # self.visual_feat_queue.append((t_visual, msg))

        self.visual_queue.sort(key=lambda item: item[0])
        # self.visual_feat_queue.sort(key=lambda item: item[0])

        if len(self.visual_queue) > 50:
            self.visual_queue.pop(0)

        # if len(self.visual_feat_queue) > 50:
        #     self.visual_feat_queue.pop(0)

    # --------------------------------------------------
    # LIDAR CALLBACK
    # --------------------------------------------------

    def odom_feat_cb(self, msg):

        t_lidar = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        # Store incoming absolute LiDAR pose with timestamp
        self.lidar_feat_queue.append((t_lidar, msg))

        # Keep queue ordered by timestamp
        self.lidar_feat_queue.sort(key=lambda item: item[0])

        # Limit queue size
        if len(self.lidar_feat_queue) > 50:
            self.lidar_feat_queue.pop(0)

    def odom_cb(self, msg):

        t_lidar = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        # Store incoming absolute LiDAR pose with timestamp
        self.lidar_queue.append((t_lidar, msg))

        # Keep queue ordered by timestamp
        self.lidar_queue.sort(key=lambda item: item[0])

        # Limit queue size
        if len(self.lidar_queue) > 50:
            self.lidar_queue.pop(0)


    # --------------------------------------------------
    # FUSION
    # --------------------------------------------------

    # CHANGED: takes dt and t_cur as arguments
    def fusion(self, dt, t_cur):

        # Encoder/IMU input
        u = np.array([
            self.v_enc,
            self.omega_imu
        ])

        # (dt / t_cur are now computed in enc_cb)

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

        while self.lidar_queue:

            t_lidar, lidar_msg = self.lidar_queue[0]

            self.get_logger().info(f"times_lidar {t_lidar} and times curr {t_cur}")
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

            p = lidar_msg.pose.pose.position
            q = lidar_msg.pose.pose.orientation

            yaw = Rotation.from_quat([
                q.x,
                q.y,
                q.z,
                q.w
            ]).as_euler('xyz')[2]

            # Absolute LiDAR pose measurement
            z_k = np.array([
                p.x,
                p.y,
                yaw
            ])

            # EKF correction
            x, P = self.ekf.update(
                z_k,
                self.R_icp
            )

            

            lidar_updated = True
            break
        visual_updated = False

        while self.visual_queue:

            t_visual, visual_msg = self.visual_queue[0]

            time_difference = t_visual - t_cur

            # Visual measurement is too old
            if time_difference < -self.sync_tolerance:

                self.visual_queue.pop(0)

                self.get_logger().warning(
                    'Discarding unsynchronized visual measurement'
                )

                continue

            # Visual measurement is from the future
            if time_difference > self.sync_tolerance:
                break

            self.visual_queue.pop(0)

            p = visual_msg.pose.pose.position
            q = visual_msg.pose.pose.orientation

            yaw = Rotation.from_quat([
                q.x,
                q.y,
                q.z,
                q.w
            ]).as_euler('xyz')[2]

            z_visual = np.array([
                p.x,
                p.y,
                yaw
            ])

            # Visual EKF correction
            x, P = self.ekf.update(
                z_visual,
                self.R_visual
            )

            visual_updated = True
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
                'Prediction-only update: LiDAR unavailable or unsynchronized'
            )
        self.get_logger().info(f'This is the predicted yaw {x[2]}')

    # CHANGED: takes dt and t_cur as arguments
    def fusion_feat(self, dt, t_cur):

        # Encoder/IMU input
        u = np.array([
            self.v_enc,
            self.omega_imu
        ])

        # (dt / t_cur are now computed in enc_cb)

        # --------------------------------------------------
        # EKF PREDICTION
        # --------------------------------------------------

        x, P = self.ekf_feat.predict(
            u,
            dt,
            self.R_input
        )

        # --------------------------------------------------
        # CHECK LIDAR SYNCHRONIZATION
        # --------------------------------------------------

        lidar_updated = False

        while self.lidar_feat_queue:

            t_lidar, lidar_msg = self.lidar_feat_queue[0]

            self.get_logger().info(f"times_lidar {t_lidar} and times curr {t_cur}")
            time_difference = t_lidar - t_cur

            # LiDAR measurement is too old
            if time_difference < -self.sync_tolerance:

                self.lidar_feat_queue.pop(0)

                self.get_logger().warning(
                    'Discarding unsynchronized LiDAR measurement'
                )

                continue

            # LiDAR measurement is from the future:
            # wait for a later encoder callback
            if time_difference > self.sync_tolerance:
                break

            # Measurement is within synchronization tolerance
            self.lidar_feat_queue.pop(0)

            p = lidar_msg.pose.pose.position
            q = lidar_msg.pose.pose.orientation

            yaw = Rotation.from_quat([
                q.x,
                q.y,
                q.z,
                q.w
            ]).as_euler('xyz')[2]

            # Absolute LiDAR pose measurement
            z_k = np.array([
                p.x,
                p.y,
                yaw
            ])

            # EKF correction
            x, P = self.ekf_feat.update(
                z_k,
                self.R_icp
            )

            

            lidar_updated = True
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

        self.ekf_feat_pub.publish(odom_msg)

        if not lidar_updated:
            self.get_logger().debug(
                'Prediction-only update: LiDAR unavailable or unsynchronized'
            )
        self.get_logger().info(f'This is the predicted yaw {x[2]}')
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

    node = EKFLooseFusionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
