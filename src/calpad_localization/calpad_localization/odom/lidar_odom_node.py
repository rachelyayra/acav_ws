
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from .icp_algorithm import ICP_Algorithm
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from sensor_msgs_py import point_cloud2
import numpy as np


class LidarOdomNode(Node):
    # Takes in various Lidar Measurements and Computes the R, and T vectors and passes them to an EKF

    def __init__(self):
        super().__init__('lidar_odom_node')

        self.odom_pub = self.create_publisher(Odometry, 'lidar/odom', 10)

        self.prev_scan = None
        self.curr_scan = None

        self.icp_algo = ICP_Algorithm()

        # Accumulated global transformation
        self.T_global = np.eye(4)

        self.lidar_sub = self.create_subscription(
            PointCloud2,
            '/sensors/lidar',
            self.lidar_callback,
            10
        )

    def lidar_callback(self, msg):

        self.curr_scan = msg

        if self.prev_scan is None:
            self.prev_scan = self.curr_scan
            return

        prev_cloud = point_cloud2.read_points(
            self.prev_scan,
            field_names=('x', 'y', 'z'),
            skip_nans=True
        )

        curr_cloud = point_cloud2.read_points(
            self.curr_scan,
            field_names=('x', 'y', 'z'),
            skip_nans=True
        )

        prev_points = np.column_stack((
            prev_cloud['x'],
            prev_cloud['y'],
            prev_cloud['z']
        )).astype(np.float32)

        curr_points = np.column_stack((
            curr_cloud['x'],
            curr_cloud['y'],
            curr_cloud['z']
        )).astype(np.float32)



        # Run ICP between consecutive scans
        R, t = self.icp_algo.run(prev_points, curr_points)

        # Construct relative transformation
        T_relative = np.eye(4)
        T_relative[:3, :3] = R
        T_relative[:3, 3] = t

        # Accumulate transformation
        self.T_global = self.T_global @ T_relative

        # Extract global rotation and translation
        R_global = self.T_global[:3, :3]
        t_global = self.T_global[:3, 3]

        # Create and publish odometry
        odom_msg = self.create_odom(R_global, t_global)
        self.odom_pub.publish(odom_msg)

        self.prev_scan = self.curr_scan

    def create_odom(self, R, t):

        odom = Odometry()

        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"

        # Translation
        odom.pose.pose.position.x = float(t[0])
        odom.pose.pose.position.y = float(t[1])
        odom.pose.pose.position.z = float(t[2])

        # Rotation matrix to quaternion
        q = Rotation.from_matrix(R).as_quat()

        odom.pose.pose.orientation.x = float(q[0])
        odom.pose.pose.orientation.y = float(q[1])
        odom.pose.pose.orientation.z = float(q[2])
        odom.pose.pose.orientation.w = float(q[3])

        return odom


def main(args=None):
    rclpy.init(args=args)

    od_publisher = LidarOdomNode()

    rclpy.spin(od_publisher)

    od_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
