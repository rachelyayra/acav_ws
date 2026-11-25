import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from rclpy.qos import qos_profile_sensor_data

import numpy as np
import os


class ScanSaver(Node):

    def __init__(self):
        super().__init__('scan_saver')

        self.topic = '/sensors/lidar'
        self.max_scans = 10
        self.scan_count = 0

        self.output_dir = 'scans'
        os.makedirs(self.output_dir, exist_ok=True)

        self.subscription = self.create_subscription(
            PointCloud2,
            self.topic,
            self.callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            f'Listening to {self.topic}, saving {self.max_scans} scans'
        )

    def callback(self, msg):

        cloud = point_cloud2.read_points(
            msg,
            field_names=('x', 'y', 'z'),
            skip_nans=True
        )

        points = np.column_stack([
            cloud['x'],
            cloud['y'],
            cloud['z']
        ]).astype(np.float32)

        filename = os.path.join(
            self.output_dir,
            f'scan_{self.scan_count:03d}.npy'
        )

        np.save(filename, points)

        self.get_logger().info(
            f'Saved {filename}: {points.shape[0]} points'
        )

        self.scan_count += 1

        if self.scan_count >= self.max_scans:
            self.get_logger().info('Finished saving scans')
            self.destroy_node()


def main():
    rclpy.init()
    node = ScanSaver()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()