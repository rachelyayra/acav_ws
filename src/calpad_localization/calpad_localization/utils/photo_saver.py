import os

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class ImageSaver(Node):

    def __init__(self):
        super().__init__('image_saver')

        self.topic = '/sensors/camera_front/image_raw'
        self.max_images = 10
        self.count = 0
        self.done = False

        self.output_dir = 'images'
        os.makedirs(self.output_dir, exist_ok=True)

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            self.topic,
            self.callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            f'Listening to {self.topic}, saving {self.max_images} images'
        )

    def callback(self, msg):
        if self.done:
            return

        try:
            # 'bgr8' is what OpenCV expects for color PNGs
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Conversion failed: {e}')
            return

        filename = os.path.join(self.output_dir, f'image_{self.count:03d}.png')
        cv2.imwrite(filename, cv_image)

        self.get_logger().info(f'Saved {filename} ({msg.width}x{msg.height})')

        self.count += 1
        if self.count >= self.max_images:
            self.get_logger().info('Finished saving images')
            self.done = True
            # Stop spinning cleanly from main()


def main():
    rclpy.init()
    node = ImageSaver()

    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()