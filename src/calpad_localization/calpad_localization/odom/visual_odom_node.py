import rclpy
from rclpy.node import Node

from std_msgs.msg import String


class VisualOdomNode(Node):
    # Takes in various Sensor Measurements and Computes the R, and T vectors and passes them to an EKF

    def __init__(self):
        super().__init__('visual_odom_node')
        self.publisher_ = self.create_publisher(String, 'topic', 10)
        timer_period = 0.5  
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.i = 0

    def timer_callback(self):
        msg = String()
        msg.data = 'Hello World: %d' % self.i
        self.publisher_.publish(msg)
        self.get_logger().info('Publishing: "%s"' % msg.data)
        self.i += 1


def main(args=None):
    rclpy.init(args=args)

    od_publisher = VisualOdomNode()

    rclpy.spin(od_publisher)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    od_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()