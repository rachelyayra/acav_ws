
import math

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped

from tf2_ros import TransformBroadcaster


class OdomTFBroadcaster(Node):

    def __init__(self):
        super().__init__('odom_tf_broadcaster')

        self.wheel_raw_topic = self.declare_parameter('wheel_raw_topic', '/sensors/wheel_odom').value
        self.imu_topic = self.declare_parameter('imu_topic', '/sensors/imu').value
        self.wheel_odom_topic = self.declare_parameter('wheel_odom_topic', '/wheel_encoder/odom').value

        # --------------------------------
        # Estimated robot pose
        # --------------------------------

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        self.last_time = None

        # --------------------------------
        # IMU measurements
        # --------------------------------

        self.imu_wz = 0.0
        self.last_imu_time = None

        # --------------------------------
        # TF broadcaster
        # --------------------------------

        self.tf_broadcaster = TransformBroadcaster(self)

        # --------------------------------
        # Subscribers
        # --------------------------------

        self.odom_sub = self.create_subscription(
            Odometry,
            self.wheel_raw_topic,
            self.odom_callback,
            10
        )

        self.imu_sub = self.create_subscription(
            Imu,
            self.imu_topic,
            self.imu_callback,
            10
        )

        # --------------------------------
        # Odometry publisher
        # --------------------------------

        self.odom_pub = self.create_publisher(
            Odometry,
            self.wheel_odom_topic,
            10
        )

        self.get_logger().info(
            'Integrated wheel + IMU odometry node started'
        )

    # ====================================
    # IMU CALLBACK
    # ====================================

    def imu_callback(self, msg):

        self.imu_wz = msg.angular_velocity.z

        self.last_imu_time = rclpy.time.Time.from_msg(
            msg.header.stamp
        )

    # ====================================
    # WHEEL ODOMETRY CALLBACK
    # ====================================

    def odom_callback(self, msg):

        # Read wheel odometry timestamp
        current_time = rclpy.time.Time.from_msg(
            msg.header.stamp
        )

        # First message: initialize timestamp
        if self.last_time is None:
            self.last_time = current_time
            return

        # Calculate elapsed time
        dt = (
            current_time - self.last_time
        ).nanoseconds * 1e-9

        self.last_time = current_time

        # Reject invalid time intervals
        if dt <= 0.0 or dt > 0.5:
            return

        # --------------------------------
        # Check IMU availability and freshness
        # --------------------------------

        if self.last_imu_time is None:
            return

        imu_age = (
            current_time - self.last_imu_time
        ).nanoseconds * 1e-9

        if abs(imu_age) > 0.1:
            self.get_logger().warn(
                'IMU data is stale or not synchronized',
                throttle_duration_sec=2.0
            )
            return

        # --------------------------------
        # Read velocities
        # --------------------------------

        vx = msg.twist.twist.linear.x
        wz = self.imu_wz

        # --------------------------------
        # Integrate planar motion
        # --------------------------------

        # Midpoint integration
        mid_yaw = self.yaw + 0.5 * wz * dt

        self.x += vx * math.cos(mid_yaw) * dt
        self.y += vx * math.sin(mid_yaw) * dt

        self.yaw += wz * dt

        # Normalize yaw to [-pi, pi]
        self.yaw = math.atan2(
            math.sin(self.yaw),
            math.cos(self.yaw)
        )

        # --------------------------------
        # Convert yaw to quaternion
        # --------------------------------

        qz = math.sin(self.yaw / 2.0)
        qw = math.cos(self.yaw / 2.0)

        # --------------------------------
        # Publish integrated odometry
        # --------------------------------

        odom = Odometry()

        odom.header.stamp = msg.header.stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0

        odom.pose.pose.orientation.x = 0.0
        odom.pose.pose.orientation.y = 0.0
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        # Preserve measured linear velocity
        odom.twist.twist.linear.x = vx
        odom.twist.twist.angular.z = wz

        # Preserve incoming covariance as an initial approximation
        odom.pose.covariance = msg.pose.covariance
        odom.twist.covariance = msg.twist.covariance

        self.odom_pub.publish(odom)

        # --------------------------------
        # Publish TF: odom -> base_link
        # --------------------------------

        transform = TransformStamped()

        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = 'odom'
        transform.child_frame_id = 'base_link'

        transform.transform.translation.x = self.x
        transform.transform.translation.y = self.y
        transform.transform.translation.z = 0.0

        transform.transform.rotation.x = 0.0
        transform.transform.rotation.y = 0.0
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw

        self.tf_broadcaster.sendTransform(transform)


# ========================================
# MAIN
# ========================================

def main(args=None):

    rclpy.init(args=args)

    node = OdomTFBroadcaster()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
