
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped


class GT_VIZ_Node(Node):
    # GT path visualization node

    def __init__(self):
        super().__init__('gt_viz_node')

        self.path_pub = self.create_publisher(Path, 'gt_path', 10)
        self.od_path_pub = self.create_publisher(Path, 'odom_path', 10)
        self.lidar_path_pub = self.create_publisher(Path, 'lidar_path', 10)
        self.ekf_loose_path_pub = self.create_publisher(Path, 'ekf_loose_path', 10)
        self.ekf_tight_path_pub = self.create_publisher(Path, 'ekf_tight_path', 10)
        self.ekf_feat_path_pub = self.create_publisher(Path, 'ekf_feat_path', 10)
        self.lidar_feat_path_pub = self.create_publisher(Path, 'lidar_feat_path', 10)
        self.vis_path_pub = self.create_publisher(Path, 'vis_path', 10)

        self.path = Path()
        self.path.header.frame_id = 'map'

        self.odom_path = Path()
        self.odom_path.header.frame_id = 'odom'

        self.lidar_path = Path()
        self.lidar_path.header.frame_id = 'odom'

        self.ekf_loose_path = Path()
        self.ekf_loose_path.header.frame_id = 'odom'

        self.ekf_tight_path = Path()
        self.ekf_tight_path.header.frame_id = 'odom'

        self.ekf_feat_path = Path()
        self.ekf_feat_path.header.frame_id = 'odom'

        self.lidar_feat_path = Path()
        self.lidar_feat_path.header.frame_id = 'odom'

        self.vis_path = Path()
        self.vis_path.header.frame_id = 'odom'

        self.gt_sub = self.create_subscription(
            Odometry,
            '/ground_truth/odom',
            self.gt_path_gen,
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            '/wheel_encoder/odom',
            self.odom_path_gen,
            10
        )

        self.lidar_sub = self.create_subscription(
            Odometry,
            '/lidar/odom',
            self.lidar_path_gen,
            10
        )

        self.lidar_feat_sub = self.create_subscription(
            Odometry,
            '/lidar_feat/odom',
            self.lidar_feat_path_gen,
            10
        )

        self.ekf_loose_sub = self.create_subscription(
            Odometry,
            '/ekf/odom',
            self.ekf_loose_path_gen,
            10
        )

        self.ekf_tight_sub = self.create_subscription(
            Odometry,
            '/ekf_tight/odom',
            self.ekf_tight_path_gen,
            10
        )

        self.ekf_feat_sub = self.create_subscription(
            Odometry,
            '/ekf_feat/odom',
            self.ekf_feat_path_gen,
            10
        )

        self.vis_sub = self.create_subscription(
            Odometry,
            '/camera/odom',
            self.vis_path_gen,
            10
        )
    def gt_path_gen(self, msg):

        self.path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'map'
        pose.pose = msg.pose.pose

        self.path.poses.append(pose)
        self.path_pub.publish(self.path)

    def odom_path_gen(self, msg):

        self.odom_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.odom_path.poses.append(pose)
        self.od_path_pub.publish(self.odom_path)

    def lidar_path_gen(self, msg):

        self.lidar_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.lidar_path.poses.append(pose)
        self.lidar_path_pub.publish(self.lidar_path)

    def lidar_feat_path_gen(self, msg):

        self.lidar_feat_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.lidar_feat_path.poses.append(pose)
        self.lidar_feat_path_pub.publish(self.lidar_feat_path)

    def vis_path_gen(self, msg):

        self.vis_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.vis_path.poses.append(pose)
        self.vis_path_pub.publish(self.vis_path)


    def ekf_loose_path_gen(self, msg):

        self.ekf_loose_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.ekf_loose_path.poses.append(pose)
        self.ekf_loose_path_pub.publish(self.ekf_loose_path)

    def ekf_tight_path_gen(self, msg):

        self.ekf_tight_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.ekf_tight_path.poses.append(pose)
        self.ekf_tight_path_pub.publish(self.ekf_tight_path)
        
    def ekf_feat_path_gen(self, msg):

        self.ekf_feat_path.header.stamp = msg.header.stamp

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose = msg.pose.pose

        self.ekf_feat_path.poses.append(pose)
        self.ekf_feat_path_pub.publish(self.ekf_feat_path)

def main(args=None):
    rclpy.init(args=args)

    gt_publisher = GT_VIZ_Node()

    rclpy.spin(gt_publisher)

    gt_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
