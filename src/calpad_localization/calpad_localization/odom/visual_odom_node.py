import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data          # FIX: camera QoS
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
import numpy as np

from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.time import Time


class VisualOdomNode(Node):
    # Takes in various Sensor Measurements and Computes the R, and T vectors and passes them to an EKF

    def __init__(self):
        super().__init__('visual_odom_node')

        self.image_topic = self.declare_parameter(
            'image_topic', '/sensors/camera_front/image_raw').value
        self.camera_odom_topic = self.declare_parameter(
            'camera_odom_topic', '/camera/odom').value
        camera_k = self.declare_parameter(
            'camera_k', [320.0, 0.0, 320.0,
                         0.0, 320.0, 180.0,
                         0.0, 0.0, 1.0]).value
        self.K = np.array(camera_k, dtype=np.float64).reshape(3, 3)
        self.odom_pub = self.create_publisher(Odometry, self.camera_odom_topic, 10)
        self.prev_scan = None

        self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.K = np.array([[320.0, 0,  320.0],
              [0,  320.0, 180.0],
              [0,  0,  1.0]], dtype=np.float64)

        self.T_global = np.eye(4)

        self.T_base_camera = None                       # FIX: cached extrinsic
        self.T_cam_base = None                          # FIX: its inverse

        self.camera_sub = self.create_subscription(
            Image, self.image_topic, self.camera_callback,
            qos_profile_sensor_data)                    # FIX: was 10


    def camera_callback(self, msg):
        curr_msg = msg
        curr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')

        # FIX: look up the extrinsic once, skip frames until TF is available
        if self.T_base_camera is None:
            self.T_base_camera = self.get_camera_extrinsic()
            if self.T_base_camera is None:
                return
            self.T_cam_base = np.linalg.inv(self.T_base_camera)

        if self.prev_scan is None:
            self.prev_scan = curr
            return

        pts1, pts2 = self.detect_and_match(self.prev_scan, curr)

        # FIX: too few matches -> skip this frame
        if pts1 is None:
            self.prev_scan = curr
            return

        # FIX: not enough parallax (stationary) -> keep old reference frame
        if np.median(np.linalg.norm(pts2 - pts1, axis=1)) < 2.0:
            return

        result = self.recover_pose(pts1, pts2)
        # FIX: pose estimation failed -> skip this frame
        if result is None:
            self.prev_scan = curr
            return
        R, t = result

        T_relative = np.eye(4)
        T_relative[:3, :3] = R.T
        T_relative[:3, 3] = (-R.T @ t).flatten()
        self.T_global = self.T_global @ T_relative

        # FIX: conjugate by the extrinsic (was: T_global @ inv(T_base_camera))
        T_odom_base = self.T_base_camera @ self.T_global @ self.T_cam_base

        self.prev_scan = curr

        self.odom_pub.publish(self.create_odom(
        T_odom_base[:3, :3], T_odom_base[:3, 3], curr_msg.header.stamp))


    def detect_and_match(self, prev, curr):
        keypoints1, des1 = self.sift.detectAndCompute(prev, None)
        keypoints2, des2 = self.sift.detectAndCompute(curr, None)

        # FIX: blank / featureless frames
        if des1 is None or des2 is None or len(keypoints1) < 8 or len(keypoints2) < 8:
            return None, None

        knn = self.bf.knnMatch(des1, des2, k=2)
        # FIX: knnMatch can return fewer than 2 neighbors
        good = [p[0] for p in knn
                if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]

        # FIX: need at least 8 points for the essential matrix
        if len(good) < 8:
            return None, None

        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good])
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good])

        return pts1, pts2

    def recover_pose(self, pts1, pts2):

        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K,
            method=cv2.RANSAC, prob=0.999, threshold=1.0
        )

        # FIX: E can be None or several stacked 3x3 candidates
        if E is None:
            return None
        E = E[:3]

        # recoverPose picks the correct one of the 4 (R, t) solutions via cheirality check
        n_inl, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, self.K, mask=mask)

        # FIX: reject weak estimates (tune this threshold)
        if n_inl < 30:
            return None

        return R, t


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

    def get_camera_extrinsic(self):

        try:
            transform = self.tf_buffer.lookup_transform(
                'base_link',
                'camera_front_optical_frame',
                Time()
            )

            t = transform.transform.translation
            q = transform.transform.rotation

            T_base_camera = np.eye(4)

            T_base_camera[:3, :3] = Rotation.from_quat(
                [q.x, q.y, q.z, q.w]
            ).as_matrix()

            T_base_camera[:3, 3] = [t.x, t.y, t.z]

            return T_base_camera

        except TransformException as ex:
            self.get_logger().warning(f'Could not get camera transform: {ex}')
            return None

def main(args=None):
    rclpy.init(args=args)
    node = VisualOdomNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()