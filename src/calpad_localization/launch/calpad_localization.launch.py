import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node



def generate_launch_description():

    params_file = os.path.join(
        get_package_share_directory('calpad_localization'),
        'config', 'params.yaml')

    gt_generator = Node(
        package='calpad_localization',
        executable='gt_viz',
        name='gt_path_generator',
        output='screen'
    )

    static_map_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=[
            '--x', '-64.645', '--y', '-24.471', '--z', '0.0013',
            '--roll', '0', '--pitch', '0', '--yaw', '-0.0028',
            '--frame-id', 'map', '--child-frame-id', 'odom',
        ],
        output='screen'
    )

    odom_node = Node(
        package='calpad_localization',
        executable='wheel_odom',
        name='wheel_odom_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )

    lidar_node = Node(
        package='calpad_localization',
        executable='lidar_odom',
        name='lidar_odom_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )
    visual_node = Node(
        package='calpad_localization',
        executable='visual_odom',
        name='visual_odom_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )
    lidar_feat_node = Node(
        package='calpad_localization',
        executable='lidar_feat_odom',
        name='lidar_feat_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )

    ekf_loose_node = Node(
        package='calpad_localization',
        executable='ekf_loose_backend',
        name='ekf_loose_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )

    ekf_tight_node = Node(
        package='calpad_localization',
        executable='ekf_tight_backend',
        name='ekf_tight_node',
        parameters=[params_file, {'use_sim_time': True}],
        output='screen'
    )
    foxglove_bridge = Node(
        package='foxglove_bridge',
        executable='foxglove_bridge',
        name='foxglove_bridge',
        output='screen',
        parameters=[{
            'port': 8765,
            'address': '0.0.0.0',
        }]
    )

    return LaunchDescription([
        gt_generator,
        odom_node,
        static_map_odom,
        foxglove_bridge,
        lidar_node,
        ekf_loose_node,
        # lidar_feat_node,
        # ekf_tight_node
    ])
