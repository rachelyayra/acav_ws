
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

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
        '0', '0', '0',
        '0', '0', '0',
        'map', 'odom'
    ],
    output='screen'
)

    odom_node = Node(
        package='calpad_localization',
        executable='wheel_odom',
        name='wheel_odom',
        output='screen'
    )

    lidar_node = Node(
        package='calpad_localization',
        executable='lidar_odom',
        name='lidar_odom',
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
    ])
