from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'calpad_localization'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='dev',
    maintainer_email='rachadjoe@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
entry_points={
        'console_scripts': [
                'lidar_odom = calpad_localization.odom.lidar_odom_node:main',
                'visual_odom = calpad_localization.odom.visual_odom_node:main',
                'gt_viz = calpad_localization.viz.gt_path_viz:main',
                'wheel_odom = calpad_localization.odom.wheel_encoder_odom:main',
                'scan_saver = calpad_localization.utils.scan_saver:main',
                'photo_saver = calpad_localization.utils.photo_saver:main',
                'ekf_loose_backend = calpad_localization.backend.ekf_loose_localization:main',
                'ekf_tight_backend = calpad_localization.backend.ekf_tight_localization:main',
                'lidar_feat_odom = calpad_localization.odom.lidar_feature_odom:main'
        ],
},
)
