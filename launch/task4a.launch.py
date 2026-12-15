#!/usr/bin/env python3
'''
Task 4A launch file:  ros2 launch sc_task4a task4a.launch.py
Since v10c, 'ros2 run sc_task4a ore_perception_4a' loads the same real-camera values by default, so either
command gives the same result. Which one the evaluated run uses is on the official Task 4A - Submission page.
With no arguments it is set up for the REAL camera (use_sim_time false).
To try it in our Task 1A simulation:           ros2 launch sc_task4a task4a.launch.py use_sim_time:=true
'''

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('sc_task4a')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'ore_perception.yaml')),
        Node(
            package='sc_task4a',
            executable='ore_perception_4a',
            name='ore_perception_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)},
            ],
        ),
    ])
