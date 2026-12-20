from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


def generate_launch_description() -> LaunchDescription:
    mode_node = Node(
        package="dre",
        executable="mode_node",
        name="mode_node",
        output="screen",
        parameters=[{
            "mode": LaunchConfiguration("mode"),
            "headless": LaunchConfiguration("headless"),
            "save_ba_inputs": LaunchConfiguration("save_ba_inputs"),
        }],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "dds_profile",
                default_value=PathJoinSubstitution([FindPackageShare("dre"), "config", "fastdds_shm.xml"]),
                description="Fast DDS profile of the launched nodes (FASTRTPS_DEFAULT_PROFILES_FILE)",
            ),
            SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", LaunchConfiguration("dds_profile")),
            DeclareLaunchArgument(
                "mode",
                default_value="dro",
                description="Operational mode to start in (see mode_node.py's MODE_TABLE)",
            ),
            DeclareLaunchArgument(
                "headless",
                default_value="false",
                description="If true, skip UI nodes (e.g. rviz) for the chosen mode",
            ),
            DeclareLaunchArgument(
                "save_ba_inputs",
                default_value="false",
                description="If true, DRO also saves the local maps, their poses and cumulative returns used by offline Dr-BA",
            ),
            mode_node,
        ]
    )
