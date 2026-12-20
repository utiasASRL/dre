from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessIO
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    rviz_file = PathJoinSubstitution(
        [FindPackageShare("dre"), "config", "rviz_mapping.rviz"])
    output_path = PathJoinSubstitution(
        [FindPackageShare("dre"), "output"]
    )
    default_map_output_path = PathJoinSubstitution(
        [FindPackageShare("dre"), "output", "boreas-live"]
    )

    dro_node = Node(
        package="dre",
        executable="dro_node",
        name="dro_node",
        output="screen",
        parameters=[
            {"output_path": output_path}
        ],
    )

    raplace_node = Node(
        package="dre",
        executable="raplace_node",
        name="raplace_node",
        output="screen",
    )

    registration_node = Node(
        package="dre",
        executable="registration_node",
        name="registration_node",
        output="screen",
    )

    pogo_node = Node(
        package="dre",
        executable="pogo_node",
        name="pogo_node",
        output="screen",
        parameters=[
            {"config_file": PathJoinSubstitution(
                [FindPackageShare("dre"), "config", "config_pogo.yaml"]),
             "output_path": output_path
             }
        ],
    )

    mapping_node = Node(
        package="dre",
        executable="mapping_node",
        name="mapping_node",
        output="screen",
        parameters=[
            {"config_file": PathJoinSubstitution(
                [FindPackageShare("dre"), "config", "config_mapping.yaml"]),
             "output_path": LaunchConfiguration("map_output_path")
             }
        ],
    )

    map_viz_node = Node(
        package="dre",
        executable="map_viz_node",
        name="map_viz_node",
        output="screen",
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_file]
    )

    static_transform_publisher = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_transform_publisher",
        output="screen",
        arguments=["0", "0", "0", "0", "0", "0", "odom", "map"]
    )

    # Launch rviz once dro_node logs that it's actually ready, rather than a fixed
    # guessed delay: startup time varies a lot (near-instant, or ~30s if torch
    # compile is enabled), and launching rviz too early just means it spams TF
    # warnings until dro_node catches up.
    rviz_launched = []

    def launch_rviz_when_ready(event):
        if rviz_launched or b"DRO ready" not in event.text:
            return None
        rviz_launched.append(True)
        return [rviz_node]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "dds_profile",
                default_value=PathJoinSubstitution([FindPackageShare("dre"), "config", "fastdds_shm.xml"]),
                description="Fast DDS profile of the launched nodes (FASTRTPS_DEFAULT_PROFILES_FILE)",
            ),
            SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", LaunchConfiguration("dds_profile")),
            DeclareLaunchArgument(
                "map_output_path",
                default_value=default_map_output_path,
                description="Directory mapping_node saves voxel_map.bin into",
            ),
            dro_node,
            raplace_node,
            registration_node,
            pogo_node,
            mapping_node,
            map_viz_node,
            static_transform_publisher,
            RegisterEventHandler(
                OnProcessIO(
                    target_action=dro_node,
                    on_stdout=launch_rviz_when_ready,
                    on_stderr=launch_rviz_when_ready,
                )
            ),
        ]
    )
