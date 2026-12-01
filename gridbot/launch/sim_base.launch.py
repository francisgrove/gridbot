import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    DeclareLaunchArgument,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition

import gridbot.gridbot_helpers as gridbot

pkg_name = "gridbot"
pkg_share = get_package_share_directory(pkg_name)


def load_grid_sdf(graph: str) -> str:
    """
    Returns an SDF model of the graph's grid mesh, scaled by sim_scale from its graph yaml.
    """
    grids_dir = gridbot.share_grids_dir(pkg_share)
    graph_path = gridbot.grid_graph_path(grids_dir, graph)
    mesh_path = os.path.join(gridbot.grid_dir(grids_dir, graph), gridbot.GRID_MESH_FILE)

    for path in (graph_path, mesh_path):
        if not os.path.isfile(path):
            raise RuntimeError(
                f"Grid '{graph}' is missing {path}. "
                f"Generate it with generate_map.launch.py (name:={graph}) and rebuild the package."
            )

    with open(graph_path) as f:
        sim_scale = float(yaml.safe_load(f)["sim_scale"])

    mesh = (
        f"<mesh><uri>{mesh_path}</uri><scale>{sim_scale} {sim_scale} 1</scale></mesh>"
    )

    return f"""<sdf version="1.11">
  <model name="grid">
    <static>true</static>
    <link name="link">
      <pose>0 0 .1 0 0 0</pose>
      <visual name="visual"><geometry>{mesh}</geometry></visual>
      <collision name="collision"><geometry>{mesh}</geometry></collision>
    </link>
  </model>
</sdf>"""


def spawn_setup(context):
    graph = LaunchConfiguration("graph").perform(context)
    spawn_x = LaunchConfiguration("spawn_x").perform(context)
    spawn_y = LaunchConfiguration("spawn_y").perform(context)

    spawn_grid = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-string", load_grid_sdf(graph), "-name", "grid"],
        namespace=pkg_name,
        output="screen",
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic",
            "robot_description",
            "-name",
            "gridbot",
            "-x",
            spawn_x,
            "-y",
            spawn_y,
            "-z",
            "0.15",
            "-R",
            "0.00",
            "-P",
            "0.0",
            "-Y",
            "3.1415",
        ],
        namespace=pkg_name,
        output="screen",
    )

    def on_grid_spawned(event, _context):
        if event.returncode != 0:
            return [
                LogInfo(
                    msg=f"Spawning grid for '{graph}' failed, not spawning the robot."
                )
            ]
        return [spawn_robot]

    return [
        spawn_grid,
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_grid, on_exit=on_grid_spawned)
        ),
    ]


def generate_launch_description():
    robot_xacro = os.path.join(pkg_share, "description", "robot.urdf.xacro")
    robot_description = xacro.process_file(robot_xacro).toxml()

    world_path = os.path.join(pkg_share, "assets/worlds", "world.sdf")

    gui_arg = DeclareLaunchArgument(
        "gui",
        default_value="true",
        description="Launch Gazebo GUI",
    )

    foxglove_arg = DeclareLaunchArgument(
        "foxglove",
        default_value="true",
        description="Launch Foxglove server",
    )

    graph_arg = DeclareLaunchArgument(
        "graph",
        description="Name of the grid in assets/grids, e.g. map_graph_8x8",
    )

    spawn_x_arg = DeclareLaunchArgument(
        "spawn_x", default_value="0.0", description="Robot spawn X position"
    )
    spawn_y_arg = DeclareLaunchArgument(
        "spawn_y", default_value="0.0", description="Robot spawn Y position"
    )

    gazebo_launch_path = os.path.join(
        get_package_share_directory("ros_gz_sim"),
        "launch",
        "gz_sim.launch.py",
    )

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch_path),
        launch_arguments={
            "gz_args": [
                "-r ",
                world_path,
            ]
        }.items(),
        condition=IfCondition(LaunchConfiguration("gui")),
    )

    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch_path),
        launch_arguments={
            "gz_args": [
                "-sr ",
                world_path,
            ]
        }.items(),
        condition=UnlessCondition(LaunchConfiguration("gui")),
    )

    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        namespace=pkg_name,
        parameters=[
            {
                "robot_description": robot_description,
                "use_sim_time": True,
            }
        ],
    )

    joint_state_pub = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        namespace=pkg_name,
        output="screen",
    )

    bridge_config = os.path.join(
        pkg_share,
        "config",
        "ros_gz_bridge_params.yaml",
    )

    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        namespace=pkg_name,
        output="screen",
        parameters=[{"config_file": bridge_config}],
    )

    camera_compressor = Node(
        package="image_transport",
        executable="republish",
        name="camera_compressor",
        parameters=[{"in_transport": "raw", "out_transport": "compressed"}],
        remappings=[
            ("in", f"/{pkg_name}/camera/image_raw"),
            ("out/compressed", f"/{pkg_name}/camera/image_raw/compressed"),
        ],
        output="screen",
    )

    foxglove_pkg_share = get_package_share_directory("foxglove_bridge")
    foxglove_launch_path = os.path.join(
        foxglove_pkg_share,
        "launch",
        "foxglove_bridge_launch.xml",
    )

    foxglove_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(foxglove_launch_path),
        condition=IfCondition(LaunchConfiguration("foxglove")),
    )

    return LaunchDescription(
        [
            gui_arg,
            foxglove_arg,
            graph_arg,
            spawn_x_arg,
            spawn_y_arg,
            gazebo_headless,
            gazebo_gui,
            robot_state_pub,
            joint_state_pub,
            OpaqueFunction(function=spawn_setup),
            ros_gz_bridge,
            camera_compressor,
            foxglove_launch,
        ]
    )
