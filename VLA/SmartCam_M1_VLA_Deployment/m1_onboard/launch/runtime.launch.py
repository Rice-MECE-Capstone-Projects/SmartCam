from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    config=LaunchConfiguration('config_path');authorization=LaunchConfiguration('authorization')
    actions=[DeclareLaunchArgument('config_path',default_value=PathJoinSubstitution([FindPackageShare('smartcam_m1'),'config','runtime.yaml'])),
        DeclareLaunchArgument('authorization',default_value='')]
    for executable in ('guardian','rf2o_runtime','camera_relay','sensors','gateway','watchdog'):
        node=Node(package='smartcam_m1',executable=executable,output='screen',
                  parameters=[{'config_path':config,'authorization':authorization}] if executable=='watchdog' else [{'config_path':config}])
        actions.extend([node,RegisterEventHandler(OnProcessExit(target_action=node,
            on_exit=[EmitEvent(event=Shutdown(reason=executable+' exited; no automatic motion restart'))]))])
    return LaunchDescription(actions)
