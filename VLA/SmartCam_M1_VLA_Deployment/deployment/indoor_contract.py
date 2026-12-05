"""Contract for the four canonical IndoorObjectNav commands and physical inputs."""

TASKS = {name: f"Move to the {name}." for name in ("door", "chair", "table", "sofa", "trash bin")}
LIVE = "physical_live"
REPLAY = "gazebo_replay"
STATE_SOURCE = "rf2o_scan_matching"
ODOM_TOPIC = "/odom_rf2o"
RF2O_NODES = frozenset(("/rf2o_laser_odometry", "/rf2o_laser_odometry_node", "/smartcam_m1_rf2o"))
COMMAND_INPUTS = frozenset(("/cmd_vel", "/controller/cmd_vel", "/set_odom", "/set_pose"))
