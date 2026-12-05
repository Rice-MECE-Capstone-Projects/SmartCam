# IndoorObjectNav dataset

AutoTeacher uses simulated collision geometry, pose and an inflated occupancy grid. Each admitted frame carries an English target instruction, measured simulated body speed and yaw rate, and the applied teacher action. Source streams preserve RGB, LiDAR, odometry, simulation time and episode termination. Teacher and scoring data use privileged geometry. Policy features use RGB, text and observed motion.

The 4 Hz LeRobot dataset uses a 16-action chunk with masked tail padding. Conversion validates synchronization, decoded frames, finite actions, timing, task and episode boundaries, and partition integrity. The final recovery corpus included 200 train trajectories and 20 validation trajectories, with 9,945 and 977 frames respectively. The four classes are chair, table, sofa and trash bin. Forty held-out tests use ten unseen synthetic layouts.

The repository includes the synthetic geometry and conversion code. Training RGB, teacher action datasets and raw captures are obtained through the authorized project archive or collected again from the documented workflow.
