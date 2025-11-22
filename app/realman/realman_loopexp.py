# Realman 循环测试

from pose_utility import Pose
from fpgrasp._logging import setup_logging, getLogger
import numpy as np

from realman_init import realman_init

if __name__ == "__main__":
    setup_logging()
    logger = getLogger(__name__)

    robot = realman_init(False)
    put_pose = Pose.from_xyzrxryrz_list([0.30001155, 0.00, 0.25, 3.14098348e+00, 2.19270573e-05, 1.04707553e+00])
    robot.loop_grasp_and_put(
        1, put_pose,
        # user_command = "黄色的物体",
        # target = "yellow_middle",
        user_command = "蓝色的物体",
        target = "blue_big",

        max_x = 0.15,
        min_x = -0.05,
        max_y = 0.2,
        min_y = -0.2,
        max_z_rot_distrub = np.deg2rad(60),
        min_z_rot_distrub = np.deg2rad(30),
        seed = 0,
        min_score = 2.5,
    )
