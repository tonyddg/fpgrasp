# Realman 输入测试
from pose_utility import Pose
from fpgrasp._logging import setup_logging, getLogger
import numpy as np

from realman_init import realman_init

if __name__ == "__main__":
    setup_logging()
    logger = getLogger(__name__)

    robot = realman_init(True)
    put_pose = Pose.from_xyzrxryrz_list([0.30001155, 0.00, 0.25, 3.14098348e+00, 2.19270573e-05, 1.04707553e+00])
    robot.single_grasp_and_put(
        put_pose,
        user_command = "最大的物体", # 左边的物体
        target = None
    )
