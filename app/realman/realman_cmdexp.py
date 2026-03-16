# Realman 输入测试
from pathlib import Path
from pose_utility import Pose
import fpgrasp._logging
import numpy as np

from realman_init import realman_init

try:
    from voice_recognizer.VoiceRecognizer import VoiceRecognizer
    vr = VoiceRecognizer.from_cfg(Path(__file__).parent.parent.joinpath("voice_recognize.yaml").as_posix())
except:
    vr = None

if __name__ == "__main__":

    fpgrasp._logging.setup_logging()

    robot = realman_init(True)
    put_pose = Pose.from_xyzrxryrz_list([0.30001155, 0.00, 0.25, 3.14098348e+00, 2.19270573e-05, 1.04707553e+00])

    # 当语音模块可用时，通过语音识别获取指令，否则使用默认指令
    if vr is not None:
        user_command = vr.record_recognize()
    else:
        user_command = None
    if user_command is None:
        user_command = "中间的物体"

    # user_command = "黄色的物体"

    robot.single_grasp_and_put(
        put_pose,
        user_command = user_command, # 左边的物体
        target = None
    )
