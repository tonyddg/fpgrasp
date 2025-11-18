from fpinterface_client import FoundationPoseClient
from pose_utility import Pose

from fpgrasp.device.realman_arm import RealmanArmDriver
try:
    from Robotic_Arm.rm_ctypes_wrap import rm_robot_arm_model_e, rm_force_type_e
except :
    print("请安装 realman 部分的可选依赖，如 pip install '.[realman]' 或 uv sync --extra realman")

from fpgrasp.device.realman_gripper import RealmanGripperDriver
from fpgrasp.device.realsense import RealsenseCamera
from fpgrasp.device.vlm_detect import VLMDetect, LABELED_PROMPT, LABELED_USERCMD, DEFAULT_PROMPT
from fpgrasp.fpgrasp.grasp_selector import GraspSelector, make_box_space_constrain
from fpgrasp.fpgrasp.robot import FPRobot

from pathlib import Path
import numpy as np
import os
import dotenv
dotenv.load_dotenv()

def realman_init(
    is_detect_label: bool = True        
):
    '''
    初始化睿尔曼机器人

    Args:
        is_detect_label (bool): 是否启动 VLM 自主识别目标类别功能
    '''
    pose_camera_tcp = Pose.from_T(np.array([
        [-8.7969975e-01, -4.7552746e-01, 1.4057600e-03, 0.07495278],
        [4.7552877e-01, -8.7968920e-01, 4.3928900e-03, 0.06480125],
        [-8.5231000e-04, 4.5329000e-03, 9.9998936e-01, 0.03128437],
        [0, 0, 0, 1]
    ])).inv()
    pose_tcp_gripper = Pose.from_T(np.array([
        [-2.04000e-04, 0.00000e+00, 1.00000e+00, -1.80000e-01],
        [-8.65927e-01, 5.00174e-01, -1.76000e-04, 3.20000e-05],
        [-5.00171e-01, -8.65927e-01, -1.02000e-04, 1.80000e-05],
        [0.00000e+00, 0.00000e+00, 0.00000e+00, 1.00000e+00],
    ])).inv()
    
    if is_detect_label:
        target_detector = VLMDetect(
            api_key = os.environ.get("api_key", "no_api_key"),
            model = os.environ.get("model", "no_model"),
            vl_high_resolution_images = (os.environ.get("vl_high_resolution_images", "True").lower() == "true"),
            prompt = LABELED_PROMPT,
            user_wrap = LABELED_USERCMD
        )
    else:
        target_detector = VLMDetect(
            api_key = os.environ.get("api_key", "no_api_key"),
            model = os.environ.get("model", "no_model"),
            vl_high_resolution_images = (os.environ.get("vl_high_resolution_images", "True").lower() == "true"),
            prompt = DEFAULT_PROMPT
        )

    robot = FPRobot(
        arm = RealmanArmDriver(
            ip = "192.168.1.18",
            port = 8080,
            arm_model = rm_robot_arm_model_e.RM_MODEL_ECO_65_E,
            force_type = rm_force_type_e.RM_MODEL_RM_B_E,
            reset_pose = Pose.from_xyzrxryrz_list([0.3,0.015,0.455,np.pi,0,np.pi / 3]),
            path_r = 0.3
        ),
        gripper = RealmanGripperDriver(
            serial_port = "/dev/ttyACM0",
            baud_rate = 115200,
            timeout = 2,
            open_ratio = 1,
            close_ratio = 0.3
        ),
        depth_cam = RealsenseCamera(
            width = 640,
            height = 480,
            fps = 30
        ),
        foundationpose_client = FoundationPoseClient(
            host = "http://127.0.0.1",
            port = 8000,
        ),
        grasp_selector = GraspSelector(
            Path(__file__).parent.joinpath("realman_grasp_list.yaml").as_posix(),
        ),

        target_detector = target_detector,
        pose_camera_tcp = pose_camera_tcp,
        pose_tcp_gripper = pose_tcp_gripper,

        robot_constrain_fun = make_box_space_constrain(
            max_z = 0.4,
            min_z = 0.205,
            max_y = 0.25,
            min_y = -0.25,
            max_x = 0.5,
            min_x = 0.2
        )
    )

    return robot

