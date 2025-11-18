'''
候选抓取位姿生成与筛选
'''

import numpy as np

from pose_utility.camera_visualize import CameraVisualize

from typing import Callable, Dict, List, Optional, Tuple
from pose_utility import Pose
from dataclasses import dataclass

from pathlib import Path
from omegaconf import OmegaConf, ListConfig

from fpgrasp.device.robot_interface import ArmDriverBase
from fpgrasp._logging import getLogger

logger = getLogger(__name__)

def joint_space_diff(
    joint_vec1: np.ndarray,
    joint_vec2: np.ndarray
):
    '''
    机械臂在关节空间下两个姿态的关节最小角度差

    Args:
        joint_vec1 (np.ndarray): 姿态 1 的关节角度数组
        joint_vec2 (np.ndarray): 姿态 2 的关节角度数组
    '''
    return np.arctan2(np.sin(joint_vec1 - joint_vec2), np.cos(joint_vec1 - joint_vec2))

def joint_space_distance(
    joint_vec1: np.ndarray,
    joint_vec2: np.ndarray,

    joint_weight: Optional[np.ndarray] = None
):
    '''
    机械臂在关节空间下两个姿态的加权关节距离

    Args:
        joint_vec1 (np.ndarray): 姿态 1 的关节角度数组
        joint_vec2 (np.ndarray): 姿态 2 的关节角度数组
        joint_weight (Optional[np.ndarray]): 关节角度权重, 默认均为 1
    '''
    joint_diff = joint_space_diff(joint_vec1, joint_vec2)
    if joint_weight is not None:
        joint_diff = joint_diff * joint_weight
    return float(np.linalg.norm(joint_diff, ord = 2))

# 机器人位姿惩罚函数, 返回值越大位姿越坏, 为函数 fun(joint_now: np.ndarray, joint_target: np.ndarray, target_pose_base_tcp: Pose): -> float:
RobotConstrainFun = Callable[[np.ndarray, np.ndarray, Pose], float]

def make_box_space_constrain(
    max_z: float = 0.40,
    min_z: float = 0.205,

    max_y: float = 0.250,
    min_y: float = -0.250,

    max_x: float = 0.500,
    min_x: float = 0.200,
) -> Callable[[np.ndarray, np.ndarray, Pose], float]:
    '''
    盒子工作空间约束, 超出约束范围时将强制排除候选位姿
    '''
    def fun(joint_now: np.ndarray, joint_target: np.ndarray, target_pose_base_tcp: Pose):
        x, y, z, _, _, _, _ = target_pose_base_tcp.to_xyzwxyz_list()
        if (x > max_x) or (x < min_x):
            return np.inf
        if (y > max_y) or (y < min_y):
            return np.inf
        if (z > max_z) or (z < min_z):
            return np.inf
        
        return 1

    return fun

@dataclass
class GraspListConfig:
    '''
    规定夹爪坐标系
    - x 轴为法兰盘指向夹爪开口方向
    - y 轴为夹爪张开方向, 初始状态下朝基座看在指向左侧
    - z 轴初始状态下指向机器人基座
    - 坐标系原点为夹爪 x 轴方向最大的有效开口中心
    '''

    # 目标名称
    target_name: str

    # 可选目标夹爪位姿列表 (夹爪行为通过夹爪坐标系描述)
    target_pose_obj_gripper_list: Tuple[Pose.Cfg]

    # 物体基于自身的位的调整 (旧坐标系观测下的新坐标系, 后续的夹爪位姿描述均基于新的物体坐标系)
    adjust_pose_obj_objexp: Optional[Pose.Cfg] = None
    
    # 在夹取位置向外偏置, 默认夹爪刚好包裹整个物体, 可向外偏置使部分物体露在外面
    grasp_out_offset: Optional[float] = None

    def to_grasp_pose_list(
        self,
    ):
        '''
        将位姿列表转化为
        '''
        logger.debug("读取物体 %s 的候选抓取位姿"%(self.target_name))
        if self.adjust_pose_obj_objexp is not None:
            adjust_pose_obj_objexp = Pose.from_cfg(self.adjust_pose_obj_objexp)
        else:
            adjust_pose_obj_objexp = Pose.identity()

        if self.grasp_out_offset is not None:
            adjust_trans_gripper = Pose.from_xyzrxryrz_list([-self.grasp_out_offset, 0, 0, 0, 0, 0])
        else:
            adjust_trans_gripper = Pose.identity()

        target_pose_obj_gripper_list = []

        for target_pose_obj_gripper in self.target_pose_obj_gripper_list:

            target_pose_objexp_gripper = Pose.from_cfg(target_pose_obj_gripper)
            target_pose_obj_gripper = adjust_pose_obj_objexp * target_pose_objexp_gripper
            target_pose_obj_gripper_offset = target_pose_obj_gripper * adjust_trans_gripper

            target_pose_obj_gripper_list.append(target_pose_obj_gripper_offset)
            logger.debug("添加候选抓取位姿 target_pose_obj_gripper_offset: %s"%(target_pose_obj_gripper_offset))

        return target_pose_obj_gripper_list

class GraspSelector:
    def __init__(
        self,
        grasp_list_cfg: str,
    ) -> None:
        self.grasp_dict: Dict[str, List[Pose]] = {}

        yaml_cfg = OmegaConf.load(grasp_list_cfg)
        assert isinstance(yaml_cfg, ListConfig), "可抓取位姿配置的基础类型需要为列表"

        for target_config in yaml_cfg:
            base_cfg = OmegaConf.structured(GraspListConfig)
            mix_cfg = OmegaConf.merge(base_cfg, target_config)
            
            res = OmegaConf.to_object(mix_cfg)
            assert isinstance(res, GraspListConfig), f"格式不正确, 配置加载失败"
            
            self.grasp_dict.update({
                res.target_name: res.to_grasp_pose_list()
            })

    def vis(
        self,
        img: np.ndarray,
        target: str,
        cam: CameraVisualize,
        pose_cam_obj: Pose,

        gripper_width: float = 0.050,
        gripper_depth: float = 0.050,
        gripper_tail: float = 0.050,
    ):
        for i, target_pose_obj_gripper in enumerate(self.grasp_dict[target]):
            img = cam.draw_gripper(
                img, (pose_cam_obj * target_pose_obj_gripper).to_T(), label = str(i),
                gripper_width = gripper_width,
                gripper_depth = gripper_depth,
                gripper_tail = gripper_tail,
            )
        return img

    def find_grasp(
        self,
        target: str,
        arm: ArmDriverBase,
        pose_cam_obj: Pose,

        pose_camera_tcp: Pose,
        pose_tcp_gripper: Pose,

        joint_weight: Optional[np.ndarray] = None,
        # 用户自定义约束, 返回值越大位姿越坏, 为函数 fun(joint_now: np.ndarray, joint_target: np.ndarray, target_pose_base_tcp: Pose): -> float:
        additional_constrain: Optional[Callable[[np.ndarray, np.ndarray, Pose], float]] = None

    ) -> Tuple[Optional[Pose], float]:
        pose_base_tcp = arm.get_pose_tcp()
        cur_joint = arm.get_joints()

        best_pose_base_tcp = None
        best_joint_distance = np.inf

        pose_base_cam = pose_base_tcp * pose_camera_tcp.inv()

        logger.debug("生成目标位姿")
        logger.debug("当前末端位姿 pose_base_tcp: %s"%(pose_base_tcp))
        logger.debug("当前相机位姿 pose_base_cam: %s"%(pose_base_cam))
        logger.debug("相机下物体位姿 pose_cam_obj: %s"%(pose_cam_obj))

        for target_pose_obj_gripper in self.grasp_dict[target]:

            target_pose_cam_gripper = pose_cam_obj * target_pose_obj_gripper
            logger.debug("抓取时相机下的夹爪位姿 target_pose_cam_gripper: %s"%(target_pose_cam_gripper))

            target_pose_base_gripper = pose_base_cam * target_pose_cam_gripper
            logger.debug("抓取时基座下的夹爪位姿 target_pose_base_gripper: %s"%(target_pose_base_gripper))

            target_pose_base_tcp = target_pose_base_gripper * pose_tcp_gripper.inv()
            logger.debug("抓取时基座下的末端位姿 target_pose_base_gripper: %s"%(target_pose_base_gripper))

            ik_joint = arm.inverse_kinematics(target_pose_base_tcp)
            if ik_joint is None:
                continue
            else:
                # joint_distance = float(np.linalg.norm(ik_joint - cur_joint))
                joint_distance = joint_space_distance(ik_joint, cur_joint, joint_weight)
                if additional_constrain is not None:
                    joint_distance = joint_distance * additional_constrain(cur_joint, ik_joint, target_pose_base_tcp)

                logger.debug("目标位姿距离当前关节空间的距离: %.3f"%(joint_distance))
                if joint_distance < best_joint_distance:
                    best_joint_distance = joint_distance
                    best_pose_base_tcp = target_pose_base_tcp

        logger.debug("最佳位姿 %s 关节空间的距离: %.3f"%(best_pose_base_tcp, best_joint_distance))
        return best_pose_base_tcp, best_joint_distance
