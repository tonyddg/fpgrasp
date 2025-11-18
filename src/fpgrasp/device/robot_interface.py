# 机器人接口类定义

from typing import Any, Literal, Optional, Sequence, Tuple
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod

from pose_utility import Pose

class ArmDriverBase(ABC):
    '''
    机械臂基础功能接口
    '''
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def connect(self) -> None: ...
    @abstractmethod
    def disconnect(self) -> None: ...
    @abstractmethod
    def get_joints(self) -> np.ndarray: 
        '''
        获取当前关节角度

        Returns:
            out (np.ndarray): 记录关节角度的一维数组, 单位 rad
        '''
        ...
    @abstractmethod
    def get_pose_tcp(self) -> Pose: 
        '''
        机械臂正运动学

        Returns:
            out (Pose): 给定工具坐标系下的末端位姿
        '''
        ...
    @abstractmethod
    def inverse_kinematics(self, target_pose_base_tool: Pose) -> Optional[np.ndarray]:
        '''
        机械臂逆运动学
        
        Returns:
            out (Optional[np.ndarray]): 成功时返回关节角度, 单位 rad
        '''
        ...
    @abstractmethod
    def reset(self, velocity: float = 0.1) -> None: ...
    @abstractmethod
    def stop(self) -> None: ...

# class ArmDriverFollow(ArmDriverBase, ABC):
#     '''
#     机械臂位置跟随控制接口（用于与 ROS 封装）
#     '''
#     def __init__(self) -> None:
#         super().__init__()
    
#     def follow_joints(self, q: np.ndarray) -> bool: ...
#     def follow_linear(self, pose: Pose) -> bool: ...

@dataclass
class ArmSingleCmd():
    cmd_type: Literal["joint", "pose", "line"]
    
    target_joints: Optional[np.ndarray] = None
    target_pose: Optional[Pose] = None
    # 速度比例, 最大 1
    velocity: float = 0.3

    _is_last: bool = False

    def __post_init__(self):
        assert self.velocity <= 1 and self.velocity > 0, f"速度比例 {self.velocity} 超过 (0, 1] 范围"

class ArmCmdQueue():
    def __init__(
        self
    ) -> None:
        self.cmd_queue: list[ArmSingleCmd] = []

    def add_cmd(self, cmd_type: Literal["joint", "pose", "line"], **cmd_args: Any):
        '''
        向轨迹队列中添加下一个目标点

        Args:
            cmd_type (Literal["joint", "pose", "line"]): 指令类型
            target_joints (np.ndarray ): 用于 joint 指令, 目标关节角度, 单位 rad
            target_pose (Optional[Pose]): 用于 pose, line 指令, 目标末端位姿
            velocity (float): 速度比例, 最大为 1, 默认为 0.3
        '''
        self.cmd_queue.append(ArmSingleCmd(cmd_type, **cmd_args))
    def __len__(self):
        return len(self.cmd_queue)

class ArmDriverCmdBlock(ArmDriverBase, ABC):
    '''
    机械臂轨迹命令控制接口（用于与已有控制器结合）
    
    阻塞执行轨迹命令
    '''

    # 通过回调函数控制的标志
    def __init__(self) -> None:
        super().__init__()

    def exec_cmd(self, cmd_queue: ArmCmdQueue) -> None:
        '''
        执行命令队列
        '''
        last_idx = len(cmd_queue.cmd_queue) - 1
        for i, single_cmd in enumerate(cmd_queue.cmd_queue):
            if i == last_idx:
                is_last = True
            else:
                is_last = False
            
            if single_cmd.cmd_type == "joint":
                self._exec_joint(single_cmd.target_joints, single_cmd.velocity, is_last)
            elif single_cmd.cmd_type == "pose":
                self._exec_pose(single_cmd.target_pose, single_cmd.velocity, is_last)
            elif single_cmd.cmd_type == "line":
                self._exec_line(single_cmd.target_pose, single_cmd.velocity, is_last)
            else:
                raise RuntimeError(f"未知指令 {single_cmd.cmd_type}")

    @abstractmethod
    def _exec_joint(self, target_joints: Optional[np.ndarray], velocity: float = 0.3, _is_last: bool = False) -> None: raise NotImplementedError()    
    @abstractmethod
    def _exec_pose(self, target_pose: Optional[Pose], velocity: float = 0.3, _is_last: bool = False) -> None: raise NotImplementedError()    
    @abstractmethod
    def _exec_line(self, target_pose: Optional[Pose], velocity: float = 0.3, _is_last: bool = False) -> None: raise NotImplementedError()      

###

class GripperDriver(ABC):
    @abstractmethod
    def connect(self) -> None: ...
    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def open(self, speed_ratio: float) -> bool: ...
    @abstractmethod
    def close(self, speed_ratio: float) -> bool: ...
    @abstractmethod
    def get_width(self) -> float: ...

###

class DepthCamera(ABC):
    @abstractmethod
    def connect(self) -> None: ...
    @abstractmethod
    def disconnect(self) -> None: ...

    # 返回: rgb(H,W,3) uint8, depth(H,W) float32 (m)
    @abstractmethod
    def capture(self) -> Tuple[np.ndarray, np.ndarray]: 
        '''
        捕获深度图片与 RGB 图片

        Returns:
            out (Tuple[np.ndarray, np.ndarray]): 捕获的深度图片与 RGB 图片
            - 深度图具有形状 (H,W), 元素类型为 np.float32, 深度单位为 m
            - RGB 图具有形状 (H,W,3), 元素类型为 np.uint8, 对于 BGR 格式的图片需要在返回前进行转换
        '''
        ...
    @abstractmethod
    def get_intrinsic(self) -> np.ndarray: ...  # 3x3 的相机内参

###

class TargetDetect(ABC):
    @abstractmethod
    def interface(
        self,
        image: np.ndarray,
        target: str
    ) -> Tuple[Optional[Sequence], Optional[str]]:
        '''
        检测目标

        Returns:
            out (Tuple[Optional[Sequence], Optional[str]]): 目标 bbox 与 label: bbox 使用四元组 [min_x, min_y, max_x, max_y] 表示, 如果没有检测到目标返回 None; label 目标标签, 如果没有启用此部分功能, 返回 None
        '''
        ...
