# 机器人接口类定义

from typing import Any
import numpy as np
from dataclasses import dataclass
from abc import ABC

from pose_utility import Pose
JointVec = np.ndarray        # shape (n,)

class ArmDriverBase(ABC):
    '''
    机械臂基础功能接口
    '''
    def __init__(self) -> None:
        super().__init__()

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def get_joints(self) -> JointVec: ...
    def get_pose_tcp(self, frame: str = "base") -> Pose: ...

    def reset(self) -> None: ...
    def stop(self) -> None: ...

class ArmDriverFollow(ArmDriverBase, ABC):
    '''
    机械臂位置跟随控制接口（用于与 ROS 封装）
    '''
    def __init__(self) -> None:
        super().__init__()
    
    def follow_joints(self, q: JointVec) -> bool: ...
    def follow_linear(self, pose: Pose) -> bool: ...

@dataclass
class ArmSingleCmd():
    cmd_type: str
    cmd_args: dict[str, Any]

class ArmCmdQueue():
    def __init__(
        self
    ) -> None:
        self.cmd_queue: list[ArmSingleCmd] = []

    def add_cmd(self, cmd_type: str, **cmd_args: Any):
        self.cmd_queue.append(ArmSingleCmd(cmd_type, cmd_args))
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
        if len(cmd_queue.cmd_queue) > 1:
            for single_cmd in cmd_queue.cmd_queue[:-1]:
                self._exec_single_cmd(single_cmd, False)

        self._exec_single_cmd(cmd_queue.cmd_queue[-1], True)
    
    def _exec_single_cmd(self, cmd_body: ArmSingleCmd, is_last: bool) -> None: ...    

class GripperDriver(ABC):
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...

    def open(self, speed_ratio: float) -> bool: ...
    def close(self, speed_ratio: float) -> bool: ...
    def get_width(self) -> float: ...

class DepthCamera(ABC):
    # 返回: rgb(H,W,3) uint8, depth(H,W) float32 (m), intrinsics(3x3), stamp
    def capture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]: ...
    def get_extrinsic(self) -> Pose: ...  # 相机相对 TCP 的外参 (eye-in-hand)
