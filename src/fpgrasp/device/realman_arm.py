import time
from typing import Optional

try:
    from Robotic_Arm.rm_robot_interface import RoboticArm, Algo
    from Robotic_Arm.rm_ctypes_wrap import rm_thread_mode_e, rm_robot_arm_model_e, rm_force_type_e, rm_inverse_kinematics_params_t
except :
    print("请安装 realman 部分的可选依赖，如 pip install '.[realman]' 或 uv sync --extra realman")

import numpy as np

from .._logging import getLogger, setup_logging, log_and_raise
from .robot_interface import *

logger = getLogger(__name__)

class RealmanArmDriver(ArmDriverCmdBlock):

    DEFALUT_TOOL: str = "Arm_Tip"

    def __init__(
        self,
        ip: str = "192.168.1.18",
        port: int = 8080,
        arm_model: rm_robot_arm_model_e = rm_robot_arm_model_e.RM_MODEL_ECO_65_E,
        force_type: rm_force_type_e = rm_force_type_e.RM_MODEL_RM_B_E,
        reset_pose: Pose = Pose.from_xyzrxryrz_list([0.3,0.015,0.455,np.pi,0,np.pi / 3]),

        # 轨迹交融系数
        path_r: float = 0.3
    ) -> None:
        '''
        注意: 
        - 如果程序运行时, 网页视教器也在运行, 保证设置工作坐标系为 base, 工具坐标系为 Arm_Tip, 否则可能出现 bug
        '''
        super().__init__()

        self.ip: str = ip
        self.port: int = port
        self.arm_model: rm_robot_arm_model_e = arm_model
        self.force_type: rm_force_type_e = force_type
        self.reset_pose = reset_pose

        self.algo_handle: Optional[Algo] = None
        self.arm: Optional[RoboticArm] = None

        self.path_r = path_r

    ERROR_MESSAGE = {
        1: "Parameter error or Grasp_interface arm state error.",
        -1: "Data transmission failed, communication issue.",
        -2: "Data reception failed, or controller did not respond in time.",
        -3: "Failed to parse return value, incorrect or incomplete data.",
        -4: "End effector check failed, not in joint mode.",
        -5: "Single-threaded timeout, no response within timeout period."
    }
    @classmethod
    def _check_code(
        cls,
        code: int
    ):
        if code == 0:
            return
        message = cls.ERROR_MESSAGE.get(code, "Unknown error")
        RuntimeError(f"机器人客户端错误, 错误码: {code}, 错误信息: {message}")

    @log_and_raise(logger)
    def connect(
        self,
    ) -> None:
        
        if self.arm is not None:
            raise RuntimeError("机器人已连接")

        # 初始化算法实例
        self.algo_handle = Algo(self.arm_model, self.force_type)
        if self.algo_handle is None:
            raise RuntimeError("算法实例启动失败")

        # 创建机器人连接
        self.arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        handle = self.arm.rm_create_robot_arm(self.ip, self.port)
        
        if handle.id == -1:
            self.arm = None
            raise RuntimeError(f"机器人连接失败")

        logger.info(f"机器人启动成功. Connection ID: {handle.id}")
        self.arm.rm_change_work_frame("base")
        self.arm.rm_change_tool_frame(self.DEFALUT_TOOL)

        logger.debug(f"=== 基本状态 ===")
        logger.debug(f"控制器软件信息: {self.arm.rm_get_arm_software_info()[1]}")
        logger.debug(f"机器人当前状态: {self.arm.rm_get_arm_all_state()[1]}")

        logger.debug(f"=== 工具坐标系 ===")
        # 输出的不是位姿矩阵, 而是 base 下的运动变换
        logger.debug(f"机器人可用工具坐标系: {self.arm.rm_get_total_tool_frame()}")
        logger.debug(f"机器人当前工具坐标系: {self.arm.rm_get_current_tool_frame()[1]}")
        logger.debug(f"机器人可用工作坐标系: {self.arm.rm_get_total_work_frame()}")
        logger.debug(f"机器人当前工作坐标系: {self.arm.rm_get_current_work_frame()[1]}")

    def disconnect(self):
        # 删除机械臂连接
        if self.arm:
            self.stop()
            self.arm.rm_delete_robot_arm()
            logger.info("关闭机械臂连接")
            
            self.arm = None

    @log_and_raise(logger)
    def get_joints(self) -> np.ndarray:
        if self.arm is None:
            raise RuntimeError("机械臂未连接")

        code, joints = self.arm.rm_get_joint_degree()
        self._check_code(code)
        return np.asarray(np.deg2rad(joints), dtype = np.float64)

    @log_and_raise(logger)
    def get_pose_tcp(
        self, 
        # tool_frame: str = "Arm_Tip"
    ) -> Pose:
        '''
        获取机械臂当前末端位姿
        '''
        if self.algo_handle is None or self.arm is None:
            raise RuntimeError("机械臂未连接")

        # 正运动学得到的末端位姿中, 观测坐标系为 Arm_Tip, 世界为坐标系为 Base (base)
        pose_base_armtip = Pose.from_xyzwxyz_list(
            self.algo_handle.rm_algo_forward_kinematics(
                # 函数接收关节角度单位为 deg
                np.rad2deg(self.get_joints()).tolist(), 0
            )
        )
        return pose_base_armtip
        # pose_base_tool = self._pose_base_default2pose_base_tool(pose_base_armtip, tool_frame = tool_frame)

        # return pose_base_tool
    
    @log_and_raise(logger)
    def inverse_kinematics(
        self, 
        target_pose_base_tool: Pose, 
        # tool_frame: str = "Arm_Tip"
    ) -> Optional[np.ndarray]:
        if self.algo_handle is None or self.arm is None:
            raise RuntimeError("机械臂未连接")
        # pose_base_armtip = Pose.from_xyzwxyz_list(self.algo_handle.rm_algo_forward_kinematics(self.get_joints().tolist(), 0))
        # target_pose_base_armtip = self._pose_base_default2pose_base_tool(target_pose_base_tool, tool_frame = tool_frame, is_inverse = True)

        success, res = self.algo_handle.rm_algo_inverse_kinematics(
            rm_inverse_kinematics_params_t(
                # 函数接收关节角度单位为 deg
                q_in = np.rad2deg(self.get_joints()).tolist(),
                # q_pose = target_pose_base_armtip.to_xyzwxyz_list(),
                q_pose = target_pose_base_tool.to_xyzwxyz_list(),
                flag = 0
            )
        )

        if success != 0:
            return None
        else:
            return np.asarray(np.deg2rad(res))

    @log_and_raise(logger)
    def stop(self):
        if self.arm is None:
            raise RuntimeError("机械臂未连接")
        code = self.arm.rm_set_arm_stop()
        self._check_code(code)

    @log_and_raise(logger)
    def reset(self, velocity: float = 0.1) -> None:
        if self.arm is None:
            raise RuntimeError("机械臂未连接")
        assert velocity <= 1 and velocity > 0, f"速度比例 {velocity} 超过 (0, 1] 范围"

        self.stop()
        code = self.arm.rm_movej_p(
            self.reset_pose.to_xyzrxryrz_list(),
            v = int(velocity * 100),
            r = 0,
            connect = 0,
            block = 1
        )
        self._check_code(code)

    @log_and_raise(logger)
    def exec_cmd(self, cmd_queue: ArmCmdQueue) -> None:
        start_timer = time.perf_counter()
        super().exec_cmd(cmd_queue)
        logger.info(f"完成规划运动, 用时 {time.perf_counter() - start_timer:.3f}s")

    @log_and_raise(logger)
    def _exec_joint(self, target_joints: Optional[np.ndarray], velocity: float = 0.3, _is_last: bool = False) -> None:
        if self.arm is None:
            raise RuntimeError("机械臂未连接")
        assert target_joints is not None, "命令 joint 缺少目标关节角度 target_joints"
        target_joints = np.rad2deg(target_joints)

        need_connect = 0 if _is_last else 1
        logger.debug(f"关节空间运动到指定关节, 参数 joint = {target_joints.tolist()}, v = {int(velocity * 100)}, r = {int(self.path_r * 100)}, connect = {need_connect}, block = 1")
        self.arm.rm_movej(
            joint = target_joints.tolist(), v = int(velocity * 100), r = int(self.path_r * 100), connect = need_connect, block = 1
        )

    @log_and_raise(logger)
    def _exec_pose(self, target_pose: Optional[Pose], velocity: float = 0.3, _is_last: bool = False) -> None:
        if self.arm is None:
            raise RuntimeError("机械臂未连接")
        assert target_pose is not None, "命令 pose 缺少目标关节位姿 target_pose"
        
        need_connect = 0 if _is_last else 1
        logger.debug(f"关节空间运动到指定姿态, 参数 pose = {target_pose.to_xyzrxryrz_list()}, v = {int(velocity * 100)}, r = {int(self.path_r * 100)}, connect = {need_connect}, block = 1")
        self.arm.rm_movej_p(
            pose = target_pose.to_xyzrxryrz_list(), v = int(velocity * 100), r = int(self.path_r * 100), connect = need_connect, block = 1
        )

    @log_and_raise(logger)
    def _exec_line(self, target_pose: Optional[Pose], velocity: float = 0.3, _is_last: bool = False) -> None:   
        if self.arm is None:
            raise RuntimeError("机械臂未连接")
        assert target_pose is not None, "命令 line 缺少目标关节位姿 target_pose"
        
        need_connect = 0 if _is_last else 1
        logger.debug(f"直线运动到指定姿态, 参数 pose = {target_pose.to_xyzrxryrz_list()}, v = {int(velocity * 100)}, r = {int(self.path_r * 100)}, connect = {need_connect}, block = 1")
        self.arm.rm_movel(
            pose = target_pose.to_xyzrxryrz_list(), v = int(velocity * 100), r = int(self.path_r * 100), connect = need_connect, block = 1
        )

    # # 默认运动设置
    # BASE_MOVE_CNF = {
    #     "block": 0,     # 非阻塞模式
    #     "connect": 1    # 与下一条轨迹连接 
    # }
    # DEFAULT_V = 30
    # DEFAULT_R = 30
    # @log_and_raise(logger)
    # def _exec_single_cmd(self, cmd_body: ArmSingleCmd, is_last: bool) -> None:
    #     if self.arm is None:
    #         raise RuntimeError("机械臂未连接")
        
    #     code = 0
        
    #     cmd_body.cmd_args.update(self.BASE_MOVE_CNF)
    #     if is_last:
    #         cmd_body.cmd_args["connect"] = 0
    #         cmd_body.cmd_args["block"] = 1

    #     # 关节空间运动
    #     # joint: numpy 数组，标角度数组，单位：°度。
    #     # v: 速度比例1~100
    #     # r: 交融半径百分比系数
    #     if cmd_body.cmd_type == "target_joint":

    #         assert isinstance(cmd_body.cmd_args["joint"], np.ndarray), f"参数 joint 应为 Numpy 数组, 而不是 {type(cmd_body.cmd_args['joint'])}"
    #         cmd_body.cmd_args["joint"] = list(cmd_body.cmd_args["joint"].tolist())
            
    #         cmd_body.cmd_args.setdefault("v", self.DEFAULT_V)
    #         cmd_body.cmd_args.setdefault("r", self.DEFAULT_R)
    #         logger.info(f"规划单个轨迹: {cmd_body}")

    #         code = self.arm.rm_movej(
    #             **cmd_body.cmd_args
    #         )

    #     # 关节空间运动到指定姿态（统一转为 Arm_Tip）
    #     # pose: Pose 对象，目标姿态
    #     # tool_frame: 目标姿态的描述工具坐标系
    #     # v: 速度比例1~100
    #     # r: 交融半径百分比系数
    #     elif cmd_body.cmd_type == "target_pose":

    #         assert isinstance(cmd_body.cmd_args["pose"], Pose), f"参数 pose 应为 Pose 对象, 而不是 {type(cmd_body.cmd_args['joint'])}"

    #         if "tool_frame" in cmd_body.cmd_args.keys():
    #             tool_frame = cmd_body.cmd_args["tool_frame"]
    #             if tool_frame != self.DEFALUT_TOOL:
    #                 # 当目标位姿的描述坐标系不为 Arm_Tip 时，转为 Arm_Tip
    #                 cmd_body.cmd_args["pose"] = self._pose_base_default2pose_base_tool(cmd_body.cmd_args["pose"], tool_frame, True)
    #             del cmd_body.cmd_args["tool_frame"]

    #         cmd_body.cmd_args["pose"] = list(cmd_body.cmd_args["pose"].to_xyzrxryrz_list())
    #         cmd_body.cmd_args.setdefault("v", self.DEFAULT_V)
    #         cmd_body.cmd_args.setdefault("r", self.DEFAULT_R)
    #         logger.info(f"规划单个轨迹: {cmd_body}")

    #         code = self.arm.rm_movej_p(
    #             **cmd_body.cmd_args
    #         )

    #     # 直线运动
    #     # pose: Pose 对象，目标姿态
    #     # tool_frame: 目标姿态的描述工具坐标系
    #     # v: 速度比例1~100
    #     # r: 交融半径百分比系数
    #     elif cmd_body.cmd_type == "line":

    #         assert isinstance(cmd_body.cmd_args["pose"], Pose), f"参数 pose 应为 Pose 对象, 而不是 {type(cmd_body.cmd_args['joint'])}"

    #         if "tool_frame" in cmd_body.cmd_args.keys():
    #             tool_frame = cmd_body.cmd_args["tool_frame"]
    #             if tool_frame != self.DEFALUT_TOOL:
    #                 # 当目标位姿的描述坐标系不为 Arm_Tip 时，转为 Arm_Tip
    #                 cmd_body.cmd_args["pose"] = self._pose_base_default2pose_base_tool(cmd_body.cmd_args["pose"], tool_frame, True)
    #             del cmd_body.cmd_args["tool_frame"]

    #         cmd_body.cmd_args["pose"] = list(cmd_body.cmd_args["pose"].to_xyzrxryrz_list())
    #         cmd_body.cmd_args.setdefault("v", self.DEFAULT_V)
    #         cmd_body.cmd_args.setdefault("r", self.DEFAULT_R)
    #         logger.info(f"规划单个轨迹: {cmd_body}")

    #         code = self.arm.rm_movel(
    #             **cmd_body.cmd_args
    #         )

    #     else:
    #         raise RuntimeError("不存在的运动指令")

    #     self._check_code(code)

def example1():
    '''
    轨迹命令队列示例, 模拟一次抓取过程的轨迹点设置
    '''
    rad = RealmanArmDriver()
    rad.connect()
    rad.reset()

    init_pose = rad.get_pose_tcp()
    print(init_pose.to_xyzrxryrz_list())
    # 末端绕 Arm_Tip 坐标系的 z 轴旋转, 模拟夹爪对齐待抓取物体
    rot_pose = Pose.copy(init_pose)
    rot_pose = rot_pose * Pose.from_xyzrxryrz_list([0, 0, 0, 0, np.deg2rad(10), np.deg2rad(30)])
    # 沿世界坐标系快速点动到目标上方
    mid_pose = Pose.copy(rot_pose)
    mid_pose = Pose.from_xyzrxryrz_list([0, -0.05, -0.075, 0, 0, 0]) * mid_pose
    # 沿 Arm_Tip 坐标系向下（+z 方向）缓慢运动接近目标
    end_pose = Pose.copy(mid_pose)
    end_pose = end_pose * Pose.from_xyzrxryrz_list([0, 0, 0.075, 0, 0, 0])

    acq = ArmCmdQueue()
    acq.add_cmd(
        cmd_type = "pose",
        target_pose = rot_pose,
        velocity = 0.3
    )
    acq.add_cmd(
        cmd_type = "line",
        target_pose = mid_pose,
        velocity = 0.3
    )
    acq.add_cmd(
        cmd_type = "line",
        target_pose = end_pose,
        velocity = 0.1
    )
    rad.exec_cmd(acq)

    print(rad.get_joints())
    print(rad.inverse_kinematics(end_pose))

    rad.reset()
    rad.disconnect()

if __name__ == '__main__':
    setup_logging()
    example1()
