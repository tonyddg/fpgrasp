'''
机器人接口
'''

from pathlib import Path
from fpgrasp.device.robot_interface import ArmCmdQueue, ArmDriverCmdBlock, GripperDriver, DepthCamera, TargetDetect
from fpgrasp.fpgrasp.grasp_selector import GraspSelector, RobotConstrainFun
from fpgrasp.utility.image_process import bbox_to_mask
from fpgrasp._logging import getLogger, get_log_output_root

from fpinterface_client import FoundationPoseClient
from pose_utility import Pose

from typing import Optional, Tuple, Union
import numpy as np
import time

logger = getLogger(__name__)

class FPRobot:
    def __init__(
        self,
        arm: ArmDriverCmdBlock,
        gripper: GripperDriver,
        depth_cam: DepthCamera,
        target_detector: TargetDetect,
        foundationpose_client: FoundationPoseClient,
        grasp_selector: GraspSelector,

        pose_camera_tcp: Pose,
        pose_tcp_gripper: Pose,

        joint_weight: Optional[np.ndarray] = None,
        robot_constrain_fun: Optional[RobotConstrainFun] = None,
    ):
        self.depth_cam = depth_cam
        self.depth_cam.connect()
        
        self.arm = arm
        self.arm.connect()

        self.gripper = gripper
        self.gripper.connect()

        self.foundationpose_client = foundationpose_client
        self.foundationpose_client.set_cam_k(self.depth_cam.get_intrinsic())

        self.target_detector = target_detector
        self.grasp_selector = grasp_selector

        self.pose_camera_tcp = pose_camera_tcp
        self.pose_tcp_gripper = pose_tcp_gripper

        self.joint_weight = joint_weight
        self.robot_constrain_fun = robot_constrain_fun

    def debug_vis(
        self,
        save_path: Union[Path, str],

        rgb: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_label: Optional[str] = None,

        pose_cam_obj: Optional[Pose] = None,
        target_pose_base_tcp: Optional[Pose] = None
    ):
        '''
        绘制调试用的图片
        '''
        from pose_utility.camera_visualize import CameraVisualize
        from matplotlib import pyplot as plt

        fig, axes = plt.subplot_mosaic([[0, 1], [2, 3]])

        cam_vis = CameraVisualize(self.depth_cam.get_intrinsic())

        if mask is not None and target_label is not None:
            rgb_depth = rgb.copy()
            norm_depth = (np.asarray(depth, dtype = np.float64) - np.min(depth)) / (np.max(depth) + np.min(depth))
            norm_depth = np.reshape(norm_depth, shape = (depth.shape[0], depth.shape[1], 1))
            rgb_depth = np.asarray(rgb_depth * norm_depth, dtype = np.uint8)
            axes[0].imshow(rgb_depth)
            axes[0].set_title("RGB Depth Mix")

            rgb_mask = rgb.copy()
            rgb_mask[mask == 0] = 0
            axes[1].imshow(rgb_mask)
            axes[1].set_title(f"Target Detect: {target_label}")

        else:
            axes[0].imshow(rgb)
            axes[0].set_title("RGB")

            axes[1].imshow(depth)
            axes[1].set_title("Depth")

        if pose_cam_obj is not None:
            axis_rgb = rgb.copy()
            axis_rgb = cam_vis.draw_xyz_axis(axis_rgb, ob_in_cam=pose_cam_obj.to_T())

            axes[2].imshow(axis_rgb)
            axes[2].set_title(f"Target Pose")

        if target_pose_base_tcp is not None:
            grasp_rgb = rgb.copy()
            grasp_rgb = cam_vis.draw_gripper(grasp_rgb, target_pose_base_tcp.to_T())
            
            axes[3].imshow(grasp_rgb)
            axes[3].set_title(f"Target Grasp")

        elif target_label is not None and pose_cam_obj is not None:
            grasp_rgb = rgb.copy()
            grasp_rgb = self.grasp_selector.vis(grasp_rgb, target_label, cam_vis, pose_cam_obj)
            
            axes[3].imshow(grasp_rgb)
            axes[3].set_title(f"All Grasp")

        fig.set_layout_engine("compressed")
        fig.savefig(save_path)
        plt.close(fig)

    def try_grasp(
        self, 
        user_command: str,
        target_label: Optional[str], # 对应 FP 与 GS 的目标库, 提供时将由 vlm 识别
        out_debug_info: Optional[dict] = None,
        out_debug_figure_path: Optional[Union[Path, str]] = None,

    ) -> Tuple[Optional[Pose], float]:

        timer_start = 0

        timer_start = time.perf_counter()
        depth, rgb = self.depth_cam.capture()
        capture_time = time.perf_counter() - timer_start
        logger.info(f"完成深度图采集, 用时 {capture_time:.3f}s")

        timer_start = time.perf_counter()
        target_bbox, target_label_vlm = self.target_detector.interface(rgb, user_command)
        detect_time = time.perf_counter() - timer_start
        logger.info(f"完成目标检测, 用时 {detect_time:.3f}s")

        if target_label is None and target_label_vlm is not None:
            target_label = target_label_vlm

        assert target_label is not None, RuntimeError("没有提供目标标签 (参数 target_label) 或 VLM 没有给出目标标签")
        logger.info(f"检测目标使用标签 {target_label}")

        if target_bbox is None:
            logger.warning("没有检测到目标")
            if out_debug_figure_path is not None:
                self.debug_vis(out_debug_figure_path, rgb, depth)
            return None, 0

        timer_start = time.perf_counter()
        mask = bbox_to_mask(rgb.shape, target_bbox)
        pose_cam_obj = Pose.from_T(self.foundationpose_client.infer(
            target_label,
            rgb, depth, mask, is_bbox_pose = False
        ))
        fpinfer_time = time.perf_counter() - timer_start
        logger.info(f"完成位姿估计, 用时 {fpinfer_time:.3f}s")

        if out_debug_info is not None:
            out_debug_info["capture"] = capture_time
            out_debug_info["detect"] = detect_time
            out_debug_info["fpinfer"] = fpinfer_time

        target_pose_base_tcp, best_joint_distance = self.grasp_selector.find_grasp(
            target_label,
            self.arm, pose_cam_obj, self.pose_camera_tcp, self.pose_tcp_gripper,
            
            joint_weight = self.joint_weight,
            additional_constrain = self.robot_constrain_fun
        )

        if target_pose_base_tcp is None:
            logger.warning("没有合适的抓取位姿")
            if out_debug_figure_path is not None:
                self.debug_vis(out_debug_figure_path, rgb, depth, mask, target_label, pose_cam_obj)
            return None, 0
        
        if out_debug_figure_path is not None:
            self.debug_vis(out_debug_figure_path, rgb, depth, mask, target_label, pose_cam_obj, target_pose_base_tcp)
        logger.info(f"选择抓取位姿 {str(target_pose_base_tcp)}")
        return target_pose_base_tcp, best_joint_distance
    
    def act_grasp(
        self,
        target_pose_base_tcp: Pose,

        prepare_distance: float = 0.1,
        prepare_state_velocity: float = 0.3,
        grasp_velocity: float = 0.1,

        is_back_to_prepare: bool = True
    ):
        '''
        执行机器人抓取动作

        Args:
            target_pose_base_tcp (Pose): 目标抓取位姿
            prepare_distance (float): 抓取准备位置到目标的距离
            prepare_state_velocity (float): 运动到抓取准备位置的速度
            grasp_velocity (float): 执行抓取动作的速度
            is_back_to_prepare (bool): 完成抓取后是否回到准备位置
        '''
        mid_pose = target_pose_base_tcp * Pose.from_xyzrxryrz_list([0, 0, -prepare_distance, 0, 0, 0])
        acq = ArmCmdQueue()
        acq.add_cmd(
            cmd_type = "line",
            target_pose = mid_pose,
            velocity = prepare_state_velocity
        )
        acq.add_cmd(
            cmd_type = "line",
            target_pose = target_pose_base_tcp,
            velocity = grasp_velocity
        )

        self.gripper.open(0.5)
        self.arm.exec_cmd(acq)
        self.gripper.close(0.2)

        if is_back_to_prepare:
            acq = ArmCmdQueue()
            acq.add_cmd(
                cmd_type = "line",
                target_pose = mid_pose,
                velocity = grasp_velocity
            )
            self.arm.exec_cmd(acq)
        

        logger.info(f"完成抓取")

    def act_put(
        self,
        target_pose_base_tcp: Pose,

        prepare_distance: float = 0.1,
        prepare_state_velocity: float = 0.3,
        put_velocity: float = 0.1,
        is_back_to_prepare: bool = True
    ):
        '''
        执行机器人放置动作

        Args:
            target_pose_base_tcp (Pose): 目标放置位姿
            prepare_distance (float): 放置准备位置到目标的距离
            prepare_state_velocity (float): 运动到放置准备位置的速度
            put_velocity (float): 执行放置动作的速度
            is_back_to_prepare (bool): 完成放置后是否回到准备位置
        '''
        mid_pose = target_pose_base_tcp * Pose.from_xyzrxryrz_list([0, 0, -prepare_distance, 0, 0, 0])
        acq = ArmCmdQueue()
        acq.add_cmd(
            cmd_type = "line",
            target_pose = mid_pose,
            velocity = prepare_state_velocity
        )
        acq.add_cmd(
            cmd_type = "line",
            target_pose = target_pose_base_tcp,
            velocity = put_velocity
        )
        self.gripper.close(0.2)
        self.arm.exec_cmd(acq)
        self.gripper.open(0.5)

        if is_back_to_prepare:
            acq = ArmCmdQueue()
            acq.add_cmd(
                cmd_type = "line",
                target_pose = mid_pose,
                velocity = put_velocity
            )
            self.arm.exec_cmd(acq)
        
        logger.info(f"完成放置")

    def single_grasp_and_put(
        self,
        put_pose_base_center: Pose,

        min_score: float = 2.5,
        user_command: str = "蓝色的物体",
        target: Optional[str] = "blue_big",

        # __AUTO_BY_LOG__ 表示调用 setup_logging() 后，默认将调试图片输出到 log 目录下
        out_debug_figure_path: Optional[Union[Path, str]] = "__AUTO_BY_LOG__",
    ):

        if out_debug_figure_path == "__AUTO_BY_LOG__":
            out_debug_figure_path = get_log_output_root()
            if out_debug_figure_path is not None:
                out_debug_figure_path = out_debug_figure_path.joinpath("debug.png")
        print(out_debug_figure_path)

        logger.info(f"开始测试")
        self.arm.reset(0.2)

        target_pose_base_tcp, score = self.try_grasp(
            user_command,
            target,
            out_debug_figure_path = out_debug_figure_path
        )

        if target_pose_base_tcp is None:
            logger.warning("没有合适的抓取位姿或没有检测到目标")
            return
        if score > min_score:
            logger.warning(f"最佳抓取位姿的分数 {score:.2f} 大于 {min_score:.2f} 放弃抓取")
            return

        self.act_grasp(
            target_pose_base_tcp
        )
        self.arm.reset(0.2)

        put_pose = put_pose_base_center
        self.act_put(
            put_pose
        )
        self.arm.reset(0.2)
        self.gripper.open(0.3)

    def loop_grasp_and_put(
        self,
        max_exp_times: int,
        put_pose_base_center: Pose,

        max_x: float = 0.15,
        min_x: float = -0.05,
        max_y: float = 0.2,
        min_y: float = -0.2,
        max_z_rot_distrub: float = np.deg2rad(60),
        min_z_rot_distrub: float = np.deg2rad(30),

        seed: int = 0,
        min_score: float = 2.5,
        user_command: str = "蓝色的物体",
        target: Optional[str] = "blue_big",

        # 调用 setup_logging() 后，默认将调试图片输出到 log 目录下
        # __AUTO__ 表示调用 setup_logging() 后，默认将调试图片输出到 log 目录下
        out_debug_figure_path: Optional[Union[Path, str]] = "__AUTO_BY_LOG__",
    ):
        
        if out_debug_figure_path == "__AUTO_BY_LOG__":
            out_debug_figure_path = get_log_output_root()
            if out_debug_figure_path is not None:
                out_debug_figure_path.joinpath("debug.png")

        np.random.seed(seed)

        capture_total_time = 0
        detect_total_time = 0
        fpinfer_total_time = 0
        time_dict = {}

        for i in range(max_exp_times):
            logger.info(f"第 {i}: 次测试")
            self.arm.reset(0.2)

            target_pose_base_tcp, score = self.try_grasp(
                user_command,
                target,
                time_dict,
                out_debug_figure_path = out_debug_figure_path
            )

            capture_total_time += time_dict["capture"]
            detect_total_time += time_dict["detect"]
            fpinfer_total_time += time_dict["fpinfer"]

            if target_pose_base_tcp is None:
                logger.warning("没有合适的抓取位姿或没有检测到目标")
                return
            if score > min_score:
                logger.warning(f"最佳抓取位姿的分数 {score:.2f} 大于 {min_score:.2f} 放弃抓取")
                return

            self.act_grasp(
                target_pose_base_tcp
            )
            self.arm.reset(0.2)

            put_pose = put_pose_base_center
            xr, yr, zr = np.random.random(3)
            x_offset = (max_x - min_x) * xr + min_x
            y_offset = (max_y - min_y) * yr + min_y
            z_rot_offset = (max_z_rot_distrub - min_z_rot_distrub) * zr + min_z_rot_distrub

            # put_pose = put_pose * Pose.from_xyzrxryrz_list([x_offset, y_offset, 0, 0, 0, d_offset])
            # 绕TCP z 轴选装
            put_pose = put_pose * Pose.from_xyzrxryrz_list([0, 0, 0, 0, 0, z_rot_offset])
            # 沿 BASE x, y 轴运动
            put_pose = Pose.from_xyzrxryrz_list([x_offset, y_offset, 0, 0, 0, 0]) * put_pose
            logger.info(f"采样 x_offset: {x_offset}, y_offset: {y_offset}, d_offset: {z_rot_offset}")
            logger.info(f"采样新的放置位姿: put_pose {put_pose}")

            self.act_put(
                put_pose
            )
            self.arm.reset(0.2)
            self.gripper.open(0.3)

        logger.info(f"总共测试次数: {max_exp_times}")
        logger.info(f"相机获取深度图平均耗时: {capture_total_time / max_exp_times:.3f}s")
        logger.info(f"目标检测平均耗时: {detect_total_time/ max_exp_times:.3f}s")
        logger.info(f"位姿检测平均耗时: {fpinfer_total_time / max_exp_times:.3f}s")

if __name__ == "__main__":
    pass

# self.rotation_matrix = np.array([
#     [-8.7969975e-01, -4.7552746e-01, 1.4057600e-03],
#     [4.7552877e-01, -8.7968920e-01, 4.3928900e-03],
#     [-8.5231000e-04, 4.5329000e-03, 9.9998936e-01]
# ])
# # 平移向量
# self.translation_vector = np.array([
#     [0.07495278],
#     [0.06480125],
#     [0.03128437]
# ])
# # 构建从相机坐标系到机械臂末端坐标系的变换矩阵
# self.T_camera_tcp = np.eye(4)
# self.T_camera_tcp[:3, :3] = self.rotation_matrix
# self.T_camera_tcp[:3, 3:] = self.translation_vector