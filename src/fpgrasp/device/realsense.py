try:
    import pyrealsense2 as rs
except :
    print("请安装 realsense 部分的可选依赖，如 pip install '.[realsense]' 或 uv sync --extra realsense")

import time
import numpy as np
import cv2

from .._logging import getLogger, setup_logging, log_and_raise
from .robot_interface import DepthCamera

logger = getLogger(__name__)

class RealsenseCamera(DepthCamera):
    def __init__(
        self, 
        width: int = 640, 
        height: int = 480, 
        fps: int = 30
    ) -> None:
        super().__init__()

        # 配置相机参数
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = None
        self.config = rs.config()

        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

        # 创建对齐对象，将深度帧对齐到RGB帧
        self.align = rs.align(rs.stream.color)

        # 深度比例尺
        self.depth_scale = None
        self.profile = None

    @log_and_raise(logger)
    def connect(self):
        if self.pipeline is not None:
            raise RuntimeError("相机已连接")

        self.pipeline = rs.pipeline()
        self.profile = self.pipeline.start(self.config)

        # 获取深度传感器的深度比例尺
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        logger.info("连接到相机")

    @log_and_raise(logger)
    def disconnect(self) -> None:
        if self.pipeline:
            self.pipeline.stop()
            logger.info("关闭相机连接")

            self.pipeline = None

    @log_and_raise(logger)
    def capture(self):
        """获取并对齐深度和 RGB 帧, 连接后需要预热约 2 秒才能得到有效的输出"""
        if self.pipeline is None:
            raise RuntimeError("相机未连接")

        # 等待获取一组连贯的帧
        frames = self.pipeline.wait_for_frames()

        # 将深度帧对齐到RGB帧
        aligned_frames: rs.composite_frame = self.align.process(frames) # type: ignore

        # 获取对齐后的深度帧和RGB帧
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        # 验证两个帧都有效
        if not depth_frame or not color_frame:
            raise RuntimeError("未能获取有效帧")

        # 将帧转换为numpy数组
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # 应用深度比例尺
        depth_image = depth_image * self.depth_scale
        color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
        return np.asarray(depth_image, dtype = np.float32), np.asarray(color_image, dtype = np.uint8)

    @log_and_raise(logger)
    def get_intrinsic(self):
        if (self.pipeline is None ) or (self.profile is None) :
            raise RuntimeError("相机未连接")
        
        color_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.color))
        color_intrinsics = color_profile.get_intrinsics()
        
        mat_intrinsic = np.identity(3)
        mat_intrinsic[0, 0] = color_intrinsics.fx
        mat_intrinsic[1, 1] = color_intrinsics.fy
        mat_intrinsic[0, 2] = color_intrinsics.ppx
        mat_intrinsic[1, 2] = color_intrinsics.ppy

        return mat_intrinsic

if __name__ == '__main__':
    
    from matplotlib import pyplot as plt
    
    setup_logging()
    
    rc = RealsenseCamera()
    rc.connect()
    time.sleep(2)

    depth_image_scaled, color_image = rc.capture()

    print(rc.get_intrinsic())

    plt.imshow(color_image)
    plt.show()
    rc.disconnect()
