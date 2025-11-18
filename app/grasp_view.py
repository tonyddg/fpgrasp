from fpinterface_client import FoundationPoseClient
from fpinterface_client.utility import depth_filter

from fpgrasp.device.realsense import RealsenseCamera
from fpgrasp.device.vlm_detect import VLMDetect
from fpgrasp._logging import setup_logging
from fpgrasp.utility.image_process import bbox_to_mask

from fpgrasp.fpgrasp.grasp_selector import GraspSelector

import numpy as np
from pose_utility.camera_visualize import CameraVisualize
from pose_utility import Pose

from matplotlib import pyplot as plt
import cv2
import os
import dotenv
import time
from pathlib import Path

if __name__ == "__main__":
    setup_logging()
    dotenv.load_dotenv()

    vlmd = VLMDetect(
        api_key = os.environ.get("api_key", "no_api_key"),
        model = os.environ.get("model", "no_model"),
        vl_high_resolution_images = (os.environ.get("vl_high_resolution_images", "True").lower() == "true")
    )
    rscom = RealsenseCamera()
    rscom.connect()
    time.sleep(1.5)
    fpc = FoundationPoseClient(cam_k = rscom.get_intrinsic())
    viscam = CameraVisualize(rscom.get_intrinsic())
    gl = GraspSelector(
        Path(__file__).parent.joinpath("realman/realman_grasp_list.yaml").as_posix(),
    )

    depth, rgb = rscom.capture()
    bbox = {}
    bbox["blue_big"], _ = vlmd.interface(rgb, "蓝色的物体")
    bbox["green_small"], _ = vlmd.interface(rgb, "绿色的物体")
    bbox["yellow_middle"], _ = vlmd.interface(rgb, "黄色的物体")

    rscom.disconnect()

    fig, axes = plt.subplot_mosaic([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    for idx, (target, bbox) in enumerate(bbox.items()):

        if bbox is None:
            continue

        mask = bbox_to_mask(rgb.shape, bbox)
        bbox_pose = fpc.infer(
            target,
            rgb, depth, mask, is_bbox_pose = True
        )
        origin_pose = fpc.infer(
            target,
            rgb, depth, mask, is_bbox_pose = False
        )
        bbox3d_min, bbox3d_max = fpc.get_bbox(target)

        grasp_rgb = rgb.copy()
        grasp_rgb = gl.vis(
            grasp_rgb, target, viscam, Pose.from_T(origin_pose)
        )

        axis_rgb = rgb.copy()
        axis_rgb = viscam.draw_bbox(img = axis_rgb, ob_in_cam=bbox_pose, bbox_min_xyz=bbox3d_min, bbox_max_xyz = bbox3d_max)
        axis_rgb = viscam.draw_xyz_axis(axis_rgb, ob_in_cam=origin_pose)
        center = viscam.project_3d_to_2d(np.array([[0,0,0]]).T, origin_pose).reshape(2) + np.array([20, -20])
        axis_rgb = cv2.putText(axis_rgb, target, center.tolist(), cv2.FONT_HERSHEY_PLAIN, 2, cv2.LINE_AA)

        rgb_mask = rgb.copy()
        rgb_mask[mask == 0] = 0

        axes[3 * idx].imshow(rgb_mask)
        axes[3 * idx + 1].imshow(grasp_rgb)
        axes[3 * idx + 2].imshow(axis_rgb)

    plt.show()