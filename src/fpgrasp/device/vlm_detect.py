try:
    import dashscope
except:
    raise RuntimeError("请安装 qwq-vlm 部分的可选依赖，如 pip install '.[qwq-vlm]' 或 uv sync --extra qwq-vlm")

import json
import os
import time
from typing import Generator, Optional, Sequence, Tuple
# 配置文件
from dataclasses import dataclass
import numpy as np

from fpgrasp.utility.image_process import numpy_to_base64

from .._logging import getLogger, log_and_raise
from .robot_interface import TargetDetect
logger = getLogger(__name__)


DEFAULT_PROMPT = '''
你是视觉定位助手。根据用户给出的单一目标描述（可能包含颜色/形状/材质/文字/功能/相对位置等特征），在输入图像中判断目标是否存在并定位该目标输出唯一的边界框。
只允许输出严格的 JSON，不包含任何解释或额外文本。

规则：
1. 只输出一个对象；如检测到多个候选，选择最有把握的一个。
2. 坐标为绝对像素，格式为 bbox:[x1,y1,x2,y2]（左上到右下，四个整数）。
3. 从用户描述中提炼目标的主要特征作为 label（可包含属性/相对位置短语）。
4. 若未找到，返回 {"find":false,"label":"<从描述提炼的目标特征>"}；未找到时不要输出 bbox 字段。
5. 找到时返回 {"find":true,"bbox":[x1,y1,x2,y2],"label":"<从描述提炼的目标特征>"}。
6. 若描述含相对位置（如“在桌子左侧的杯子”“靠近门把手的纸箱”），据此判定并给出对应对象的框。
7. 严格遵循字段名与大小写：find（布尔）、bbox（四整数）、label（字符串）。
8. 除上述字段外不允许出现任何其他字段或文本。
9. 描述中可能存在语音转换导致的同音错别字。

例如：
* {"find":true,"bbox":[519, 134, 630, 527],"label":"书本上的矿泉水瓶"}
* {"find":false, "label":"黄色的盒子"}
'''

LABELED_PROMPT = '''
你是视觉定位助手。根据用户给出的候选目标列表与单一目标描述（可能包含颜色/形状/材质/文字/功能/相对位置等特征），在输入图像中判断目标是否存在并定位该目标输出唯一的边界框。
只允许输出严格的 JSON，不包含任何解释或额外文本。

规则：
1. 用户输入为 JSON 格式 {"labels": {"候选目标1标签":"<候选目标1详细描述>", ...}, "cmd": "<单一目标描述>"}
2. 只输出一个对象；如检测到多个候选，选择最有把握的一个。
3. 坐标为绝对像素，格式为 bbox:[x1,y1,x2,y2]（左上到右下，四个整数）。
4. 找到时返回 {"find":true,"bbox":[x1,y1,x2,y2],"label":"<与目标最匹配的候选目标标签>"}。
5. 若未找到，返回 {"find":false}；未找到时不要输出 bbox 字段与 label 字段。
6. 若描述含相对位置（如“在桌子左侧的杯子”“靠近门把手的纸箱”），据此判定并给出对应对象的框，并依据目标特征匹配候选目标标签。
7. 严格遵循字段名与大小写：find（布尔）、bbox（四整数）、label（字符串）。
8. 除上述字段外不允许出现任何其他字段或文本。
9. 描述中可能存在语音转换导致的同音错别字。

例如输入 {"labels": {"yellow_big":"大尺寸的黄色方形盒子","green_small":"小尺寸的绿色球"}, "cmd": "左边的物体中最大的"}：
* 找到时可能输出: {"find":true,"bbox":[519, 134, 630, 527],"label":"yellow_big"}
* 找不到时输出: {"find":false}
'''

LABELED_USERCMD = '''{"labels": {"blue_big":"最大的蓝色水晶模型","yellow_middle":"中等的黄色水晶模型","green_small":"最小的绿色水晶模型"}, "cmd": "%s"}'''

class VLMDetect(TargetDetect):

    def __init__(
        self,
        # config_file: Union[str, Path] = "api.yaml"
        api_key: str,
        model: str,
        # 是否允许高分辨率图片 (默认限制图片 token 为 1280 可能会导致图片缩小)
        vl_high_resolution_images: bool = True,
        # 推理使用设置, 可置为 None 在函数调用时提供
        prompt: str = DEFAULT_PROMPT,
        # 使用 {user_command} 或 %s 代替用户指令
        user_wrap: Optional[str] = None
    ) -> None:
        '''
        VLM 交互接口
        '''
        
        self.api_key = api_key
        self.model = model
        self.vl_high_resolution_images = vl_high_resolution_images
        self.prompt = prompt
        self.user_wrap = user_wrap

    @log_and_raise(logger)
    def interface(
        self,
        image: np.ndarray,
        target: str
    ) -> Tuple[Optional[Sequence], Optional[str]]:
        '''
        与 VLM 交互
        '''
        # 包裹用户指令
        if self.user_wrap is not None:
            try:
                target = self.user_wrap.format(user_command = target)
            except:
                target = self.user_wrap%(target)
        logger.debug(f"发送推理请求: {target}")

        image_base64 = numpy_to_base64(image, is_BGR_input = False)

        messages = [
            {
                "role": "system",
                "content": [
                { "type": "text", "text": self.prompt}
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_base64
                    },
                    {
                        "type": "text",
                        "text": target
                    }
                ]
            }
        ]

        start_time = 0
        logger.info("发送推理请求")
        start_time = time.perf_counter()

        response = dashscope.MultiModalConversation.call(
            api_key = self.api_key,
            model = self.model,
            vl_high_resolution_images = self.vl_high_resolution_images,

            messages = messages,
        )
        logger.info(f"得到推理结果，耗时：{time.perf_counter() - start_time:.3f}s")
        logger.debug(f"推理结果为 : {response}")

        # 如果输出 Generator, 仅取第一个输出
        if isinstance(response, Generator):
            response = next(response)
            logger.warning("接收到 Generator 结果, 仅使用第一个输出")

        result_str = str(response.output.choices[0].message.content[0]["text"]) # type: ignore
        logger.debug(f"vlm 推理结果: {result_str}")

        result_dict = dict(json.loads(result_str))
        if result_dict.get("find", False):
            bbox = tuple(result_dict["bbox"])
            label = result_dict.get("label", None)
        else:
            bbox = None
            label = None

        return bbox, label

if __name__ == "__main__":

    from matplotlib import pyplot as plt
    from fpgrasp.utility.image_process import bbox_to_mask
    from .._logging import setup_logging

    import os
    from .realsense import RealsenseCamera
    import dotenv
    dotenv.load_dotenv()

    setup_logging()

    vlmd = VLMDetect(
        api_key = os.environ.get("api_key", "no_api_key"),
        model = os.environ.get("model", "no_model"),
        vl_high_resolution_images = (os.environ.get("vl_high_resolution_images", "True").lower() == "true"),
        prompt = LABELED_PROMPT,
        user_wrap = LABELED_USERCMD
    )
    rscom = RealsenseCamera()
    rscom.connect()
    time.sleep(1.5)

    depth, rgb = rscom.capture()

    command = "最右变的物体"
    bbox, label = vlmd.interface(rgb, command)

    rscom.disconnect()

    if bbox is None:
        print("没有检测到目标")
        exit()

    rgb_mask = rgb.copy()
    rgb_mask[bbox_to_mask(rgb.shape, bbox) == 0] = 0

    fig, axes = plt.subplot_mosaic([[0, 1]])

    axes[0].imshow(rgb)
    axes[1].imshow(rgb_mask)
    axes[1].set_title(f"label: {label}")

    plt.show()
