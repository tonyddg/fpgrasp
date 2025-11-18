from typing import Generator, Optional, Sequence, Tuple, Union
from pathlib import Path

from PIL import Image
import io
import mimetypes
import base64

import numpy as np
import cv2

def pillow_to_base64(
        pillow_image: Image.Image, 
        img_format: str = "JPEG"
    ) -> str:
    '''
    将 Numpy 数组编码为指定格式 (默认 JPEG 格式) 的 Base64 字符串

    参数
    * `pillow_image` Pillow 图片对象
    * `img_format` 编码格式, 来自 PIL.Image.save 的 format 参数, 如 "JPEG" 与 "PNG"
    
    返回值
    * "data:image/{format};base64,{base64_data}" 格式的字符串
    
    '''
    # 转为 Pillow Image 对象
    image = pillow_image

    # 使用内存缓冲区存储
    buffered = io.BytesIO()
    image.save(buffered, format = img_format)
    
    # 转为 base64
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/{img_format.lower()};base64,{img_str}"

def numpy_to_base64(
        image_array: np.ndarray,
        is_BGR_input: bool = True, 
        img_format: str = "JPEG"
    ) -> str:
    '''
    将 Numpy 数组编码为指定格式 (默认 JPEG 格式) 的 Base64 字符串

    参数
    * `image_array` Numpy 数组
    * `is_BGR_input` 输入的图片格式是否为 BGR (即 OpenCV 默认输入格式)
    * `img_format` 编码格式, 来自 PIL.Image.save 的 format 参数, 如 "JPGE" 与 "PNG"
    
    返回值
    * "data:image/{format};base64,{base64_data}" 格式的字符串
    
    '''
    if is_BGR_input:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    # 转为 Pillow Image 对象
    image = Image.fromarray(image_array.astype(np.uint8))
    return pillow_to_base64(image, img_format)

def file_to_base64(
        image_path: Union[str, Path]
    ) -> str:
    '''
    将图片文件编码为 Base64 字符串

    参数
    * `image_path` 图片路径

    返回值
    * "data:image/{format};base64,{base64_data}" 格式的字符串
    
    '''
    mime_type, _ = mimetypes.guess_type(image_path)
    with open(image_path, 'rb') as f:
        img_str = base64.b64encode(f.read()).decode("utf-8")
    
    assert mime_type is not None, "无法获取文件类型"
    assert mime_type.startswith("image/"), f"类型 {mime_type} 不是图片"

    return f"data:{mime_type};base64,{img_str}"

def bbox_to_mask(
    image_shape: Sequence[int],
    bbox: Sequence[int]
):
    '''
    依据 bbox 生成掩膜

    Args:
        image_shape (Sequence[int]): 原始图片高与宽
        bbox (Sequence): 目标 bbox, 使用四元组 [min_x, min_y, max_x, max_y] 表示
    '''

    mask = np.zeros(image_shape[:2], dtype = np.bool_)
    mask[bbox[1]:bbox[3], bbox[0]:bbox[2]] = True
    
    return mask
