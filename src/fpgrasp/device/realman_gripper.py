try:
    import serial
except :
    print("请安装 serial_hardware 部分的可选依赖，如 pip install '.[serial_hardware]' 或 uv sync --extra serial_hardware")

import time

from .._logging import getLogger, setup_logging, log_and_raise
from .robot_interface import GripperDriver

logger = getLogger(__name__)

class RealmanGripperDriver(GripperDriver):

    EXPECTED_FEEDBACK_LEN = 9  #反馈为9字节
    MIN_STROKE_BYTE = 257  #0cm → 01 01十进制257
    MAX_STROKE_BYTE = 44659  #12.9cm → AE 73十进制44659
    
    MAX_STROKE = 12.9  # 最大行程（cm）
    MAX_SPEED = 42 # 最大角速度 42 rad/s

    ERROR_TOLERANCE = 0.2  #行程误差容忍
    
    STATE_UPDATE_DELAY = 0.5  #运动后状态更新延迟
    MAX_MOVE_TIMEOUT = 5.0 # 最大等待超时

    REQUEST_MSG = bytes.fromhex("7b 01 00 00 00 00 00 00 00 7a 7d")  #请求报文

    @classmethod
    def parse_feedback(cls, feedback_data: bytes) -> float:
        #反馈报文的解析
        byte_high = feedback_data[6]
        byte_low = feedback_data[7]
        current_byte_val = (byte_high << 8) | byte_low

        #线性映射行程
        if current_byte_val <= cls.MIN_STROKE_BYTE:
            return 0.0
        elif current_byte_val >= cls.MAX_STROKE_BYTE:
            return cls.MAX_STROKE
        else:
            return round((current_byte_val - cls.MIN_STROKE_BYTE) / (cls.MAX_STROKE_BYTE - cls.MIN_STROKE_BYTE) * cls.MAX_STROKE, 2)

    @classmethod
    def generate_control_msg(
        cls, 
        current_stroke: float, 
        target_stroke: float, 
        target_speed: float
    ) -> bytes:
        '''
        生成控制报文
        
        Args:
            current_stroke (float): 当前行程
            target_stroke (float): 目标行程
            target_speed (float): 目标速度
        
        '''

        #计算角度差
        angle_diff = (target_stroke - current_stroke) * (2300 / cls.MAX_STROKE)
        angle_diff_scaled = round(angle_diff * 10)
        direction = 0x01 if angle_diff_scaled > 0 else 0x00

        dir_text = "张开" if direction == 0x01 else "闭合"
        logger.debug(f"夹爪控制方向: {dir_text}")
        
        angle_diff_abs = abs(angle_diff_scaled)
        diff_high = (angle_diff_abs >> 8) & 0xFF
        diff_low = angle_diff_abs & 0xFF
        #速度
        speed_scaled = round(target_speed * 10)
        speed_high = (speed_scaled >> 8) & 0xFF
        speed_low = speed_scaled & 0xFF

        #帧头+地址+控制模式+方向+细分+角度差+速度+校验+帧尾
        msg_prefix = [0x7B, 0x01, 0x02, direction, 0x20, diff_high, diff_low, speed_high, speed_low]

        #校验位
        checksum = 0
        for byte in msg_prefix:
            checksum ^= byte
        control_msg = bytes(msg_prefix + [checksum, 0x7D])
        return control_msg

    def __init__(
        self,
        serial_port: str = "/dev/ttyACM0", #端口号
        baud_rate: int = 115200,
        timeout: float = 2,
        open_ratio: float = 1.0,
        close_ratio: float = 0.3
    ):
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.timeout = timeout

        self.open_ratio = open_ratio
        self.close_ratio = close_ratio

        self.ser = None

    @log_and_raise(logger)
    def connect(self) -> None: 
        if self.ser is not None:
            raise RuntimeError("夹爪已连接")
        self.ser = serial.Serial(self.serial_port, self.baud_rate, timeout = self.timeout)
        if not self.ser.is_open:
            self.ser = None
            raise RuntimeError("夹爪连接失败")
        logger.info("夹爪连接成功")

    @log_and_raise(logger)
    def disconnect(self) -> None:
        if (self.ser is not None) and self.ser.is_open:
            self.ser.close()
            self.ser = None
            logger.info("关闭夹爪连接")

    @log_and_raise(logger)
    def _read_feedback(self) -> bytes:
        #清空缓存、读取反馈
        if (self.ser is None) or (not self.ser.is_open):
            raise RuntimeError("夹爪未连接")

        self.ser.reset_input_buffer()
        self.ser.write(self.REQUEST_MSG)
        
        # time.sleep(0.5)
        wait_start_time = time.perf_counter()
        while (self.ser.in_waiting < self.EXPECTED_FEEDBACK_LEN):
            if time.perf_counter() - wait_start_time > self.STATE_UPDATE_DELAY:
                raise RuntimeError("串口通信等待超时")

        feedback = self.ser.read(self.EXPECTED_FEEDBACK_LEN)
        if len(feedback) != self.EXPECTED_FEEDBACK_LEN:
            raise ValueError(f"反馈长度异常，手册要求9字节，实际{len(feedback)}字节")              
        return feedback

    @log_and_raise(logger)
    def get_width(self) -> float:
        '''
        获取行程
        '''
        
        init_feedback = self._read_feedback()
        logger.debug(f"反馈报文：{init_feedback.hex(' ')}")
        current_stroke = self.parse_feedback(init_feedback)
        logger.debug(f"当前状态：行程{current_stroke}cm")
        
        return current_stroke

    @log_and_raise(logger)
    def _control_gripper(
        self,
        target_stroke: float, 
        target_speed: float
    ):
        if (self.ser is None) or (not self.ser.is_open):
            raise RuntimeError("夹爪未连接")
        if (target_stroke < 0) or (target_stroke > self.MAX_STROKE):
            raise RuntimeError(f"目标行程需在 0 - {self.MAX_STROKE} cm 之间, 而不是 {target_stroke}")
        if (target_speed < 0) or (target_speed > self.MAX_SPEED):
            raise RuntimeError(f"目标速度需在 0 - {self.MAX_SPEED} rad/s 之间, 而不是 {target_speed}")

        current_stroke = self.get_width()
        wait_start_time = time.perf_counter()
        while True:
            control_msg = self.generate_control_msg(current_stroke, target_stroke, target_speed)
            self.ser.write(control_msg)
            time.sleep(self.STATE_UPDATE_DELAY)

            if time.perf_counter() - wait_start_time > self.MAX_MOVE_TIMEOUT:
                logger.info("运动等待超时，可能是夹取了物体")
                return False

            current_stroke = self.get_width()
            error = abs(current_stroke - target_stroke)
            logger.debug(f"当前误差：{error:.2f}cm")

            if error < self.ERROR_TOLERANCE:
                logger.info("运动完成")
                return True

    def open(self, speed_ratio: float = 0.3) -> bool:
        return self._control_gripper(
            self.MAX_STROKE * self.open_ratio,
            self.MAX_SPEED * speed_ratio
        )

    def close(self, speed_ratio: float = 0.5) -> bool:
        return self._control_gripper(
            self.MAX_STROKE * self.close_ratio,
            self.MAX_SPEED * speed_ratio
        )

if __name__ == "__main__":
    setup_logging()

    rgd = RealmanGripperDriver()
    rgd.connect()
    # rgd.get_width()
    rgd.open()
    rgd.close()
    rgd.disconnect()
