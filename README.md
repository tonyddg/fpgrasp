# FPGRASP

基于 FoundationPose 的抓取控制

![](./docs/video.gif)

## 项目介绍

![](./docs/flow_chart.png)

![](./docs/grasp_flow.png)

## 基本安装

前置要求
- 安装 uv
- 安装 [fpinterface](https://github.com/tonyddg/fpinterface)

以下为安装脚本示例

```bash
git clone --recursive https://github.com/tonyddg/fpgrasp.git
cd fpgrasp

uv venv --python 3.10
# 安装所有硬件驱动及开发时依赖, 用于项目开发
uv sync --all-extras --all-packages --group dev
# 仅安装本体算法
uv sync
# 填写 VLM 所需的环境变量, 详见 src/fpgrasp/device/vlm_detect.py
vim .env

# 启动 fpinterface
docker start  fpinterface && docker exec -it fpinterface bash -c "cd /app/app && uvicorn server:app"
# 仅检测的最小测试脚本 (无需硬件支持, 但需要 VLM API)
uv run python ./app/grasp_view.py
# 语音输入完整测试脚本 (需要硬件支持)
uv run python ./app/realman/realman_cmdexp.py
```

## 代码结构

- `app` 示例应用代码
    - `app/realman` 基于以下方案的测试代码
        - 机器人: 睿尔曼 ECO65-B
        - 相机: Realsense 深度相机
        - 目标检测方法: qwen2.5-vl-72b-instruct
        - 位姿估计方法: FoundationPose 客户端 [fpinterface](https://github.com/tonyddg/fpinterface)
    - `app/grasp_view.py` 抓取识别、位姿估计、夹爪位姿可视化
- `src/fpgrasp/device` 硬件驱动接口
    - `src/fpgrasp/device/interface.py` 硬件必要结构的抽象基类
- `src/fpgrasp/fpgrasp` 核心算法