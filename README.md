# targetDetect

MaixCAM 靶心识别应用。项目当前只使用 Python、OpenCV 和 NumPy 完成靶纸定位、角点跟踪、靶心拟合、状态预测、屏幕显示和串口坐标发送；不包含 C++ 加速、舵机 PID 或相机姿态反馈。

## 系统流程

```text
摄像头
  -> 图像读取和格式转换
  -> 补光灯亮度检测
  -> 靶纸框检测或 LK 角点跟踪
  -> 透视校正为标准靶纸坐标系
  -> 红色同心环提取与靶心拟合
  -> 高置信坐标回投影到原始画面
  -> 卡尔曼短时预测低置信或丢失帧
  -> 屏幕叠加、耗时统计和串口发送
```

## 项目结构

- `main.py`：程序入口，调用 `app.main()`。
- `app.py`：相机循环、模块调度、状态展示、串口发送和耗时统计。
- `common/config.py`：摄像头、几何、颜色、跟踪、置信度、补光和串口参数。
- `common/console_output.py`：统一结构化控制台日志格式。
- `common/target_lock.py`：目标锁定、确认和丢失状态机。
- `control/serial_sender.py`：初始化串口并发送靶心坐标或丢失帧。
- `vision/lighting.py`：根据画面中心亮度控制补光灯。
- `vision/target_frame.py`：靶纸框检测、角点排序、LK 光流跟踪、透视变换和跟踪 ROI。
- `vision/target_center.py`：红色掩膜提取、同心圆拟合、置信度判断和原图坐标转换。
- `vision/kalman.py`：靶心低置信或短时丢失时的速度预测。
- `app.yaml`：MaixApp 应用打包清单。

## 主循环

1. 使用 `camera.Camera()` 读取 `640x480` 的 `BGR888` 图像。
2. 使用 `image.image2cv(..., copy=False)` 转为 NumPy 数组。
3. 检查画面中心亮度并按需控制补光灯。
4. 在现有跟踪 ROI 内重检靶纸，或使用 OpenCV 金字塔 LK 光流跟踪四角。
5. 使用原始角点和标准角点计算透视矩阵。
6. 将靶纸校正为标准 `210x297` 图像。
7. 提取红色掩膜并拟合已知同心圆环。
8. 通过逆透视矩阵将靶心投影回原始 `640x480` 坐标。
9. 高置信目标进入锁定状态；低置信或丢失状态由卡尔曼短时预测。
10. 将靶心坐标叠加到画面，并按配置间隔通过串口发送。

## 靶纸与角点跟踪

`vision/target_frame.py` 使用纯 Python/OpenCV 实现以下能力：

- HSV 黑色阈值与灰度 Otsu 靶纸重检。
- 多 epsilon 轮廓近似、四边形去重和边缘亚像素修正。
- 金字塔 Lucas-Kanade 光流跟踪靶纸角点。
- RANSAC 单应矩阵、内点比例、面积比和角点位移约束。
- 靠近画面边缘时的角点速度预测。
- 周期重检、预测接管和跟踪失败恢复。
- `make_homography()`、`rectify_image()` 和 `rectified_to_camera()` 透视几何。

角点跟踪保持原有几何约束，不使用原生动态库或外部加速后端。

## 靶心识别

`vision/target_center.py` 使用纯 Python/OpenCV 实现：

- 红色通道差值和可选暗红 HSV 分割。
- 轮廓筛选与椭圆拟合。
- 已知同心圆半径联合拟合。
- 半径误差、角度覆盖度、拟合 RMS 和画面中心偏移约束。
- 远距和低反差场景的像素兜底检测。
- 靶心置信度和低置信状态输出。

靶心算法的检测、拟合和置信度规则保持不变。

## 靶心状态

- `TARGET LOCKED`：高置信靶心连续确认后锁定。
- `LOW CONF`：检测到靶心候选，但置信度不足。
- `FRAME CENTER`：靶纸框有效但回退到靶框中心。
- `PREDICTING`：角点或靶心短时丢失，由卡尔曼预测。
- `TARGET NOT FOUND`：未获得可靠靶纸或靶心。

## 串口输出

`control/serial_sender.py` 使用配置中的 UART1 TX/RX 引脚发送：

```text
@x,y\r\n
```

坐标来自相机原始 `640x480` 图像坐标。靶心丢失时发送 `@-1.00,-1.00\r\n`；状态变化或心跳到期时发送，未变化帧不会重复发送。

## 耗时统计

主循环每秒输出一次结构化 `TIMING SNAPSHOT`，包含相机读取、补光、靶纸、靶心、卡尔曼、标注、状态栏、串口和显示耗时，以及实际 FPS。快照不包含自身打印耗时。

## 打包与运行

`app.yaml` 只列出运行所需的 Python 文件和应用资源，不包含 C++ 源码、编译脚本、原生动态库或原生后端。

应用入口：

```bash
python3 main.py
```

部署到 MaixApp 时，确保 `main.py`、`app.py`、`common/`、`control/`、`vision/` 和 `app.yaml` 被包含在应用包中。
