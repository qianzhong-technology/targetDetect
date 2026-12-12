# targetDetect 算法原理与执行详解

> 本文面向零算法基础、第一次阅读图像处理和嵌入式项目的读者。
> 阅读本文不需要先精通 OpenCV、透视变换、光流或卡尔曼滤波；遇到专业名词时，请直接看紧随其后的“通俗解释”和公式。

---

## 目录

1. [先用一句话理解整个程序](#1-先用一句话理解整个程序)
2. [输入、坐标和几个必要名词](#2-输入坐标和几个必要名词)
3. [一帧图像的完整执行路线](#3-一帧图像的完整执行路线)
4. [程序入口和启动过程](#4-程序入口和启动过程)
5. [主循环中的状态变量](#5-主循环中的状态变量)
6. [第一步：读取图像和补光](#6-第一步读取图像和补光)
7. [第二步：寻找靶纸外框](#7-第二步寻找靶纸外框)
8. [第三步：裁剪、缩放和 ROI 有什么作用](#8-第三步裁剪缩放和-roi-有什么作用)
9. [第四步：从轮廓得到靶纸四角](#9-第四步从轮廓得到靶纸四角)
10. [第五步：候选框质量检查](#10-第五步候选框质量检查)
11. [第六步：亚像素边缘修正](#11-第六步亚像素边缘修正)
12. [第七步：用 LK 光流跟踪四角](#12-第七步用-lk-光流跟踪四角)
13. [第八步：光流失败时如何预测](#13-第八步光流失败时如何预测)
14. [第九步：远距离靶框为何需要独立模式](#14-第九步远距离靶框为何需要独立模式)
15. [第十步：透视校正把歪图纸变正](#15-第十步透视校正把歪图纸变正)
16. [第十一步：从校正图提取红色靶心](#16-第十一步从校正图提取红色靶心)
17. [第十二步：多环拟合靶心](#17-第十二步多环拟合靶心)
18. [第十三步：RMS 如何表达拟合好坏](#18-第十三步rms-如何表达拟合好坏)
19. [第十四步：暗红和远距离重试](#19-第十四步暗红和远距离重试)
20. [第十五步：三种坐标的区别](#20-第十五步三种坐标的区别)
21. [第十六步：卡尔曼滤波做什么](#21-第十六步卡尔曼滤波做什么)
22. [第十七步：靶心状态机和跳变抑制](#22-第十七步靶心状态机和跳变抑制)
23. [第十八步：串口怎样发送坐标](#23-第十八步串口怎样发送坐标)
24. [第十九步：屏幕状态和耗时日志](#24-第十九步屏幕状态和耗时日志)
25. [完整例子：跟踪一次远距离靶子](#25-完整例子跟踪一次远距离靶子)
26. [参数与性能关系](#26-参数与性能关系)
27. [异常情况和当前处理方式](#27-异常情况和当前处理方式)
28. [调试方法和常见故障](#28-调试方法和常见故障)
29. [源码阅读顺序](#29-源码阅读顺序)

---

## 1. 先用一句话理解整个程序

程序每秒处理多帧摄像头画面，目标只有一个：

> 在当前画面中找到靶纸四角，用四角校正靶纸，再找到靶纸上的红色靶心，并把靶心坐标发给串口。

可以把整个算法想成四个问题：

```text
问题一：靶纸在哪？
问题二：靶纸的角点现在到哪里了？
问题三：靶纸校正后，靶心在哪？
问题四：本帧结果是否可靠，要不要发送？
```

对应关系如下：

| 问题 | 主要模块 | 输出 |
|---|---|---|
| 靶纸在哪里 | `detect_target_corners()` | 四个角点 |
| 靶纸角点如何跟随画面 | `TargetCornerTracker` | 当前四角 |
| 靶心在哪里 | `detect_target_center()` | 校正图靶心坐标 |
| 结果是否可靠 | `app.py` 和 `TargetKalman` | 锁定、预测、丢失状态 |

这里有两个容易混淆的概念：

- **靶纸四角**用于找出靶纸的位置和形状。
- **靶心圆环**用于找出靶纸内部的红点中心。

四角找错了，即使靶心找对也可能投到错误位置；靶心拟合失败时，程序仍可以根据有效四角回退到靶纸几何中心，但不会把这个几何中心当作高置信靶心。

---

## 2. 输入、坐标和几个必要名词

### 2.1 摄像头像素坐标

摄像头画面固定为：

```text
宽度 = 640 像素
高度 = 480 像素
```

左上角是 `(0, 0)`：

```text
(0,0) -----------------> x 增加
  |
  |
  v y 增加
```

例如画面中心约为：

```text
x = 640 / 2 = 320
y = 480 / 2 = 240
```

代码使用的坐标都是浮点数，在最后绘图和发送前才转成整数或保留小数。

### 2.2 靶纸校正图坐标

靶纸经过透视校正后固定为：

```text
RECT_WIDTH  = 210
RECT_HEIGHT = 297
```

它近似代表一张 A4 纸，比例接近：

```text
210 / 297
```

校正图的中心约为：

```text
x = (210 - 1) / 2 = 104.5
y = (297 - 1) / 2 = 148.0
```

为什么需要两个坐标系？

- 原图中靶纸可能倾斜、变宽、变窄。
- 校正图中靶纸始终是矩形，圆环更接近正圆。
- 在校正图中拟合圆环比直接在倾斜原图中拟合椭圆更稳定。

### 2.3 单应矩阵

单应矩阵可以理解成一张“坐标翻译表”：

```text
原始图像四角坐标 <--> 校正图坐标
```

矩阵一般记作 `H`。项目中有两个方向：

```text
warpPerspective(frame, H, ...)  原图 -> 校正图
inv(H)                          校正图 -> 原图
```

不需要记住矩阵公式，只需要记住：

> H 描述相机画面中的四边形靶纸如何映射成标准矩形。

### 2.4 HSV

HSV 把颜色拆成三个信息：

- `H`：色相，表示偏红、偏蓝等。
- `S`：饱和度，表示颜色鲜不鲜艳。
- `V`：亮度，表示亮不亮。

本项目只需要“黑色”的特征：

```python
FRAME_HSV_LOW  = [0, 0, 0]
FRAME_HSV_HIGH = [180, 255, 100]
```

含义是：

- 色相不限制。
- 饱和度不限制。
- 亮度不能超过 100。

因此只要像素比较暗，就可能进入黑色掩膜。

红色靶心则使用红色通道差值和 HSV 的低亮度补充。

### 2.5 Mask（掩膜）

掩膜就是一张只有黑白的中间图：

```text
255 = 符合条件
  0 = 不符合条件
```

例如黑色靶框掩膜中，黑框位置可能是白色，其他位置是黑色。

掩膜的好处是：

- 可以只处理需要的像素。
- 可以交给轮廓、形态学和拟合函数。
- 可以快速跳过大部分背景。

### 2.6 轮廓

轮廓是掩膜中一块白色区域的边界点集合。

例如一个白色矩形的轮廓包含：

```text
左上角
右上角
右下角
左下角
以及边上的点
```

轮廓不是图形的语义，不知道它是靶纸，只能通过面积、边数、比例、边缘质量等条件判断。

### 2.7 ROI

ROI 是 Region of Interest，即感兴趣区域。

如果知道靶纸大约在画面中间，就只在该区域搜索，而不是处理整个画面：

```text
完整画面：          640×480
局部 ROI：          例如 260×260
```

程序没有无限缩小 ROI，因为靶纸可能移动。过小的 ROI 会把正常运动当成丢失；过大的 ROI 会浪费计算时间。

---

## 3. 一帧图像的完整执行路线

每次主循环处理一帧图像，实际顺序如下：

```text
开始本帧
  |
  v
读取 640×480 图像
  |
  v
更新补光灯状态
  |
  v
决定本帧是否重新检测靶纸
  |
  +--> 是：在 ROI 或全图中搜索黑色四边形
  |
  +--> 否：使用 LK 光流跟踪上一帧四角
  |
  v
得到靶纸四角或进入预测/丢失
  |
  v
有效四角 -> 透视校正
  |
  v
校正图中提取红色掩膜
  |
  v
拟合同心圆环并获得靶心
  |
  v
检查拟合是否高置信
  |
  v
更新卡尔曼状态
  |
  v
发送串口数据
  |
  v
每三帧更新一次屏幕标注
  |
  v
结束本帧，读取下一帧
```

主循环不是先检测靶心再检测靶纸，而是先确定靶纸四角，再在四角形成的校正图中寻找靶心。

原因是：

- 红环可能受到透视影响。
- 如果在原图搜索，需要同时处理倾斜和不同距离。
- 校正后每个靶心环的理论半径更稳定。

### 本项目源码中的逐帧调用关系

对应源码分工如下：

```text
main.py
  -> app.py::main()
       -> detect_raw_target_center()               预测状态的红环锚点
       -> detect_target_corners()                  靶框候选
       -> TargetCornerTracker.initialize/update()  靶框跟踪
       -> make_homography/rectify_image()          透视校正
       -> detect_target_center()                   靶心拟合
       -> rectified_to_camera()                    校正图转原图
       -> TargetKalman.update/predict()            靶心确认和短时预测
       -> TargetSerialSender.send_frame()          串口坐标
```

主循环维护的关键状态直接对应到源码变量：

```python
corners                 # 本帧靶纸四角
corners_tracked         # 是否来自普通 LK 跟踪
tracking_roi            # 下一次局部框重检区域
corner_mode             # DETECT、TRACK、PREDICT 或 LOST
center_rectified        # 校正图中的靶心坐标
center_camera           # 原始 640×480 图中的靶心坐标
fit_status / fit_rms    # 靶心拟合状态和误差
target_confirmed        # 靶心是否连续确认
serial_target_point     # 唯一允许发送的坐标变量
```

这里要特别区分坐标系：

- `corner_tracker.corners` 以 `CORNER_TRACK_SCALE=0.25` 保存跟踪坐标。
- `corners` 经过除以跟踪缩放比例后恢复为原图坐标。
- `center_rectified` 使用校正图坐标。
- `center_camera` 和 `serial_target_point` 使用原图坐标。
- 卡尔曼预测坐标只用于显示，不直接替代本帧视觉靶心。

---

## 4. 程序入口和启动过程

### 4.1 入口文件

`main.py` 的作用很短：

```python
from app import main

if __name__ == "__main__":
    main()
```

执行顺序：

```text
启动 main.py
  -> 导入 app.py
  -> 调用 app.main()
  -> 进入相机循环
```

### 4.2 启动时创建的对象

`app.main()` 初始化：

- 摄像头：读取 `640×480` BGR888 图像。
- 屏幕：绘制状态和标注。
- 补光 GPIO：初始关闭。
- 串口发送器：初始化 `/dev/ttyS1`。
- `TargetKalman`：靶心位置和速度预测。
- `TargetCornerTracker`：靶纸角点跟踪。
- `tracking_roi`：初始为完整画面。

初始状态没有任何已知靶纸，因此第一帧只能全画面搜索。

### 4.3 进程退出

收到 `SIGINT` 或 `SIGTERM` 时：

1. 补光灯关闭。
2. 串口关闭。
3. 抛出正常退出。

启动硬件失败时通过 `err.check_raise()` 抛出异常，不进入主循环。

---

## 5. 主循环中的状态变量

理解状态变量比背代码更重要。

### 5.1 靶纸角点状态

主循环里最重要的变量是：

```python
corners
```

它可能是：

- `None`：本帧没有可靠靶纸四角。
- 一个 shape 为 `(4,2)` 的数组：四个角点。

角点顺序固定为：

```text
[左上, 右上, 右下, 左下]
```

只有顺序固定，后面的透视变换才能确定哪条边对应靶纸顶部。

### 5.2 四角来源

四角可能来自三种来源：

1. 黑框重检。
2. LK 光流跟踪。
3. 速度预测。

对应状态：

| 来源 | 底部框状态 |
|---|---|
| 重检得到 | `FRAME LOCKED` |
| LK跟踪得到 | `FRAME TRACKED` |
| 速度预测得到 | `FRAME PREDICT` |
| 没有有效角点 | `FRAME LOST` |

### 5.3 靶心状态

靶心状态由拟合和卡尔曼共同决定：

| 状态 | 含义 |
|---|---|
| `TARGET ACQUIRING` | 首次得到高置信靶心，正在等待第二帧确认 |
| `TARGET LOCKED` | 连续确认后的高置信靶心 |
| `LOW CONF` | 有靶心拟合结果，但 RMS 过高或置信不足 |
| `FRAME CENTER` | 靶纸有效但靶心拟合失败，使用靶纸几何中心 |
| `PREDICTING` | 靶心短时丢失，使用卡尔曼预测 |
| `TARGET NOT FOUND` | 靶纸和靶心都不可用 |

“靶纸有效”与“靶心锁定”是两个独立概念。

例如靶纸四角已经找到，但红环没有拟合成功，此时仍是有效靶纸，可以显示橙色几何中心，但不能发送为绿色高置信靶心。

### 5.4 本项目源码中的状态变量关系

在 `app.py::main()` 中，状态主要分为四组：

```python
# 靶框跟踪
corner_mode
corners
corners_tracked
tracking_roi

# 靶心视觉测量
center_rectified
center_camera
fit_status
fit_rms

# 靶心确认
target_status
target_confirmed
target_valid_hits
target_confirm_misses

# 串口和恢复
serial_target_point
lost_full_search_misses
```

`TargetCornerTracker` 另有独立数据：

```python
previous_gray          # 上一帧跟踪缩放灰度图
previous_points        # 上一帧 LK 特征点
corners                # 缩放坐标中的跟踪四角
predicted_corners      # 预测四角
corner_velocity        # 四角速度
pending_corners        # 待连续确认的候选
pending_hits           # 候选连续一致次数
frames_since_detection # 上次完整重检后的帧数
```

这表示程序同时存在“本帧状态”和“跨帧状态”，不能只看一帧变量：

```text
本帧 corners == None
  不代表 tracker 永久丢失
  它可能正在盲预测或等待局部重检

本帧 fit_status == OK
  也不代表立即变成串口锁定
  它还要通过 target_valid_hits >= 2 确认
```

---

## 6. 第一步：读取图像和补光

### 6.1 从摄像头到 NumPy 数组

摄像头返回的是 Maix 图像对象：

```python
img = cam.read()
```

它再被转换为 OpenCV 使用的数组：

```python
frame = image.image2cv(
    img,
    ensure_bgr=False,
    copy=False,
)
```

`copy=False` 表示尽量不复制图像，以节省内存和 CPU。

转换后的形状可以理解为：

```text
frame[y, x] = [B, G, R]
```

注意不是 `[R,G,B]`。

### 6.2 补光逻辑

补光逻辑位于 `vision/lighting.py`。

如果补光灯还没有开启，程序读取画面中心区域亮度：

```python
亮度 = 0.299 × R + 0.587 × G + 0.114 × B
```

亮度低于阈值时打开补光灯：

```text
FILL_LIGHT_ON_THRESHOLD = 0
```

当前实现中补光灯一旦开启，会保持开启，不会因画面亮度恢复而自动关闭。

补光灯主要解决远距离靶子或低照度下红环太暗的问题。

### 6.3 为什么补光前要先锁存状态

补光灯本身的控制速度远低于图像处理帧率。如果每帧都重新判断，灯和亮度可能来回切换。

当前代码使用简单的锁存方式：

```text
没有开启且中心亮度低 -> 开启
已经开启 -> 不再重复亮度判断
```

这是硬件控制中的“迟滞/锁存”思想。

---

## 7. 第二步：寻找靶纸外框

靶纸外框检测在 `detect_target_corners()` 中实现。

目标是找到一个：

- 四边形
- 凸形
- 接近矩形或透视后的矩形
- 外边为黑色
- 内部相对干净
- 比例接近 A4

### 7.1 为什么先下采样

原图是 `640×480`。直接在原图上进行轮廓拟合比较慢。

程序先缩小图像：

```text
正常重检：FRAME_DETECT_SCALE = 0.35
快速重检：FRAME_FAST_DETECT_SCALE = 0.30
```

例如正常重检尺寸为：

```text
宽度：640 × 0.35 ≈ 224
高度：480 × 0.35 ≈ 168
```

缩小后再缩放回原图坐标。

优点：

- 图像像素数减少约三分之二以上。
- 轮廓处理更快。
- 对轻微细节噪声更鲁棒。

缺点：

- 很远的小靶框可能损失细节。
- 因此远距靶框禁用快速下采样，使用正常分辨率。

### 7.2 黑色掩膜

第一种方法是 HSV 黑色掩膜：

```python
hsv = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2HSV)
black_mask = cv2.inRange(hsv, FRAME_HSV_LOW, FRAME_HSV_HIGH)
```

掩膜输出中：

```text
白色：可能是黑框
黑色：不是候选框
```

由于纸张也可能偏暗、桌面暗处也可能偏暗，程序不能只认掩膜，还要进行轮廓几何检查。

### 7.3 灰度 Otsu 回退

HSV 检测失败时，程序尝试灰度 Otsu：

```text
灰度图 -> 自动选择一个亮度阈值 -> 分成黑白两部分
```

Otsu 不需要手动设置黑色阈值，它尝试寻找使前景和背景亮度差异最大的阈值。

流程是：

```text
HSV 没找到候选
  -> 转成灰度图
  -> 反色二值化
  -> 再寻找轮廓
```

Otsu 适合作为回退，不一定比 HSV 更准确。

### 7.4 查找轮廓

掩膜经过形态学闭运算后：

```python
cv2.findContours(
    mask,
    cv2.RETR_LIST,
    cv2.CHAIN_APPROX_SIMPLE,
)
```

`RETR_LIST` 表示列出轮廓，不需要建立轮廓的父子层级。

`CHAIN_APPROX_SIMPLE` 表示压缩轮廓，只保留关键边界点，不保留每条直线上所有冗余像素。

例如一条水平直线可能只保留端点：

```text
原始轮廓：100 个点
压缩后：  2 个点
```

这样后续近似和拟合更快。

### 7.5 本项目源码中的检测流水线

在 `vision/target_frame.py` 中，`detect_target_corners()` 的实际处理顺序是：

```text
入口：roi_frame + 可选 reference_corners + fast 标志
  -> 快速标志决定 0.30 或 0.35 缩放
  -> analysis_frame = cv2.resize(roi_frame, ...)
  -> hsv = cv2.cvtColor(..., COLOR_BGR2HSV)
  -> hsv_mask = cv2.inRange(hsv, FRAME_HSV_LOW, FRAME_HSV_HIGH)
  -> find_candidates(hsv_mask)
       -> morphologyEx(mask, MORPH_CLOSE, FRAME_CLOSE_KERNEL, iterations=2)
       -> findContours(..., RETR_LIST, CHAIN_APPROX_SIMPLE)
       -> 逐轮廓检查边界、面积和近似点数
       -> 通过的候选进入去重、边拟合和质量检查
  -> HSV 候选为空时执行灰度 Otsu
  -> Otsu 仍为空时尝试亮色靶纸轮廓阈值 160
  -> 亮色轮廓仍为空时尝试固定灰度暗色阈值 140
  -> reference_corners 有效时切换到几何一致候选选择
  -> 将 analysis_size 坐标乘回原图比例
  -> 返回 (corners, black_mask)
```

先看入口上下文。`app.py` 把完整相机帧切成 `roi_frame` 后调用：

```python
corners, _ = detect_target_corners(
    roi_frame,
    reference_corners,
    fast=corner_tracker.is_active and not active_far,
)
```

其中：

- `roi_frame` 来自 `tracking_roi`，不是未裁剪的完整 640×480。
- `reference_corners` 是上一时刻四角；进入预测状态时会故意传 `None`。
- `fast=True` 只代表已有正常跟踪且不是远距时使用 `0.30` 缩放。
- 函数返回的坐标仍是局部 ROI 坐标，`app.py` 最后加回 `detect_x1/detect_y1`。

下一步的缩放是可测量的。假设跟踪局部区域是 `240×240`：

```text
normal: 240×240×0.35≈84×84分析图
fast  : 240×240×0.30≈72×72分析图
```

这时不是逐像素从原图多次找特征，而是先把局部图降采样，再在约 84×84 或 72×72 图中跑轮廓。远距模式调用完整 normal 分支，不走快速下采样。

代码首先只使用 HSV；只有 `find_candidates(hsv_mask)` 的候选为空时才执行灰度 Otsu，而不是同时执行两套完整流程。这个串行回退顺序直接影响耗时：

```text
HSV 成功 -> 不执行灰度转换和第二次轮廓搜索
HSV 失败 -> 再执行灰度转换、Otsu、第二次轮廓搜索
HSV 和 Otsu 都失败 -> 返回 None
```

因此日志里的 `target_frame_ms` 会在“部分出画、HSV 失败、进入 Otsu”时突然显著增大，不能只看最终是否找到候选。

轮廓初筛不是只有面积门槛。代码按顺序执行：

```python
x, y, width, height = cv2.boundingRect(contour)

# 轮廓不能接触 analysis 图边界
if x <= 1 or y <= 1 or x+width >= image_width-1 or y+height >= image_height-1:
    continue

# 轮廓面积至少占分析图面积的 1%
if cv2.contourArea(contour) < image_area * FRAME_MIN_AREA_RATIO:
    continue

# 周长有效且近似后恰好为凸四边形
```

边界轮廓之所以被排除，是因为目标只在局部图边缘部分可见时无法区分完整外框和图像裁剪边缘。代码宁可失去一个候选，也不把裁剪边界误当靶纸边。

候选分数是：

```text
score =
    1000 × edge_quality
    + 120 × quad_area / image_area
    - 25 × interior_dark_ratio
```

对应源码中的：

```python
1000.0 * quality
+ quad_area / float(image_area) * 120.0
- interior_ratio * 25.0
```

这里 `quality` 来自 `edge_ratio - 0.45×inner_ratio - 0.15×interior_ratio`，不是概率。具体候选排序先看边缘质量，再看面积比例，最后扣除内部暗像素。

每个轮廓只尝试第一个恰好近似成凸四边形的 epsilon 版本，因此同一轮廓不会重复生成多个独立候选。

---

## 8. 第三步：裁剪、缩放和 ROI 有什么作用

### 8.1 裁剪

主循环先确定检测区域：

```python
roi_frame = frame[
    detect_y1:detect_y2,
    detect_x1:detect_x2
]
```

只有 ROI 内的像素参与靶框轮廓检测。

这样做的好处是：

- 远离靶框的桌面、人物和显示器不会干扰轮廓。
- 不需要频繁处理完整画面。
- 在远距离时可以减少误检测。

### 8.2 ROI 来源

ROI 有三种来源：

1. 上一帧的跟踪 ROI。
2. 当前预测框外围扩大后的 ROI。
3. 完整画面。

普通跟踪时：

```text
tracking_roi = 靶纸附近加上边距
```

预测状态时：

```text
预测框中心
  -> 根据红环锚点平移
  -> 上下左右扩展 60%
  -> 限制在画面内
```

最小尺寸为：

```text
TRACKING_ROI_MIN_WIDTH  = 240
TRACKING_ROI_MIN_HEIGHT = 240
```

即使靶纸很小，也至少搜索约 `240×240` 区域。

### 8.3 为什么丢失后不立即全图搜索

远距离或部分出画时，一帧没有找到靶框不代表靶子真的消失了。

之前修复前的直接全图行为容易出现：

```text
局部框有一帧漏检
  -> 跳到全图
  -> 误检测了背景矩形
  -> 靶框瞬间跳变
  -> 下帧又回到局部框
```

当前逻辑在丢失状态中：

```text
先保留局部 ROI
连续 6 次无法恢复
  -> 才允许全图搜索
```

这是一种“反跳变”缓冲。

### 8.4 本项目源码中的 ROI 实现

主循环使用：

```python
tracking_roi = (
    x1,
    y1,
    x2,
    y2,
)
```

普通跟踪时，`tracking_roi` 由 `get_tracking_roi()` 根据靶框和靶心生成；预测状态时，`TargetCornerTracker.get_redetection_roi()` 再增加约 `60%` 边距。

坐标裁剪和回坐标偏移位于 `app.py`：

```python
roi_frame = frame[y1:y2, x1:x2]

# 在小图中得到的角点：
corners[:, 0] += detect_x1
corners[:, 1] += detect_y1
```

丢失计数器是：

```python
lost_full_search_misses
```

当重检失败且不是预测状态时：

```python
lost_full_search_misses += 1
if lost_full_search_misses >= LOST_FULL_SEARCH_MISSES:
    tracking_roi = (0, 0, CAMERA_WIDTH, CAMERA_HEIGHT)
```

只要重新得到有效角点，就执行：

```python
lost_full_search_misses = 0
```

下面把这段源码在一次漏检中的数据变化串起来：

```text
第 N 帧：
    tracking_roi = 上一帧局部 ROI
    detect_corners = needs_redetection(frame_count)
    detect_target_corners(roi_frame, reference_corners) 返回 None

第 N 帧分支：
    detect_corners=True
    not corner_tracker.is_predicted=True
    lost_full_search_misses += 1

第 N+1 帧：
    仍使用旧 tracking_roi
    因为计数不到 6，本帧不会把 tracking_roi 改成全画面

第 N+6 帧：
    计数达到 LOST_FULL_SEARCH_MISSES
    tracking_roi = (0,0,640,480)
```

预测状态特殊处理：`get_redetection_roi()` 不等于普通的 `tracking_roi`，它从预测框和可选锚点生成更大的搜索区，并且不会在局部搜索失败时立即将普通 `tracking_roi` 改成全图。

假设当前靶框：

```text
左右边界：240 px,400 px
上下边界：220 px,370 px
靶心：320 px,295 px
```

普通 `get_tracking_roi()` 中：

```text
左边距离 = 80
右边距离 = 80
宽度基础 = 2×80×1.25 = 200
宽度实际 = max(240,200) = 240

上边距离 = 75
下边距离 = 75
高度基础 = 2×75×1.25 = 187.5
高度实际 = max(240,187.5) = 240
```

因此本例得到约 `240×240` 的局部 ROI，而不是框本身的 `160×150` 大小。

预测状态有额外扩展：

```text
target_width = 160
target_height = 150
roi_width = max(240,160×1.60)=256
roi_height = max(240,150×1.60)=240
```

这个例子说明，局部搜索不是只跟贴靶框本身，而是在靶框中心附近预留运动空间。

---

## 9. 第四步：从轮廓得到靶纸四角

轮廓查找后，每个轮廓会尝试多个近似比例：

```python
[0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
```

这些数表示轮廓多边形近似允许多少误差。

例如边界本来有很多锯齿点，近似算法会把小锯齿合并成直线。

只有近似后：

```text
点数恰好为 4
四边形为凸形
面积足够大
比例接近靶纸
边缘质量足够高
```

才成为候选。

### 9.1 四角排序

候选轮廓不一定按左上、右上、右下、左下排列。

程序通过坐标和与差排序：

```text
左上：x + y 最小
右下：x + y 最大
右上：x - y 最大
左下：x - y 最小
```

排序后得到：

```text
corners = [
    [左上],
    [右上],
    [右下],
    [左下],
]
```

### 9.2 为什么要去重

同一个靶框可能在多个轮廓层级、多个 epsilon 下重复出现。

去重逻辑比较：

- 候选中心是否相近。
- 候选最大角点位移是否相近。
- 候选面积比例是否接近。

默认中心容差是 `6 px`，角点容差是 `12 px`，面积比例允许：

```text
0.75 到 1.33
```

重复候选只保留一个，避免后续选择混乱。

### 9.3 本项目源码中的候选去重和参考选择

`_deduplicate_frame_candidates()` 使用的判断是：

```text
中心偏移 <= 6 px
最大角点偏移 <= 12 px
面积比在 0.75 到 1.33
```

候选按分数降序排列后逐个保留；只要和已保留候选足够相似，就跳过重复项。

当已有参考框时，`detect_target_corners()` 先把候选缩放回原图坐标，再检查：

```text
candidate_area / reference_area 在 0.65 到 1.55
候选中心偏移小于 max(100 px, sqrt(reference_area)×0.45)
```

通过筛选的候选使用：

```text
combined_score =
    center_shift
    + 0.25×corner_shift
    + abs(area_ratio-1)×sqrt(reference_area)
```

此时选择分数最小的候选，而不是最高几何分数。

如果没有稳定参考候选，代码会放弃参考筛选，回到原来的最高分候选选择。

---

## 10. 第五步：候选框质量检查

只找到四边形还不够，程序还检查比例和边缘质量。

### 10.1 靶纸比例

A4 靶纸有宽高比约为：

```text
210 / 297
```

代码允许宽边和高边互换，因为摄像头可能横向或纵向识别。

首先计算四条边：

```text
edge0 = 上边
edge1 = 右边
edge2 = 下边
edge3 = 左边
```

再取平均：

```text
average_width  = (上边 + 下边) / 2
average_height = (左边 + 右边) / 2
```

测量比例为：

```text
measured_aspect =
    max(平均宽, 平均高)
    /
    min(平均宽, 平均高)
```

允许基础误差：

```text
FRAME_ASPECT_TOLERANCE = 0.25
FRAME_ASPECT_WIDE_TOLERANCE = 0.28
```

用途：

- 排除明显不是靶纸的长条。
- 允许透视导致的宽边或高边变化。
- 不要求完美 A4 比例。

### 10.2 外边是黑色吗

程序沿四条边采样：

- 在边界上采样。
- 在边界左右偏移采样。
- 向靶纸内部采样。

计算：

```text
edge_ratio = 黑色边缘采样点 / 所有边缘采样点
inner_ratio = 四边形内部的暗像素比例
interior_ratio = 整个候选内部的暗像素比例
```

综合质量：

```text
quality =
    edge_ratio
    - 0.45 × inner_ratio
    - 0.15 × interior_ratio
```

候选至少满足：

```text
edge_ratio >= 0.38
inner_ratio <= 0.72
quality >= -0.05
```

通俗理解：

> 外边应该明显黑，靶纸内部可以有红环和文字，但不能整块都是暗色。

### 10.3 为什么远距更容易误判

远距靶框的边很短、像素少、模糊：

- 每条边的黑色采样点更少。
- 桌面暗色可能被误当成黑框。
- 部分出画时可能只剩三条边。
- 缩小图像后边缘锯齿更明显。

因此远距模式比近距模式使用：

- 更稳定的候选确认。
- 更宽松的面积变化。
- 更严格的首次锁定。
- 正常分辨率重检，不使用快速下采样。

---

## 11. 第六步：亚像素边缘修正

候选四角来自轮廓近似，可能偏差几个像素。

程序尝试用边缘像素重新拟合四条直线：

```text
四条候选边
  -> 每条边采样附近黑色像素
  -> cv2.fitLine()拟合直线
  -> 两条相邻直线求交点
  -> 得到修正后的四角
```

### 11.1 为什么叫亚像素

图像边缘在实际坐标中仍是整数像素。

拟合直线后求交点可以得到非整数坐标，例如：

```text
(235.3337, 368.7980)
```

这比直接使用轮廓整数角点更平滑。

### 11.2 修正框不能太离谱

修正后框必须满足：

- 四角仍为有限值。
- 四角仍为凸四边形。
- 修正面积与原面积比在 `0.75～1.25`。
- 最大角点位移不能超过：

```text
max(25 px, sqrt(原面积) × 0.12)
```

否则放弃修正，继续使用原轮廓候选。

这能防止噪声把四角拉到完全错误的位置。

### 11.3 本项目源码中的直线拟合实现

`_fit_quad_edge_lines(mask, quad)` 对每条边执行：

```text
沿边取 12 到 17 个采样位置
  -> 在边的法线方向采样 ±3 px 附近的 5 个位置
  -> 收集落在黑色掩膜上的像素
  -> cv2.fitLine(..., cv2.DIST_L2, ...)
  -> 转成直线方程 a×x+b×y+c=0
```

相邻直线交点使用：

```text
denominator = a1*b2-a2*b1
x = (b1*c2-b2*c1)/denominator
y = (a2*c1-a1*c2)/denominator
```

修正后还执行：

```python
order_points(refined)
cv2.isContourConvex(...)
refined_area / original_area
np.max(np.linalg.norm(refined - quad, axis=1))
```

修正失败时返回 `None`，主流程继续使用未修正轮廓，而不是让异常交点进入透视变换。

---

## 12. 第七步：用 LK 光流跟踪四角

静止画面或摄像头缓慢移动时，不需要每帧都重新做黑框轮廓检测。

程序使用 LK 光流跟踪四角附近的特征点。

### 12.1 什么是特征点

特征点是图像中容易识别的位置，例如：

- 黑白交界
- 角点
- 文字边缘
- 靶纸边缘纹理

LK 光流解决的问题是：

> 上一帧的某个像素点，在这一帧中跑到哪里了？

### 12.2 特征点从哪里提取

正常模式下，`TargetCornerTracker` 最多提取：

```text
CORNER_TRACK_MAX_FEATURES = 24
```

优先在靶纸边框附近提取。

如果边缘特征不足，回退到整个靶纸框内提取。

近距模式至少保留：

```text
CORNER_TRACK_MIN_FEATURES = 12
```

低纹理近距靶框允许降到：

```text
CORNER_TRACK_LOW_TEXTURE_MIN_FEATURES = 8
```

远距模式至少保留：

```text
FAR_CORNER_TRACK_MIN_FEATURES = 6
```

原因是远距靶框边框较短，实际可用角点特征天然更少。

### 12.3 LK 光流为什么要找很多点

只跟踪一个点容易受影子、文字或反光影响。

跟踪很多点后：

1. 计算每个点位移。
2. 大部分点朝同一方向移动。
3. 少量异常点被视为噪声。

程序使用：

- 前向 LK 光流。
- RANSAC 找特征对应关系。
- 单应矩阵把上一帧四角投影到当前帧。

### 12.4 RANSAC 是什么

RANSAC 是“随机猜测并找最多支持者”的方法。

假设特征点位移关系是：

```text
上一帧特征点 -> 当前帧特征点
```

随机选择少量点计算变换，然后检查有多少点符合这个变换。

符合最多的变换被保留。

通俗理解：

> 大部分特征点都同意这个平移或透视变化，少数跑偏的点不影响最终结果。

### 12.5 内点比例

有效特征中符合单应矩阵的比例称为内点比例。

近距正常模式要求至少：

```text
75%
```

远距模式要求至少：

```text
80%
```

例如：

```text
12 个有效特征
9 个符合变换
内点比例 = 9 / 12 = 75%
```

远距模式要求 10 个左右特征符合，精确比例会因实际特征数变化。

### 12.6 新四角面积检查

摄像头远近变化时，靶框面积会变化。

程序检查：

```text
area_ratio = 当前框面积 / 上一帧框面积
```

近距正常模式：

```text
0.85 <= area_ratio <= 1.15
```

远距模式：

```text
0.75 <= area_ratio <= 1.25
```

远距模式允许更大变化，因为远距离时一个像素误差会被放大成较大的相对面积误差。

### 12.7 新四角位移检查

一个角点相对于上一帧的位移不能超过：

```text
max(
  远距/近距配置的像素位移上限,
  靶框对角线 × 0.35
)
```

其中角点位移上限：

- 近距：`18 px × 0.25 = 4.5 px` 在跟踪灰度图尺度下。
- 远距：`10 px × 0.25 = 2.5 px` 在跟踪灰度图尺度下。

实际位移限制还会受靶框对角线影响。

### 12.8 平滑还是直接接管

上一帧位置记作 `P1`，当前 LK 位置记作 `P2`。

若位移很小：

```text
P_new = 0.85 × P2 + 0.15 × P1
```

`0.85` 来自：

```python
CORNER_TRACK_SMOOTH_ALPHA = 0.85
```

这会抑制抖动。

若位移超过 `1 px` 且符合速度预测：

```text
P_new = P2
```

这样避免目标快速移动时持续落后。

### 12.9 本项目源码中的 LK 数据与流程

跟踪器把 LK 数据保存在缩放坐标系。假设当前原图角点是 `(320,240)`，缩放后会变成约 `(80,60)`：

```python
candidate_corners = corners.astype(np.float32) * CORNER_TRACK_SCALE
gray = self._prepare_gray(frame)       # 原图缩放到 25%
```

跨帧仍必须保持同一坐标系：

```text
previous_gray.shape
previous_points
corners
previous_corners
```

所有点都在 `0.25` 图中；只有在返回 `app.py` 时才除以缩放比例。

`TargetCornerTracker.update()` 不是只调用一次 LK 就结束，而是完整执行下面的接力：

```text
输入
  previous_gray
  previous_points
  corners

第一步：calcOpticalFlowPyrLK
  删除 forward_status == 0 的特征
  删除非有限坐标

第二步：有效特征不足
  return self._tracking_failed(gray)

第三步：findHomography(previous_valid, current_valid, RANSAC, 3.0)
  得到 homography 和 inlier_mask

第四步：几何支撑检查
  inner_hull = convexHull(inliers)
  support_ratio = inner_hull_area / previous_frame_area

第五步：perspectiveTransform(previous_corners, homography)
  得到 current_corners

第六步：逐项验证
  finite
  convex
  area_ratio
  corner_shift
  near_edge + velocity prediction

第七步：更新状态
  previous_gray = 当前 gray
  previous_points = current_valid 或刷新特征
  corners = 接受后的四角
  predicted_corners = 同一四角
  frames_since_detection += 1
```

关键数值分支如下：

```text
near 边界内点比例低于 75%：近距进入 _tracking_failed
远距内点比例低于 80%：远距进入 _tracking_failed
新旧面积比小于 0.85 或大于 1.15：近距失败
远距面积比小于 0.75 或大于 1.25：远距失败
最大角点位移超过限值：失败
特征支撑比例低于 1%：近距失败
特征支撑比例低于 0.5%：远距失败
```

特征支撑比例不是普通特征数量。假设旧靶框面积为 `16000` 缩放像素平方，内点凸包面积只有 `100`：

```text
support_ratio = 100/16000 = 0.00625
```

近距要求 `>=0.01`，该帧会失败；远距要求 `>=0.005`，该帧还会通过。这正是远距模式保留更少特征时的差异化实现。

特征提取使用：

```python
cv2.goodFeaturesToTrack(
    gray,
    maxCorners=24,
    qualityLevel=0.01,
    minDistance=5,
    mask=border_mask_or_full_mask,
    blockSize=5,
)
```

边缘特征不足时，代码将掩膜填成整个框，再执行第二次 `goodFeaturesToTrack()`。只有第二次特征仍不足时才不建立或更新正常跟踪。

在 `initialize()` 中，若候选不是远距且没有旧框，会先进入首次确认：

```text
pending_hits=1，第一帧不初始化
候选偏移仍在 18×0.25 范围内，pending_hits=2
达到 CORNER_TRACK_REJECTED_FRAMES=2 才提取特征并初始化
```

远距候选要求 `pending_hits=3`，且对候选稳定位移使用 `FAR_CORNER_TRACK_MAX_SHIFT=10×0.25`。

---

## 13. 第八步：光流失败时如何预测

不是每一帧都会得到可靠的 LK 特征。

LK 失败后不会立刻显示靶框丢失，而是进入预测状态。

### 13.1 速度预测

角点速度记作：

```text
velocity = 0.70 × 当前位移 + 0.30 × 旧速度
```

第一次失败时：

```text
下一帧四角 = 当前四角 + velocity
```

每帧速度衰减为原来的 `90%`：

```text
new_velocity = old_velocity × 0.90
```

这样预测不会无限加速。

但速度衰减过快时会落后，所以可见特征预测分支优先修正速度。

### 13.2 可见特征预测

预测状态下仍然尝试 LK 特征：

1. 读取上一帧灰度特征点。
2. 跟踪到当前帧。
3. 计算所有有效特征位移。
4. 位移取中位数，得到框整体位移。
5. 剔除偏离中位数的异常点。
6. 至少保留足够内点。
7. 四角平移并检查仍在画面内。

位移中位数比平均数更稳健，因为异常特征不会影响中位数。

例如位移：

```text
[2, 2, 3, 2, 40]
```

平均位移约为 `9.8`，会被噪声拉偏；

中位位移为 `2`，更接近真实运动。

### 13.3 盲预测

如果没有足够可见特征，程序进入盲预测：

```text
按速度外推四角
  -> 不再更新特征位置
  -> 每帧衰减速度
  -> 周期性重新检测黑框
```

连续 8 帧没有可见特征时：

```text
corner_velocity = 0
```

四角停止外推，只等待周期重检。

### 13.4 完全离画

如果预测框完全离开画面：

- 稍微离画：继续记入离画帧数。
- 离画超过 24 帧：清空跟踪器。
- 清空后：重新全图或局部搜索。

这是防止程序无限跟踪已经不存在的旧靶框。

### 13.5 红环锚点

预测状态下，程序可在原图中低成本寻找红环：

```text
原图缩小到 50%
  -> 红色通道减去蓝绿最大值
  -> 提取红色候选
  -> 拟合椭圆
  -> 聚类候选中心
  -> 至少 3 个候选属于同一中心
```

红环锚点只用于：

- 平移预测框 ROI。
- 修正预测框中心。
- 提高周期重检成功率。

锚点修正量不能超过：

```text
CORNER_TRACK_CENTER_ANCHOR_MAX_CORRECTION_PX = 180
```

否则视为异常不使用。

### 13.6 本项目源码中的预测实现

预测状态由 `predicted_frames>0` 判断。进入该分支后，`TargetCornerTracker.update()` 不再走普通 LK 分支，而是优先执行：

```python
if self.is_predicted:
    if self._update_prediction_from_visible_features(gray):
        ...
    predicted = self._tracking_failed(gray)
```

可见特征分支的完整源码上下文是：

```text
previous_gray / previous_points
  -> calcOpticalFlowPyrLK(gray)
  -> valid = forward_status != 0、有限、坐标在画面内
  -> displacement = current_valid - previous_valid
  -> median_delta = 中位特征位移
  -> residual = ||displacement-median_delta||
  -> MAD 内点筛选
  -> delta = median(displacement[inliers])
  -> predicted_corners = corners + delta
  -> predicted_corners 必须与画面相交
  -> 内点至少在四边形内占一定比例
  -> 更新 corner_velocity 和 previous_points
```

异常位移筛选不是硬编码固定阈值，而是根据本帧特征残差动态计算：

```text
median_residual
MAD = median(|residual-median_residual|)
threshold = max(
    0.75,
    median_residual + 3×1.4826×MAD
)
```

假设特征位移残差中位数为 `0.8 px`，MAD 为 `0.4 px`：

```text
threshold = max(0.75, 0.8+3×1.4826×0.4)
          = max(0.75,2.579)
          = 2.579 px
```

残差超过 `2.579 px` 的特征不会进入内点。位移取中位数后得到：

```python
predicted_corners = self.corners + delta
```

可见特征预测成功后，源码把下一帧可用点保留为：

```text
visible_inliers
或不足时刷新四边形边缘/框内特征
```

并同时更新：

```python
self.corners = corrected_corners
self.predicted_corners = corrected_corners.copy()
self.corner_velocity = velocity
self.previous_gray = gray
self.previous_points = visible_points
```

可见特征预测失败时进入 `_tracking_failed(gray)`。盲预测的源码是：

```python
corner_velocity *= 0.90
predicted_corners = predicted_corners + corner_velocity
predicted_frames += 1
blind_prediction_frames += 1
```

但盲预测前，代码先检查预测框是否仍在画面内：

```text
完全离画
  -> offscreen_predicted_frames += 1
  -> 达到 24+帧时 clear()

仍有交叠
  -> offscreen_predicted_frames=0
  -> 继续保存四角
```

连续盲预测达到 `CORNER_TRACK_VISIBLE_BLIND_FRAMES=8` 后，代码把速度置零；此后预测框不再主动移动，只等重检恢复。

预测锚点 `_apply_prediction_center_anchor()` 不是直接把四角等于红环中心，而是：

```text
红环锚点
  -> 减去预测框几何中心
  -> 得到平移 correction
  -> correction 范围在 0.5～180 px
  -> 平移后的四角仍需与画面相交
  -> 同时平移 previous_points
  -> correction >12 px 时将速度乘 0.70
```

---

## 14. 第九步：远距离靶框为何需要独立模式

远距离靶框面积占画面比例较小：

```text
target_area_ratio <= FAR_TARGET_AREA_RATIO
```

当前阈值：

```text
FAR_TARGET_AREA_RATIO = 0.08
```

即靶框面积不超过画面面积的 8% 时进入远距逻辑。

### 14.1 远距模式与近距模式的区别

| 项目 | 近距模式 | 远距模式 |
|---|---:|---:|
| 至少 LK 特征 | 12 | 6 |
| 首次候选确认帧数 | 2 | 3 |
| 最大角点位移 | 18 px 配置 | 10 px 配置 |
| 允许面积变化 | 0.85～1.15 | 0.75～1.25 |
| 快速下采样重检 | 允许 | 不使用 |
| 丢失后局部重检 | 每 6 帧 | 每 3 帧 |

### 14.2 为什么远距不能只降低特征门槛

特征少时确实需要降低门槛，但同时不能把所有几何要求都放宽，否则误背景矩形会被接受。

远距模式采用的策略是：

```text
特征允许更少
面积变化允许更大
角点位移限制更严格
候选需要连续确认更久
重检使用正常分辨率
丢失后延迟全图搜索
```

这是针对远距的一组组合策略，而不是单独调整一个阈值。

### 14.3 跳变抑制的完整链路

远距跳变抑制包括：

```text
小框候选需要连续 3 帧确认
  -> 候选几何不一致时进入 pending
  -> pending 被其他候选打断时重新计数
  -> 无效帧不立即清空旧框
  -> 丢失后先保留局部 ROI
  -> 6 次局部重检失败才允许全图搜索
  -> 远距目标每 3 帧尝试一次局部重检
```

这样可以避免一帧外框偏差直接造成锁定框跳到另一块矩形。

### 14.4 本项目源码中的远距接管逻辑

`TargetCornerTracker.is_far_target()` 和初始化候选面积都使用相同原理：

```python
target_area / (track_width × track_height) <= 0.08
```

在 `initialize()` 中，远距候选首次锁定选择：

```python
rejected_frames = FAR_CORNER_TRACK_REJECTED_FRAMES  # 3
stable_shift_limit = FAR_CORNER_TRACK_MAX_SHIFT × 0.25
```

候选一致性使用四角中最大位移，而不是候选中心平均位移：

```python
np.max(
    np.linalg.norm(
        candidate_corners - pending_corners,
        axis=1,
    )
)
```

假设当前候选与上一候选差：

```text
左上：1 px
右上：2 px
右下：3 px
左下：2 px
max=3 px
```

在跟踪缩放坐标中，稳定门槛是：

```text
稳定位移 <= FAR_CORNER_TRACK_MAX_SHIFT × 0.25
            <= 10 × 0.25
            <= 2.5 px
```

因此候选四角的最大位移必须小于等于 2.5 缩放像素；换回原图约为 10 px。远距候选连续出现 3 次才真正开始提取 LK 特征并进入跟踪。

已有旧框时，`initialize()` 会额外计算：

```python
old_area
candidate_area
area_ratio = candidate_area / old_area
corner_shift = max(norm(candidate_corners - self.corners))

velocity_prediction_error =
    max(norm(candidate_corners - (self.corners + self.corner_velocity)))
```

远距模式的接管条件：

```text
几何一致：0.75 <= area_ratio <= 1.25
运动一致：velocity_prediction_error <= 2.5 缩放像素
角点位移：max_shift=10 原图 px 时按 0.25 缩放后检查
正常 LK：内点比例 >=80%
特征支撑：内点凸包面积 >=旧靶框面积的0.5%
```

一旦候选几何或位移异常，代码不会立即覆盖旧框，而是进入相同 `pending_corners/pending_hits` 分支：

```text
candidate 与 pending 最大偏移 <=2.5
  -> pending_hits +=1

candidate 与 pending 最大偏移 >2.5
  -> pending_corners=新候选
  -> pending_hits=1

pending_hits达到3
  -> 接管 candidate
  -> 清空 pending
```

远距目标重检不走 `fast=True`，即不使用 `0.30` 快速分辨率；丢失状态通过 `FAR_LOST_DETECT_INTERVAL=3` 比普通丢失每 6 帧重检更频繁，且普通全图回退仍受 `LOST_FULL_SEARCH_MISSES=6` 限制。

---

## 15. 第十步：透视校正把歪图纸变正

找到四角后，程序生成透视矩阵：

```python
H = make_homography(corners)
```

### 15.1 如何决定校正图方向

程序比较靶框的上边和右边长度：

```text
top_edge   = 左上到右上距离
right_edge = 右上到右下距离
```

如果上边更长：

```text
左上 -> 校正图左下
右上 -> 校正图左上
右下 -> 校正图右上
左下 -> 校正图右下
```

如果右边更长：

```text
正常上方在校正图顶部
```

这样校正图不会因为摄像头方向不同而左右或上下颠倒。

### 15.2 执行校正

```python
rectified = cv2.warpPerspective(
    frame,
    H,
    (210, 297),
)
```

校正过程可以理解为：

```text
原图中的倾斜四边形
  -> 按 H 逐像素映射
  -> 输出固定的 210×297 图
```

校正图中的靶纸始终接近水平。

### 15.3 从校正图回到原图

靶心拟合得到校正图坐标 `(x_rect, y_rect)` 后：

```python
H_inv = np.linalg.inv(H)
original = cv2.perspectiveTransform(
    [[[x_rect, y_rect]]],
    H_inv,
)
```

得到原图坐标。

逆透视是必要的，因为串口、目标点和屏幕标记都使用原始摄像头坐标。

如果逆矩阵不可用或坐标不是有限值：

- 不发送校正图坐标。
- 尽量回退到靶纸几何中心。

### 15.4 本项目源码中的单应矩阵实现

`make_homography()` 使用原图四角和校正图目标点调用：

```python
cv2.getPerspectiveTransform(
    corners.astype(np.float32),
    dst_points,
)
```

项目没有缓存逆矩阵；`rectified_to_camera()` 在每次使用靶心坐标时执行：

```python
H_inv = np.linalg.inv(H)
original = cv2.perspectiveTransform(point, H_inv)
```

一次完整透视流的上下文是：

```text
corners（原图四角）
  -> make_homography(corners)
  -> H（原图到 210×297）
  -> rectify_image(frame,H)
  -> rectified（校正靶纸图）
  -> detect_target_center(rectified)
  -> center_rectified（校正图靶心）
  -> rectified_to_camera(center_rectified,H)
  -> center_camera（原图靶心）
```

在预测状态中没有执行 `rectify_image()` 和靶心拟合，源码直接执行：

```text
H
  -> target_frame_center_to_camera(H)
  -> 原图靶纸几何中心
  -> fit_status="frame center fallback"
```

这时不是视觉靶心，只是预测状态的框中心回退。

逆透视前还检查：

```python
center is not None
H is not None
np.isfinite(H).all()
np.linalg.inv(H) 未抛出 LinAlgError
H_inv 中无非有限值
输出坐标有限
```

任一失败返回 `None`。主循环随后把有效靶框回退到靶纸几何中心：

```python
target_frame_center_to_camera(H)
fit_status = "frame center fallback"
```

---

## 16. 第十一步：从校正图提取红色靶心

靶心检测在 `vision/target_center.py` 中实现。

### 16.1 首先缩放校正图

默认普通拟合缩放为：

```text
CENTER_DETECT_SCALE = 0.4
```

远距更强重试缩放为：

```text
FAR_CENTER_DETECT_SCALE = 0.55
```

普通缩放到约：

```text
84 × 119
```

远距重试缩放到约：

```text
116 × 163
```

为什么先缩小：

- 环轮廓处理更快。
- 像素噪声相对更均匀。
- 不需要逐像素搜索原始 `210×297` 图。

### 16.2 红色通道差值

对于每个像素：

```text
红差 = R - max(G, B)
```

例如：

```text
红色像素： [220, 30, 20]
红差 = 220 - max(30,20) = 190

灰色像素：[120,120,120]
红差 = 120 - 120 = 0

绿色像素：[20,220,30]
红差 = 20 - 220 = -200
```

负数会被阈值函数限制为不符合。

默认主掩膜：

```text
红差 >= 8
```

远距重试可降低到：

```text
红差阈值 3
红差阈值 1
```

阈值越低，捕获的红色越弱，但误检测也会增加。

### 16.3 形态学闭运算

掩膜后执行椭圆闭运算：

```python
cv2.MORPH_CLOSE
```

闭运算的作用：

- 填充小孔。
- 把断开的红环边缘连接起来。
- 去除一些孤立的小噪声点。

不能把闭运算理解为纯过滤，半径过大的核可能把红环细节过度填满。

### 16.4 本项目源码中的红色掩膜实现

`extract_red_mask()` 实际执行的是：

```python
red_excess = cv2.subtract(red, cv2.max(green, blue))
cv2.threshold(
    red_excess,
    red_excess_threshold,
    255,
    cv2.THRESH_BINARY,
)
cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    RED_CLOSE_KERNEL,
)
```

    `extract_red_mask()` 的完整上下文是：

    ```text
    输入
      rectified：210×297校正图
      red_excess_threshold：默认 8，远距重试可传 3 或 1

    提取
      B = rectified[:,:,0]
      G = rectified[:,:,1]
      R = rectified[:,:,2]
      red_excess = R - max(G,B)
      mask = red_excess >= threshold
      mask = MORPH_CLOSE(mask, RED_CLOSE_KERNEL, iterations=1)

    输出
      base_mask：0/255掩膜
      (scene_value, low_min_value, 0)：暗红附加信息占位
    ```

    例如远距工作图中某像素：

    ```text
    R=120,G=75,B=70
    red_excess=120-max(75,70)=45
    threshold=3时符合
    threshold=8时符合
    threshold=1时符合
    ```

    另一个更弱像素：

    ```text
    R=65,G=58,B=55
    red_excess=7
    threshold=8时不符合
    threshold=3时符合
    threshold=1时符合
    ```

    这解释了远距重试为何能从阈值 `8` 逐渐降到 `3`、再降到 `1`：阈值越低，弱红像素越容易进入掩膜，但场景红色噪声也会增加。

    暗红回退位于 `extract_dim_red_mask(process_image, base_mask)`。它只在主拟合没有可信结果时执行：

    ```python
    if center is None or rms is None or rms > FIT_RMS_WARNING_THRESHOLD:
        expanded_mask, low_light_candidate_count =
            extract_dim_red_mask(process_image, base_mask)
    ```

    暗红掩膜和正常掩膜合并后，不会立刻替换正常结果，而是再次执行完整 `fit_target_center()`。只有暗红 RMS 更优时才替换：

    ```text
    normal 无结果 -> 使用 expanded
    normal 有结果且 expanded RMS 更小 -> 使用 expanded
    expanded 仍无结果或 RMS 更差 -> 保留 normal
    ```

    掩膜提取是连续流程中的第一步；空掩膜不会立即抛出异常，而会进入轮廓拟合或像素兜底并返回失败原因。

---

## 17. 第十二步：多环拟合靶心

靶纸理论上有五个红环，半径为：

```text
23, 42, 62, 81, 100 px
```

实际靶子可能只完整显示部分环，但至少需要几个环才能联合拟合。

### 17.1 快速轮廓拟合

第一种拟合方法是轮廓拟合：

1. 在掩膜中找轮廓。
2. 排除点数少于 5 的轮廓。
3. 计算轮廓外接框平均半径。
4. 粗略匹配五个理论半径。
5. 使用 `cv2.fitEllipse()`拟合椭圆。
6. 检查椭圆长短轴比例。
7. 检查拟合半径误差。
8. 检查角度覆盖。

椭圆必须满足：

```text
长轴 / 短轴 <= 1.35
```

否则可能是红环被遮挡或轮廓形状不完整。

### 17.2 角度覆盖

如果只看到圆环右侧一点，虽然能拟合椭圆，圆心可能完全错误。

程序把圆周分成多个扇区，要求至少有六个扇区存在红色点。

例如：

```text
扇区 0: 有点
扇区 1: 有点
扇区 2: 无点
扇区 3: 有点
扇区 4: 有点
扇区 5: 有点
扇区 6: 无点
扇区 7: 有点
```

只有覆盖太少时拒绝。

### 17.3 五环共享圆心

五个环理论上共用一个圆心。

设各环拟合出的圆心是：

```text
C1, C2, C3, C4, C5
```

程序取中位数作为初始圆心：

```text
C_shared = median(C1, C2, C3, C4, C5)
```

中位数能抵抗一个环拟合错误。

然后检查：

```text
各环圆心与共享圆心的最大偏差
<= 8 px 或 RING_SEARCH_TOLERANCE
```

### 17.4 像素兜底拟合

轮廓方法失败时，程序使用像素兜底。

流程：

1. 找出掩膜中所有红色像素。
2. 用理论半径对像素分组。
3. 每个环最多取 80 个点。
4. 对每组执行椭圆拟合。
5. 统计共享圆心。
6. 检查扇区覆盖。
7. 检查拟合半径。
8. 检查靶心偏离靶纸中心是否过大。

像素兜底比轮廓方法慢，但能处理轮廓断裂或低反差情况。

### 17.5 联合圆心拟合

轮廓候选还可以做联合拟合：

> 各环圆周点同时参与，强制它们使用一个圆心。

通俗理解：

```text
单环拟合可能因为遮挡而偏
多环同时拟合可以互相约束
最终圆心是所有环共同支持的结果
```

联合拟合还检查相邻环间距：

```text
理论间距约为 19～20 px
```

相邻半径间距不能小于：

```text
12 × scale
```

这样可以避免把多个轮廓错误合并到同一个环。

### 17.6 靶心不能偏离太远

靶心相对于靶纸几何中心最多偏移：

```text
CENTER_MAX_OFFSET_PX = 25
```

即拟合出的靶心离靶纸中心超过 25 px 时不接受。

这个约束防止拟合把场景中的其他圆形当成靶心。

### 17.7 本项目源码中的轮廓和联合拟合实现

`fit_target_center()` 把轮廓候选按 5 个理论环分桶：

```python
candidates = [[] for _ in RING_RADII_PX]
```

函数的完整输入和输出上下文是：

```text
输入
  mask：红色掩膜
  scale_x：工作图宽度 / 校正图宽度
  scale_y：工作图高度 / 校正图高度

中间
  contours
  ellipse candidates
  5 个环候选桶
  selected ring candidates
  joint_circle_fit()

输出
  center：校正图坐标
  rms：校正图单位 RMS
  radii：校正图单位半径
  fit_status：OK 或失败原因
```

每个轮廓先由外接框平均半径粗筛，再用 `cv2.fitEllipse()` 得到椭圆中心和半径。候选的评分是：

```text
RMS / scale
+ 0.02 × 靶心到靶纸中心的距离
+ 0.05 × 半径误差
```

候选角度覆盖使用位掩码扇区方法，不调用逐点三角函数，速度比 `_fit_target_center_pixels()` 更快。

至少找到 4 个环候选后，代码取各环中心中位数，再调用 `joint_circle_fit()`。

联合拟合展开圆方程：

```text
(x-a)^2+(y-b)^2=r_i^2
```

未知量是：

```text
[a, b, q1, q2, ..., qi]
```

其中：

```text
qi = a^2+b^2-r_i^2
```

源码使用平移参考坐标和正则矩阵构建最小二乘方程，再通过 `np.linalg.solve(normal, values)` 求解。解奇异时回退到像素兜底。

像素兜底位于 `_fit_target_center_pixels()`；它先计算：

```text
distance_squared = dx^2+dy^2
```

再直接比较平方距离是否落在环的内外半径平方之间，避免逐像素开平方。

下面将一个轮廓候选从入口到输出完整串起来：

```text
contour
  -> 点数 <5：丢弃
  -> box_radius = (box_width+box_height)/4
  -> 与 5 个理论半径比较；误差大于 8×scale+1.5：丢弃
  -> cv2.fitEllipse(contour)
  -> 长短轴比 >1.35：丢弃
  -> 匹配理论环 ring_index
  -> 半径误差 >MAX_RADIUS_ERROR×scale：丢弃
  -> 圆心越界：丢弃
  -> 位掩码角度覆盖不到 6 个扇区：丢弃
  -> 加入 candidates[ring_index]
```

候选桶至少有 4 个环后：

```text
selected = 每个桶取 score 最小候选
center_array = median(各环 fitted center)
center_spread = max(norm(各环中心-center_array))/scale
center_spread>max(8,RING_SEARCH_TOLERANCE)：
    -> _fit_target_center_pixels()
```

通过初始圆心一致性检查后，`joint_circle_fit()` 执行：

```text
未知量 = [共享圆心x偏移,共享圆心y偏移,q1,...,qn]
normal 与 values 累加所有环完整轮廓点
np.linalg.solve(normal, values)
求出共享圆心和 fitted_radii
```

联合拟合后仍需通过：

```text
相邻半径间距>=12×scale
相邻半径间距与20×scale误差<=MAX_RADIUS_ERROR×scale
联合圆心与各轮廓中心偏差<=max(8,RING_SEARCH_TOLERANCE)
拟合半径与所选理论半径误差<=MAX_RADIUS_ERROR×scale
靶心到靶纸几何中心距离<=25 px
```

任一失败都会回退到像素兜底，而不是直接输出联合拟合点。

---

## 18. 第十三步：RMS 如何表达拟合好坏

RMS 是 Root Mean Square，即均方根误差。

对一个拟合圆来说，每个样本点到圆心的距离应接近理论半径。

残差：

```text
residual_i =
    点 i 到拟合圆心的距离
    - 该环理论或拟合半径
```

RMS：

```text
RMS =
    sqrt(
        Σ(residual_i²) / N
    )
```

示例：

```text
点1 残差 = 1 px
点2 残差 = 2 px
点3 残差 = 1 px
点4 残差 = 0 px

平方和 = 1 + 4 + 1 + 0 = 6
平均 = 6 / 4 = 1.5
RMS = sqrt(1.5) ≈ 1.225 px
```

RMS 越小，拟合越贴合。

警告阈值：

```text
FIT_RMS_WARNING_THRESHOLD = 5 px
```

含义：

- 小于等于 5 px：可能进入 `OK`。
- 大于 5 px：标记低置信或继续暗红/远距重试。

RMS 不是靶心到靶纸中心的距离。

- RMS 表示环是否贴合。
- 靶心偏离中心距离表示靶心是否合理。
- 二者需要同时考虑。

### 18.1 本项目源码中的 RMS 实现

轮廓拟合和像素兜底都使用源码中的：

```python
calculate_fit_rms(groups, center, radii, scale)
```

源码中的完整计算上下文是：

```text
groups：每个环对应的完整轮廓点或像素点
center：共享圆心
radii：每个环拟合半径

对每个环和每个点：
    dx=x-cx
    dy=y-cy
    distance=sqrt(dx²+dy²)
    residual=distance-radii[ring_index]
    square_error_sum += residual²

RMS=sqrt(square_error_sum/总点数)
```

源码在工作图缩放后调用：

```python
rms = calculate_fit_rms(...) / scale
```

把结果转换回校正图单位。

假设当前工作图平均缩放为 `0.4`，某拟合返回工作图 RMS 为 `2.0 px`：

```text
校正图 RMS=2.0/0.4=5.0 px
```

恰好等于 `FIT_RMS_WARNING_THRESHOLD=5.0` 时，代码仍会给出 `OK` 的基础拟合状态；超过则标为低置信。

像素兜底使用相同残差公式，但候选评分还增加靶心中心偏移：

```text
score = rms_full + 0.02×center_offset
```

因此候选不是只看 RMS 最小，也会轻微偏向靶纸几何中心。

---

## 19. 第十四步：暗红和远距离重试

### 19.1 暗红回退

正常红色掩膜失败或 RMS 过高时，程序尝试暗红 HSV。

暗红候选限制：

```text
饱和度 >= 30
亮度在 18～44
```

暗红掩膜和正常掩膜合并后再次拟合：

```text
if normal_result is None:
    use dim_red_result
elif dim_red_rms < normal_rms:
    use dim_red_result
else:
    keep normal_result
```

只有暗红候选数量大于零才尝试。

### 19.2 远距重试顺序

靶框面积占画面比例不超过 8% 时，主拟合低置信或失败后执行：

```text
1. 40% 工作分辨率，红差阈值 3
2. 55% 工作分辨率，红差阈值 3
3. 55% 工作分辨率，红差阈值 1
```

阈值越小，越容易捕获极淡的红环，但也越容易捕获场景中的红色噪声。

只要某次重试得到：

```python
fit_status == "OK"
```

后续重试立即停止。

### 19.3 靶心几何中心回退

若靶心找不到，但靶纸四角有效，程序使用靶纸几何中心：

```text
校正图中心
  -> (104.5, 148.0)
  -> 逆透视到原图
```

这会得到：

```text
FRAME CENTER
```

橙色几何中心不是绿色高置信靶心，不会作为锁定靶心发送。

预测状态下也直接使用靶纸几何中心作为临时回退。

### 19.4 本项目源码中的远距重试实现

`detect_target_center()` 使用：

```python
scaled_images = {
    0.40: (process_image, scale_x, scale_y)
}
retry_options = (
    (0.40, 3),
    (0.55, 3),
    (0.55, 1),
)
```

每次重试的完整上下文是：

```text
resize 校正图
  -> retry_image
  -> retry_scale_x / retry_scale_y

extract_red_mask(retry_image, red_excess_threshold)
  -> retry_mask

fit_target_center(retry_mask, retry_scale_x, retry_scale_y)
  -> retry_center/retry_rms/retry_radii/retry_status
```

只有满足：

```python
retry_center is not None
and retry_rms is not None
and (center is None or retry_rms < rms)
```

时才替换当前结果。

一旦得到 `fit_status == "OK"` 就停止后续重试。

假设普通 40% 工作图结果：

```text
center=None
rms=None
fit_status="empty red mask"
```

进入远距重试后：

```text
第1次：0.40 + threshold=3
  retry_status="OK"
  retry_rms=3.8
  由于当前无结果，替换
  fit_status=="OK"，立即停止，不执行 55% 重试
```

另一种情况：

```text
普通结果：rms=6.2, fit_status="low confidence"
第1次：rms=5.8，替换但仍不是 OK
第2次：rms=4.4，替换为 OK
第3次：不会执行
```

但如果重试结果的 RMS 虽然更低，却中心非有限或中心偏离靶纸超过约束，`detect_target_center()` 最终仍会把整体 `center` 清空并标记为 `non-finite target center` 或其他失败状态。

---

## 20. 第十五步：三种坐标的区别

本系统经常同时出现三种坐标：

### 20.1 校正图坐标

```text
范围：210×297
用途：拟合红环
来源：透视校正
```

例如：

```text
(104.5,148.0)
```

表示校正靶纸中心。

### 20.2 原始摄像头坐标

```text
范围：640×480
用途：屏幕标记、串口发送
来源：逆透视变换
```

例如：

```text
X=358.4 Y=261.0
```

表示靶心在摄像头画面中的位置。

### 20.3 卡尔曼预测坐标

```text
范围：640×480
用途：短时预测
来源：位置和速度状态
```

卡尔曼预测坐标不是本帧视觉测量，不参与串口发送。

### 20.4 为什么不能混用

不要把校正图坐标直接发给串口。

例如校正图中心约为：

```text
(104.5,148.0)
```

原图靶心可能是：

```text
(358.4,261.0)
```

混用会导致外部设备接收到完全错误的位置。

只有逆透视后的原图坐标才发送。

### 20.5 本项目源码中的坐标存储位置

| 坐标变量 | 使用坐标系 | 转换来源 |
|---|---|---|
| `corner_tracker.corners` | LK 缩放坐标 | 原图角点 × `CORNER_TRACK_SCALE` |
| `accepted_corners` | 原图坐标 | `corner_tracker.corners / CORNER_TRACK_SCALE` |
| `center_rectified` | 校正图坐标 | `fit_target_center()` |
| `center_camera` | 原图坐标 | `rectified_to_camera(center_rectified,H)` |
| `kalman.state[0:2]` | 原图坐标 | 卡尔曼预测和视觉更新 |
| `serial_target_point` | 原图坐标或 `None` | 从已确认视觉靶心赋值 |

逆透视失败时，主循环可把有效靶框几何中心反投影到原图，但不会把校正图坐标直接当作原图坐标发送。

---

## 21. 第十六步：卡尔曼滤波做什么

卡尔曼滤波用于：

- 保留靶心位置。
- 推算靶心速度。
- 靶心短时丢失时预测下一位置。
- 抑制测量抖动。

本项目使用二维匀速模型：

```text
state = [x, y, vx, vy]
```

含义：

- `x`：水平位置。
- `y`：垂直位置。
- `vx`：水平速度。
- `vy`：垂直速度。

### 21.1 首次测量

第一次有效靶心：

```text
x = 本帧测量 x
y = 本帧测量 y
vx = 0
vy = 0
```

此时不预测，直接保存。

### 21.2 后续测量

已知上一帧靶心位置和本帧位置：

```text
位移 = 本帧位置 - 上一帧位置
测量速度 = 位移 / dt
```

速度限制在：

```text
-500 px/s 到 +500 px/s
```

如果位置跳变超过：

```text
120 px
```

速度直接置零，防止一次错误测量造成剧烈外推。

普通位置变化按：

```text
vx_new = 0.25 × vx_old + 0.75 × measured_vx
vy_new = 0.25 × vy_old + 0.75 × measured_vy
```

位置直接替换为本帧测量位置：

```text
x = measured_x
y = measured_y
```

卡尔曼没有在位置上做平滑，而是在速度上做平滑。

这意味着：

- 本帧绿色靶心始终使用本帧视觉结果。
- 卡尔曼主要用于下一帧丢失时预测。

### 21.3 预测公式

匀速预测：

```text
x_next = x + vx × dt
y_next = y + vy × dt
```

如果连续多帧没有测量：

- 第 6 帧开始降低速度。
- 丢失超过 12 帧后重置。

速度衰减公式：

```text
衰减系数 =
    max(
        0.05,
        1.0 - 0.12 × (missed_frames - 5)
    )
```

例如：

```text
丢失 6 帧：衰减系数约 0.88
丢失 10帧：衰减系数约 0.40
丢失 12帧：衰减系数约 0.16
```

超过 12 帧直接清空状态。

### 21.4 卡尔曼和四角跟踪的区别

| 算法 | 对象 | 输入 | 作用 |
|---|---|---|---|
| LK | 靶纸四角附近特征 | 像素特征点位移 | 更新靶纸框 |
| 卡尔曼 | 靶心位置和速度 | 红环拟合结果 | 短时预测靶心 |

四角跟踪更新靶纸几何。

卡尔曼只预测靶心。

两者互相独立。

### 21.5 本项目源码中的卡尔曼实现

源码中的状态转移是：

```python
F = [
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
]
```

`predict(dt)` 的完整上下文是：

```text
state=[x,y,vx,vy]
  -> dt 限制在 0.001～0.200 秒
  -> state=F@state
  -> P=F@P@F.T+Q
  -> missed_frames+=1
  -> missed_frames>=6：速度乘衰减系数
  -> missed_frames>12：reset并返回None
  -> 否则返回(state[0],state[1])
```

例如上一帧状态为：

```text
x=320,y=240,vx=20,vy=-5,dt=0.033
```

下一帧预测约为：

```text
x=320+20×0.033=320.66
y=240-5×0.033=239.835
```

丢失帧达到 6 后，速度衰减因子为：

```text
1-0.12×(6-5)=0.88
vx/=变成 vx×0.88
vy/=变成 vy×0.88
```

实际测量更新不是标准卡尔曼增益更新：

- 首次 `update()` 直接把位置设为测量值，速度设为零。
- 后续测量先计算 `measurement_delta/dt` 得到速度。
- 测量速度限制在 `±500 px/s`。
- 位移超过 `120 px` 时只把速度置零，不接受异常速度。
- 普通位移速度按 `25%旧速度+75%新速度` 融合。
- 新位置直接取本帧视觉测量，不经过协方差增益。
- `P`、`R` 和 `last_innovation` 不参与位置更新公式。

所以更准确地说，本项目是：

> 带过程协方差和匀速预测的简化卡尔曼型跟踪器

而不是完整使用卡尔曼增益的标准实现。

---

## 22. 第十七步：靶心状态机和跳变抑制

本系统对靶心锁定做了连续确认和短时保持。

### 22.1 首次高置信锁定

首次得到高置信测量：

```text
TARGET ACQUIRING
```

第二帧仍得到高置信：

```text
TARGET LOCKED
```

只有连续两帧高置信才真正进入锁定状态。

串口发送逻辑也以此为基础：

- 未锁定时，即使有一次高置信，也不发送结果。
- 进入锁定后，可以发送。

### 22.2 短时低置信或丢失

锁定后如果：

- 下一帧靶心低置信。
- 靶心拟合失败。
- 靶心没有中心坐标。

但靶纸四角仍有效，程序最多保留三帧橙色预测或框中心状态：

```text
LOW CONF
FRAME CENTER
PREDICTING
```

超过三帧没有恢复：

- 清除锁定状态。
- 重置卡尔曼。
- 返回 `TARGET NOT FOUND` 或继续框状态。

这样只要短暂遮挡或一帧噪声，不会立刻让绿点变红，再下一帧又变绿。

### 22.3 状态优先级

本帧靶心状态优先级大致是：

```text
高置信靶心
  -> ACQUIRING 或 LOCKED

低置信或框中心
  -> LOW CONF 或 FRAME CENTER

靶框有效但无靶心
  -> PREDICTING

靶框和靶心都不存在
  -> TARGET NOT FOUND
```

红点状态不会单靠卡尔曼预测自动升级为绿色。

只有当前帧真正得到高置信视觉结果才会显示绿色。

### 22.4 本项目源码中的确认计数

主循环维护：

```python
target_confirmed
target_valid_hits
target_confirm_misses
```

高置信条件不是只看 `center_camera != None`：

```python
measured_target_valid = (
    center_camera is not None
    and fit_status == "OK"
    and math.isfinite(x)
    and math.isfinite(y)
)
```

只有这四项都通过才进入高置信分支。

高置信帧执行：

```python
target_valid_hits += 1
target_confirm_misses = 0
if target_valid_hits >= 2:
    target_confirmed = True
```

假设连续帧：

```text
第1帧：高置信 -> target_valid_hits=1，TARGET ACQUIRING
第2帧：高置信 -> target_valid_hits=2，target_confirmed=True，TARGET LOCKED
第3帧：低置信 -> target_valid_hits=0，target_confirm_misses=1
第4帧：低置信 -> target_confirm_misses=2
第5帧：卡尔曼预测可用且 misses<=3 -> PREDICTING
第6帧：无视觉且 misses<=3 -> PREDICTING
第7帧：再次无视觉且 misses>3 -> target_confirmed=False
```

低置信或丢失帧执行：

```python
target_valid_hits = 0
target_confirm_misses += 1
```

`target_confirm_misses <= 3` 时仍允许短时橙色保持；超过三帧后清除锁定并在角点也不存在时重置卡尔曼。

---

## 23. 第十八步：串口怎样发送坐标

串口发送模块位于 `control/serial_sender.py`。

### 23.1 串口参数

```text
端口：/dev/ttyS1
波特率：9600
发送引脚：A19
接收引脚：A18
发送间隔：至少 2 秒
心跳间隔：至少 5 秒
```

串口发送不是每帧都立刻发送，避免连续大量数据阻塞系统。

### 23.2 正常帧格式

正常帧格式：

```text
@x.xx,y.yy\r\n
```

例如：

```text
@358.40,261.00\r\n
```

坐标来自原始摄像头坐标，并保留两位小数。

### 23.3 丢失帧格式

没有高置信靶心时：

```text
@-1.00,-1.00\r\n
```

外部设备看到 `-1,-1` 就知道本帧没有可靠目标。

### 23.4 坐标变化发送

如果本次坐标与上次发送坐标不同：

```text
立刻尝试发送
```

但仍受最小发送间隔限制。

如果坐标没有变化：

```text
超过心跳间隔后发送一次
```

心跳的作用是让下位机确认视觉进程仍在运行。

### 23.5 发送失败重试

串口写入失败后，程序不会停止视觉循环。

连续失败使用指数退避：

```text
30 × 2^(失败次数-1)
```

最大延迟为：

```text
300 秒
```

发送恢复后打印：

```text
UART RECOVERED
```

### 23.6 本项目源码中的发送实现

`TargetSerialSender.send_frame()` 的前置顺序是：

```text
None 或非有限坐标 -> -1.00,-1.00
  -> 判断坐标是否变化
  -> 判断心跳是否到期
  -> 判断重试等待
  -> 判断字节最小发送间隔
  -> serial.write(encoded)
  -> 检查返回字节数
  -> 成功更新状态，失败指数退避
```

主循环传入的坐标来源不是卡尔曼预测，而是：

```python
serial_target_point = (
    center_camera
    if measured_target_valid and target_confirmed
    else None
)
```

第一次高置信帧即使 `measured_target_valid=True`，此时 `target_confirmed=False`，因此初始 `serial_target_point=None`。第二帧确认后：

```python
target_confirmed=True
serial_target_point=center_camera
```

只有这一步才能正常发送视觉坐标。低置信、框中心、预测点都不会直接写入串口；在发送函数内部它们会显示为丢失帧 `(-1,-1)`。

最小发送间隔是：

```text
max(
    UART_SEND_INTERVAL,
    len(encoded)×10/9600×1.25
)
```

其中 `10` 是 8N1 一字节实际占用的位数。

失败计数公式为：

```python
retry_delay = min(
    300.0,
    30.0 * 2.0 ** min(failure_count - 1, 4),
)
```

串口发送失败不会重置视觉跟踪器或卡尔曼，只会通过 `next_retry_time` 暂停本模块重试。

---

## 24. 第十九步：屏幕状态和耗时日志

### 24.1 屏幕刷新频率

每帧都会检测目标，但屏幕每三帧更新一次：

```python
DISPLAY_UPDATE_INTERVAL = 3
```

因为完整绘制状态栏和标注比视觉检测慢。

非显示帧仍执行：

- 靶框检测或跟踪。
- 靶心拟合。
- 卡尔曼更新。
- 串口发送。

### 24.2 耗时日志字段

典型日志：

```text
[TIMING] status=SNAPSHOT frame=13
 corner_mode=DETECT
 fit_status=OK
 fit_rms=1.62
 camera_io_ms=31.16
 target_frame_ms=788.47
 target_center_ms=97.69
 total_ms=981.64
 fps=1.02
```

字段含义：

| 字段 | 含义 |
|---|---|
| `camera_io_ms` | 摄像头读取和图像转换耗时 |
| `target_frame_ms` | 靶框检测、跟踪、透视和 ROI 耗时 |
| `target_center_ms` | 靶心红环提取和拟合耗时 |
| `annotations_ms` | 屏幕角点和靶心标记耗时 |
| `status_overlay_ms` | 状态栏绘制耗时 |
| `display_ms` | 屏幕显示提交耗时 |
| `total_ms` | 整帧耗时 |
| `fps` | 本帧近似帧率 |

### 24.3 如何定位低帧率

应先看：

```text
total_ms = 各模块耗时之和 + app_and_render
```

如果：

- `target_frame_ms` 最大：靶框轮廓或重检过程慢。
- `target_center_ms` 最大：靶心拟合或远距重试慢。
- `camera_io_ms` 最大：相机读取或图像转换慢。
- `display_ms` 最大：屏幕显示提交慢。
- `target_frame_ms=0.09` 但 FPS 仍低：多半是角点处于预测或丢失状态，耗时瓶颈可能在摄像头或靶心模块。

### 24.4 本项目源码中的耗时实现

耗时不是整段运行的平均值，而是当前快照帧的阶段累计：

```python
stage_start = time.monotonic()
# 执行检测或计算
module_times["target_frame"] += time.monotonic() - stage_start
```

同一模块可能被多次累加。例如靶框阶段中，四角重检、LK 更新、透视和 ROI 都可能累加到 `target_frame_ms`。

同理，`target_center_ms` 只累加 `detect_target_center()` 部分，不包含主循环中靶心逆透视回投影的时间。

真实模块分配的上下文是：

```text
camera_io：
    cam.read()
    image.image2cv()

lighting：
    update_fill_light()

target_frame：
    靶框重检或 LK
    make_homography
    rectify_image（注意这部分计入 target_frame）
    rectified_to_camera
    target_frame_center_to_camera
    get_tracking_roi

target_center：
    detect_target_center()

kalman：
    update() 或 predict()

uart：
    serial_sender.send_frame()

display_show：
    disp.show()
```

例如一帧日志：

```text
camera_io_ms=31.16
target_frame_ms=788.47
target_center_ms=97.69
annotations_ms=1.46
status_overlay_ms=3.87
display_ms=53.96
total_ms=981.64
```

不能把 `788.47 ms` 直接理解成只执行轮廓搜索，它还包括本帧 LK、透视、逆透视和 ROI 更新可能累加的时间。

如果某帧只发生全图框重检，`target_frame_ms` 会明显高；如果预测状态下不执行透视校正和靶心拟合，`target_frame_ms`可能低，但靶心状态会变为 `frame center fallback`。

日志快照使用：

```text
total_ms = 本帧 loop_start 到快照前的耗时
fps = 1 / total_seconds
```

因此日志中的模块耗时之和与 `total_ms` 不一定完全相同，剩余部分会记录为 `app_and_render`。

---

## 25. 完整例子：跟踪一次远距离靶子

假设靶纸面积占画面 5%，且外围黑框部分移出画面。

### 第 1 帧：初次全图搜索

```text
tracking_roi = 全画面
需要检测靶框
  -> 缩放到正常分辨率
  -> HSV 找黑色轮廓
  -> 轮廓面积约为画面的 5%
  -> 判定为远距靶框
  -> 首次候选进入 pending
```

状态：

```text
FRAME LOST 或 FRAME ACQUIRING
TARGET ACQUIRING
```

### 第 2～3 帧：候选连续确认

```text
candidate 与上一候选中心差很小
pending_hits = 2
```

远距首次确认要求 3 帧，第二帧仍在等待。

第 3 帧候选稳定：

```text
pending_hits = 3
  -> 初始化 LK 特征
  -> 至少保留 6 个特征
```

此时可以开始远距跟踪。

### 第 4～20 帧：LK 跟踪

摄像头或靶纸移动时：

```text
上一帧特征
  -> LK 跟踪到当前帧
  -> RANSAC 内点比例超过 80%
  -> 四角面积变化在 0.75～1.25
  -> 投影得到当前四角
  -> 靶纸透视校正
  -> 红环拟合
  -> 得到靶心
```

如果连续两帧拟合成功：

```text
TARGET LOCKED
```

绿点和串口坐标开始输出。

### 一帧出现部分漏检

假设靶纸一部分移出画面：

```text
周期重检没有找到可靠黑框
  -> 不立即清空四角
  -> 调用 LK 更新
```

如果 LK 内点不足：

```text
进入 _tracking_failed()
  -> 使用旧速度外推
  -> FRAME PREDICT
```

靶心不会立刻变成红色。

短时内：

```text
靶心拟合失败
  -> FRAME CENTER 或 PREDICTING
  -> 保留三帧确认窗口
```

下一帧红环恢复：

```text
target_confirmed 仍存在
target_confirm_misses 清零
TARGET LOCKED
```

不会出现红绿多次大幅跳变。

### 一帧误检测外框

假设一块背景矩形被轮廓算法识别：

```text
候选几何与旧框不一致
  -> 进入 pending
  -> pending_hits = 1
```

下一帧候选没有稳定：

```text
pending 被打断
pending_hits 重新计数
旧靶框继续由 LK 或预测维持
```

只有连续一致的候选达到远距确认次数才接管。

### 全图搜索何时发生

如果局部 ROI 连续无效：

```text
lost_full_search_misses = 1
lost_full_search_misses = 2
...
lost_full_search_misses = 6
  -> tracking_roi = 全画面
```

这能在靶纸真正离开局部区域时恢复，也能避免每一帧都切回全图。

---

## 26. 参数与性能关系

### 26.1 靶框检测参数

| 参数 | 默认值 | 调大会如何变化 | 调小会如何变化 |
|---|---:|---|---|
| `FRAME_DETECT_SCALE` | 0.35 | 更慢但细节更多 | 更快但远距可能漏检 |
| `FRAME_FAST_DETECT_SCALE` | 0.30 | 远距下更慢但细节多 | 更快但锚点和角点更抖 |
| `FRAME_MIN_AREA_RATIO` | 0.01 | 只接受较大靶框 | 能接受较小靶框，但误判增多 |
| `FRAME_ASPECT_TOLERANCE` | 0.25 | 允许比例更宽 | 更严格排除变形 |

### 26.2 角点跟踪参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `CORNER_TRACK_SCALE` | 0.25 | LK 使用的灰度图尺度 |
| `CORNER_TRACK_MAX_FEATURES` | 24 | 每次最多跟踪特征数 |
| `CORNER_TRACK_MIN_FEATURES` | 12 | 近距正常跟踪最低特征数 |
| `CORNER_TRACK_LOW_TEXTURE_MIN_FEATURES` | 8 | 近距低纹理靶框最低特征数 |
| `CORNER_DETECT_INTERVAL` | 20 | 正常跟踪每 20 帧周期重检 |
| `CORNER_LOST_DETECT_INTERVAL` | 6 | 普通丢失状态重检间隔 |
| `CORNER_PREDICT_DETECT_INTERVAL` | 6 | 预测状态重检间隔 |
| `CORNER_PREDICT_FULL_SEARCH_INTERVAL` | 12 | 可见预测框周期全画面 rescue 间隔 |
| `CORNER_TRACK_REJECTED_FRAMES` | 2 | 近距候选连续确认帧数 |

### 26.3 远距参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `FAR_TARGET_AREA_RATIO` | 0.08 | 靶框占画面 8% 以下进入远距 |
| `FAR_CORNER_TRACK_MIN_FEATURES` | 6 | 远距最低 LK 特征数 |
| `FAR_CORNER_TRACK_MAX_SHIFT` | 10 | 远距候选最大位移配置 |
| `FAR_CORNER_TRACK_AREA_MIN_RATIO` | 0.75 | 远距最小面积比 |
| `FAR_CORNER_TRACK_AREA_MAX_RATIO` | 1.25 | 远距最大面积比 |
| `FAR_CORNER_TRACK_REJECTED_FRAMES` | 3 | 远距首次确认帧数 |
| `FAR_LOST_DETECT_INTERVAL` | 3 | 远距丢失局部重检间隔 |
| `LOST_FULL_SEARCH_MISSES` | 6 | 局部重检多少次后全图搜索 |

### 26.4 靶心参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `FIT_RMS_WARNING_THRESHOLD` | 5.0 px | 低置信判断 |
| `MAX_RADIUS_ERROR` | 8.0 px | 单环半径误差限制 |
| `RING_SEARCH_TOLERANCE` | 7 px | 像素搜索环容差 |
| `CENTER_MAX_OFFSET_PX` | 25 px | 靶心偏离靶纸中心限制 |
| `CENTER_PRIOR_WEIGHT` | 0.02 | 靶心偏向靶纸中心的评分权重 |

### 26.5 本项目中的主要复杂度来源

各阶段近似复杂度为：

| 阶段 | 主要复杂度 |
|---|---|
| resize / HSV / 红掩膜 | `O(W×H)` |
| findContours | 与分辨率和轮廓像素数有关 |
| approxPolyDP | 与轮廓点数有关 |
| 亚像素边拟合 | 与四条边采样点有关 |
| LK 光流 | 与特征数和金字塔层数有关 |
| findHomography | 与有效特征数有关 |
| 靶心轮廓拟合 | 与掩膜轮廓和轮廓点数有关 |
| 像素兜底 | 与掩膜中红色像素数有关 |

因此低帧率不是单纯由某个常数参数决定，而是状态分支决定：

```text
正常跟踪：LK 和靶心拟合为主
周期重检：HSV、轮廓、边拟合和参考框选择为主
远距：小框候选、远距重试和 ROI 重检叠加
丢失：全图轮廓搜索可能突然成为瓶颈
```

---

## 27. 异常情况和当前处理方式

### 27.1 没有找到靶框

流程：

```text
HSV 检测失败
  -> Otsu 尝试
  -> 两者都没有候选
  -> 调用 LK 或预测
  -> 无有效跟踪则 FRAME LOST
```

### 27.2 轮廓不是凸四边形

候选不进入透视校正。

程序不会尝试强行填充缺失角点。

### 27.3 候选四角突然跳动

候选进入 pending：

```text
near geometry candidate -> 验证连续帧
different candidate      -> 重置计数
two/three stable frames  -> 接管
```

近距要求 2 帧，远距要求 3 帧。

### 27.4 LK 特征不足

正常更新失败后进入预测。

预测状态仍尝试可见特征，如果不足则盲预测。

### 27.5 靶框完全离画

离画少于等于 24 帧：

- 保留预测框。
- 周期性重检。

超过 24 帧：

- 清空跟踪器。
- 等待下一次框搜索。

### 27.6 红环拟合失败

流程：

```text
主红色掩膜
  -> 轮廓拟合
  -> 像素兜底
  -> 暗红掩膜
  -> 远距重试
  -> 最终框中心回退
```

### 27.7 坐标不是有限值

程序检查：

```python
math.isfinite(x)
math.isfinite(y)
```

非有限坐标不会进入：

- 高置信状态。
- 卡尔曼更新。
- 串口发送。

### 27.8 串口写入失败

视觉循环继续运行。

串口模块使用指数退避和状态恢复。

### 27.9 相机或显示异常

当前代码没有完整的相机空帧、显示空帧、全局异常捕获机制。

正常运行假设：

- `cam.read()` 返回有效 `640×480` 图像。
- 图像是三通道 BGR888。
- 显示接口正常。

硬件初始化失败时进程会抛出异常或退出，不会假装目标正常。

### 27.10 本项目源码中的状态不变量

调试时可以使用以下不变量：

```text
corners == None
  -> 不执行透视校正
  -> 不执行本帧靶心红环拟合
  -> serial_target_point 不由视觉靶心设置

corners 有值且 fit_status == "OK"
  -> 可以进入绿色确认

corners 有值但 fit_status != "OK"
  -> 可以使用框中心或低置信状态
  -> 不应发送绿色靶心

target_confirmed == True
  -> 之前已经连续两帧得到高置信视觉结果

serial_target_point == None
  -> 不发送当前视觉坐标，只发送丢失帧或心跳逻辑帧
```

坐标系不变量也不要混淆：

```text
corner_tracker.corners -> 0.25 倍 LK 缩放坐标
accepted_corners       -> 原图坐标
center_rectified       -> 校正图坐标
center_camera          -> 原图坐标
kalman.state[0:2]      -> 原图坐标
```

---

## 28. 调试方法和常见故障

### 28.1 观察什么日志

优先看一条完整 timing 日志：

```text
corner_mode
fit_status
fit_rms
target_frame_ms
target_center_ms
fps
```

再结合框状态和靶心状态判断。

### 28.2 靶框锁定但靶心不锁定

检查：

```text
fit_status
fit_rms
target_area_ratio
```

可能原因：

- 四角透视校正不准确。
- 画面补光不足。
- 目标太远。
- 红环被遮挡。
- 外框四角偏差较大。

### 28.3 靶框频繁丢失和恢复

检查：

- 是否远距模式。
- `target_frame_ms` 是否突然增大。
- 局部 ROI 是否太小。
- 是否频繁全图搜索。
- LK 特征是否不足。
- 候选框是否受到桌面暗块干扰。

远距模式应优先关注：

```text
FAR_CORNER_TRACK_MIN_FEATURES
FAR_CORNER_TRACK_REJECTED_FRAMES
LOST_FULL_SEARCH_MISSES
FRAME_DETECT_SCALE
```

### 28.4 靶框跳动但靶心偶尔正确

可能是错误候选已经通过几何筛选。

检查：

- 候选外边与内部暗度。
- `pending_corners` 是否连续稳定。
- 红环锚点是否把预测框拉错。
- 重检参考候选是否太宽松。

### 28.5 FPS 很低

若 `target_frame_ms` 很高：

- 靶框重检到全图搜索。
- HSV 和 Otsu 都执行了轮廓处理。
- 远距候选过多。
- ROI 或下采样分辨率过大。

若 `target_center_ms` 很高：

- 每帧进入像素兜底。
- 暗红和远距重试全部执行。
- 靶框校正图变形，拟合复杂度增加。

若只有显示帧耗时高：

- 屏幕绘制或 `disp.show()` 较慢。
- 减少显示刷新频率可以降低影响，但不应掩盖检测耗时。

### 28.6 源码调试时建议跟踪的变量

远距或锁定跳变时，按以下顺序检查：

```text
1. tracking_roi
2. detect_corners
3. active_far
4. reference_corners
5. detect_target_corners() 返回的 corners
6. pending_corners / pending_hits
7. corner_tracker.previous_points
8. corner_tracker.corners
9. H
10. target_area_ratio
11. center_rectified
12. fit_status
13. fit_rms
14. center_camera
15. target_confirmed
16. target_valid_hits
17. target_confirm_misses
18. serial_target_point
```

优先确认候选框是否稳定，再确认特征是否足够，最后确认靶心拟合和串口确认。

---

## 29. 源码阅读顺序

第一次阅读，建议按以下顺序：

1. `common/config.py`
   先看参数含义，不先看具体算法。

2. `main.py`
   确认程序入口。

3. `app.py`
   读主循环，理解每帧模块顺序。

4. `vision/target_frame.py`
   重点看：
   - `detect_target_corners()`
   - `TargetCornerTracker.initialize()`
   - `TargetCornerTracker.update()`
   - `make_homography()`
   - `rectified_to_camera()`

5. `vision/target_center.py`
   重点看：
   - `extract_red_mask()`
   - `fit_target_center()`
   - `_fit_target_center_pixels()`
   - `detect_target_center()`

6. `vision/kalman.py`
   重点看二维状态和丢失预测。

7. `control/serial_sender.py`
   重点看坐标编码、丢失帧和重试。

每次只跟踪一个变量：

```text
先跟踪 corners
再跟踪 H
再跟踪 center_rectified
再跟踪 center_camera
最后跟踪 serial_target_point
```

这比同时阅读所有算法更容易理解。

---
