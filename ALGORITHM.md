# targetDetect 算法执行说明

本文档只描述一帧图像在当前代码中的真实执行顺序，以及每个判断会走到什么状态。

不按独立模块章节组织：从程序入口开始，沿着 `app.py` 的主循环向下，读完一帧执行到串口和屏幕更新后再回到下一帧。

## 一、程序从哪里开始

`main.py` 是入口，只调用 `app.main()`：

```python
from app import main

if __name__ == "__main__":
    main()
```

`app.py::main()` 完成硬件初始化后，进入 while 循环。循环内的主要顺序是：

```text
读取图像
  -> 补光判断
  -> 决定靶框重检还是继续角点跟踪
  -> 得到靶纸四角
  -> 四角有效则透视校正
  -> 校正图中拟合靶心
  -> 判定靶心、靶框、预测状态
  -> 更新卡尔曼状态
  -> 发送串口坐标
  -> 屏幕状态栏和标注
  -> 开始下一帧
```

## 二、启动时建立哪些状态

启动后先创建：

```python
kalman = TargetKalman()
corner_tracker = TargetCornerTracker()
tracking_roi = (0, 0, CAMERA_WIDTH, CAMERA_HEIGHT)
```

此时没有：

- 已知靶纸角点
- LK 特征点
- 已初始化的卡尔曼状态
- 高置信靶心坐标

所以第一帧不会进入角点跟踪，只能在当前 ROI 或全画面中执行靶框重检。

补光灯初始关闭。串口发送器和摄像头初始化成功后，开始读取帧。

## 三、读取一帧并开始本帧计算

主循环首先从 `camera.Camera` 读取图像，再用 `image.image2cv(..., ensure_bgr=False, copy=False)` 转成 OpenCV 可直接使用的 BGR 数组：

```python
img = cam.read()
frame = image.image2cv(img, ensure_bgr=False, copy=False)
```

因此后续靶框和靶心坐标都基于原始 `640×480` 图像。

接着调用：

```python
fill_light_on, _ = update_fill_light(
    frame,
    fill_light_gpio,
    fill_light_on,
)
```

补光逻辑位于 `vision/lighting.py`。只有补光未开启时才读取画面中心区域亮度：

```text
加权亮度 =
  0.114 * B
  + 0.587 * G
  + 0.299 * R
```

亮度低于 `FILL_LIGHT_ON_THRESHOLD` 时打开补光灯并锁存。补光一旦开启，后续帧不再重复亮度计算。

## 四、决定这一帧是否重检靶框

主循环先重置本帧角点状态：

```python
corners = None
corners_tracked = False
```

然后由 `corner_tracker.needs_redetection(frame_count)` 决定是否调用靶框重检：

| tracker 状态 | 重检频率 |
|---|---|
| 正常跟踪 | 每 15 帧 |
| 预测状态 | 第一帧重检，之后每 6 帧 |
| 无有效跟踪或丢失 | 每 2 帧 |

重检区域由 `corner_tracker.get_redetection_roi(...)` 生成。

- 正常跟踪时通常使用上一帧的局部 `tracking_roi`
- 预测状态时使用预测框或红环锚点扩展出约 240 px 以上的区域
- 不存在有效预测框时使用全画面

`app.py` 从预测状态直接调用：

```python
prediction_anchor = detect_raw_target_center(frame)
```

它不是靶心主拟合，只是预测阶段用于平移四角重检 ROI 的原图红环锚点。

## 五、重检靶框四角

重检调用：

```python
corners, _ = detect_target_corners(
    roi_frame,
    reference_corners,
)
```

对应 `vision/target_frame.py::detect_target_corners()`。

### 第一次尝试：HSV 黑框

原图先按 `FRAME_DETECT_SCALE=0.40` 缩小，再转换为 HSV。

黑色掩膜条件来自：

```python
FRAME_HSV_LOW = [0, 0, 0]
FRAME_HSV_HIGH = [180, 255, 100]
```

对掩膜执行矩形核闭运算两次，然后：

```python
cv2.findContours(
    mask,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE,
)
```

候选轮廓必须满足：

1. 不接触缩小图边界
2. 面积不小于画面面积的 `FRAME_MIN_AREA_RATIO`
3. 多 epsilon 近似后恰好为凸四边形
4. `_matches_target_aspect()` 检查四边形比例
5. `_quadrilateral_border_quality()` 检查外边覆盖和内部洁净度
6. 候选重复时由 `_deduplicate_frame_candidates()` 合并

最高分候选调用 `_fit_quad_edge_lines()`，再用边缘线和边缘采样修正角点。

### HSV 失败：灰度 Otsu 回退

如果 HSV 没有候选，代码执行：

```python
otsu_threshold, _ = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
)
```

再重复轮廓筛选。

只有 HSV 和 Otsu 都没有候选时：

```python
return None, black_mask
```

主循环随即进入角点跟踪器的预测或丢失分支。

### 重检候选与旧角点冲突

一旦已有旧角点，重检候选还要与旧框几何比较：

- 新旧面积比限制在 `0.65` 到 `1.55`
- 中心偏移上限为 `100 px` 或旧框面积平方根乘 `0.45`
- 最终按中心偏移、角点偏移、面积差排序

候选几何异常时不会立即替换角点，而由 `pending_corners` 和 `pending_hits` 验证两帧：

```python
CORNER_TRACK_REJECTED_FRAMES = 2
```

连续一致后才接管。没有连续一致时继续沿用旧角点或预测状态。

得到四角后，把 ROI 内坐标加回全画面偏移：

```python
corners[:, 0] += detect_x1
corners[:, 1] += detect_y1
```

## 六、重检角点与 LK 角点如何合并

重检得到角点后，先调用：

```python
accepted_corners = corner_tracker.initialize(
    frame,
    corners,
    force=corner_tracker.is_predicted,
    center_anchor=prediction_anchor,
)
```

`initialize()` 再次检查候选面积和角点位移：

- 新旧面积比必须在 `0.85` 到 `1.15`
- 非平滑候选位移不能超过 `CORNER_TRACK_MAX_SHIFT`
- 与角点速度的预测误差可允许快速运动接管
- 微动使用 `CORNER_TRACK_SMOOTH_ALPHA=0.85` 平滑
- 快速运动直接采用新角点

初始化同时提取最多 `CORNER_TRACK_MAX_FEATURES=24` 个边缘或框内特征。有效特征少于 `CORNER_TRACK_MIN_FEATURES=12` 时，不建立正常 LK 跟踪。

如果重检没有角点，主循环直接调用：

```python
corners = corner_tracker.update(
    frame,
    center_anchor=prediction_anchor,
)
```

这意味着一帧既有可能被重检接管，也有可能回到 LK/预测分支。

## 七、正常 LK 帧如何更新角点

正常状态中的 `corner_tracker.update()`：

1. 使用上一帧灰度图和上一帧特征点
2. 调用金字塔 LK 光流到当前帧
3. 删除无效和非有限特征
4. 至少保留 `CORNER_TRACK_MIN_FEATURES` 个有效特征
5. 使用 RANSAC 计算特征对应关系
6. 内点比例低于 `75%` 时直接进入失败回退
7. 将旧靶框四角通过单应矩阵投影到当前帧

投影结果还必须通过：

- 当前单应矩阵有效
- 四角仍为凸四边形
- 新旧面积比在 `0.85` 到 `1.15`
- 最大角点位移不超过：

```text
max(
  18 px * 0.25,
  靶框对角线 * 0.35
)
```

- 靠近画面边缘时，LK 新角点不能明显偏离速度预测

任一检查失败都不会采用新角点，而进入 `_tracking_failed()`。

当前角点成功后会：

```python
tracked_points = current_valid[inliers].reshape(-1, 1, 2)
```

特征不足时重新提取，不足且静止时按平滑系数处理；角点速度按新旧位移的指数系数更新。

## 八、LK 失败后如何从预测恢复

LK 失败调用 `_tracking_failed(gray)`。

第一次失败时不是直接丢框，而是使用最后的角点速度外推：

```python
predicted_corners = predicted_corners + corner_velocity
corner_velocity *= 0.90
predicted_frames += 1
```

之后进入预测状态。

预测状态下，下一帧优先调用可见特征预测：

1. 从上一帧特征跟踪到当前帧
2. 计算每个特征位移
3. 中位位移作为框位移
4. 用中位绝对偏差筛出鲁棒内点
5. 至少保留 4 个内点
6. 位移后靶框仍与画面相交

成功时，更新预测框、角点速度和当前特征点。

失败时进入盲预测：

- 按 `corner_velocity` 外推四角
- 每帧速度衰减到原来的 `90%`
- 连续 8 帧没有可见特征时速度置零
- 靶框完全离画超过 24 帧后清空跟踪器
- 此时角点状态变为 `FRAME LOST`

预测状态也会周期性重检：

- 第一帧重检
- 之后每 6 帧重检一次

重检前，预测锚点来自 `detect_raw_target_center(frame)`：

1. 原图缩小到 50%
2. 红通道减去蓝绿最大值
3. 差值超过 5 才作为红色候选
4. 候选拟合椭圆
5. 半径分箱并按 18 px 聚类
6. 至少 3 个候选属于同一中心才接受

锚点只用于平移预测框重检 ROI，修正量超过 180 px 时不接受。

## 九、角点确定后为什么先做透视校正

角点确定后，主循环调用：

```python
H = make_homography(corners)
rectified = rectify_image(frame, H)
```

对应：

- `make_homography()`：生成原图到 `210×297` 标准靶纸图的单应矩阵
- `rectify_image()`：执行 `cv2.warpPerspective`
- 四角到校正图的方向根据横边和竖边长度决定

靶心计算只在校正图中进行，不直接在原图上搜索红环。

同时计算靶纸面积占画面的比例：

```python
target_area_ratio =
    abs(cv2.contourArea(corners)) / (640 * 480)
```

它决定是否启用后面的远距低反差重试。

## 十、靶心主拟合

主循环调用：

```python
detect_target_center(
    rectified,
    distant=target_area_ratio <= FAR_TARGET_AREA_RATIO,
)
```

对应 `vision/target_center.py::detect_target_center()`。

校正图先缩放到 40%：

```python
process_width = rectified_width * 0.4
process_height = rectified_height * 0.4
```

主结果与缩放比一起保留，最后由逆透视回到原图。

比赛靶子的五个理论半径为：

```text
23、42、62、81、100 px
```

半径容差为：

- `RING_SEARCH_TOLERANCE=7`
- `MAX_RADIUS_ERROR=8`

### 第一步：标准红掩膜

使用：

```python
red_excess = red - max(green, blue)
red_excess >= 8
```

掩膜执行一次椭圆闭运算，然后调用 `fit_target_center()`。

轮廓拟合会：

1. 查找轮廓
2. 用外接框平均半径粗筛
3. 拟合椭圆并拒绝长短轴比大于 `1.35`
4. 按理论半径匹配五个环
5. 检查至少六个扇区的角度覆盖
6. 至少找到四个环候选
7. 检查各环圆心偏差
8. 调用 `joint_circle_fit()` 做共享圆心联合拟合
9. 检查相邻环间距和最终 RMS

RMS 计算后，超过 `FIT_RMS_WARNING_THRESHOLD=5 px` 就标记低置信。

### 快速拟合不足时：像素兜底

只有轮廓拟合不到可信结果时，调用 `_fit_target_center_pixels()`。

流程为：

1. 取得所有红色掩膜像素
2. 按五个理论环径向分组
3. 每环最多采集 80 个点
4. 分别使用 `cv2.fitEllipse()` 拟合
5. 用中位数估计共享圆心
6. 检查圆心一致性和角度覆盖
7. 检查每环拟合半径误差
8. 棶查靶心是否偏离靶纸几何中心超过 25 px

像素兜底候选按 RMS 和靶纸中心偏移评分。

### 暗红回退

主拟合为以下情况时尝试暗红 HSV：

```python
center is None
or rms is None
or rms > FIT_RMS_WARNING_THRESHOLD
```

暗红掩膜取低亮度和低饱和度红色候选，与主掩膜合并后再次执行 `fit_target_center()`。

只有暗红候选数量大于零才进入拟合。

最终选择：

- 主拟合没有结果：采用暗红结果
- 暗红 RMS 更低：采用暗红结果
- 主拟合 RMS 更低：保留主结果

暗红回退不会替代正常红色主掩膜，只是低置信或无结果时的补充。

### 靶纸面积较小时的远距回退

只有满足：

```python
distant = target_area_ratio <= FAR_TARGET_AREA_RATIO
```

且主拟合、暗红拟合仍未得到 `OK` 时，进入远距重试。

实际重试顺序为：

```text
40% 工作图，红差阈值 3
  -> 55% 工作图，红差阈值 3
  -> 55% 工作图，红差阈值 1
```

每次重试都使用相同的五环几何，只改变工作分辨率和红色差值阈值。

只要某次重试得到 `fit_status == "OK"` 就停止后续重试。

## 十一、靶心失败后如何回退到靶纸中心

靶心拟合函数返回后：

```python
center_rectified
```

可能是：

- 红环高置信靶心
- 低置信靶心
- `None`

主循环先检查 `fit_status` 和坐标。

有靶心时：

```python
center_camera = rectified_to_camera(
    center_rectified,
    H,
)
```

逆透视失败时，`center_camera=None`，不会把校正图坐标直接作为原图坐标使用。

没有靶心时：

```python
center_camera = target_frame_center_to_camera(H)
fit_status = "frame center fallback"
```

也就是把校正图几何中心反投影到原图。

预测状态不执行靶心拟合，直接走这条几何中心分支：

```python
center_camera = target_frame_center_to_camera(H)
fit_status = "frame center fallback"
```

## 十二、卡尔曼只在这里介入

主循环收到本帧靶心后，按以下实际分支决定状态。

### 有高置信靶心

条件为：

```python
center_camera is not None
and fit_status == "OK"
and math.isfinite(center_camera[0])
and math.isfinite(center_camera[1])
```

满足时：

```python
kalman.update(center_camera, dt)
target_status = "TARGET LOCKED"
target_point = center_camera
serial_target_point = center_camera
```

注意：

- 串口和绿点都使用本帧 `center_camera`
- 卡尔曼的返回值没有覆盖本帧靶心
- 卡尔曼只保存速度和预测状态

### 有靶心但低置信或框中心回退

此时不调用卡尔曼位置更新，也不发送串口坐标：

```text
FRAME CENTER
  或
LOW CONF
```

显示点来自本帧：

- `FRAME CENTER`：靶纸几何中心
- `LOW CONF`：低置信拟合坐标

### 有靶纸角点但没有本帧靶心

如果卡尔曼已初始化：

```python
filtered_center = kalman.predict(dt)
target_status = "PREDICTING"
target_point = filtered_center
```

预测点只用于屏幕显示，不进入串口发送。

### 靶纸角点也没有

执行：

```python
kalman.reset()
target_status = "TARGET NOT FOUND"
target_point = None
serial_target_point = None
```

卡尔曼的协方差、位置、速度和丢失帧全部清空。

## 十三、卡尔曼内部如何执行

`TargetKalman` 使用二维匀速状态：

```text
state = [x, y, vx, vy]
```

首次有效靶心调用 `update()` 时：

- 初始化位置
- 速度设为零
- 清零丢失帧
- 直接返回位置，不做平滑

后续有效靶心：

1. 两次测量位置相减得到位移
2. 位移除以受限 dt 得到测量速度
3. 测量速度限制在 ±500 px/s
4. 位置跳变超过 120 px 时速度置零
5. 否则按 `0.75` 新速度、`0.25` 旧速度融合
6. 位置直接更新为本帧测量位置

靶心丢失后调用 `predict()`：

- 状态向量按匀速模型外推
- 协方差加入过程噪声
- `missed_frames` 加一
- 从第 6 帧开始逐步衰减速度
- 超过 12 帧执行 `reset()`

如果角点也消失，主循环直接调用 `reset()`，不会等待 12 帧后再清零。

## 十四、串口在主循环末尾如何发送

串口逻辑位于 `control/serial_sender.py::send_frame()`。

只有高置信本帧靶心可设置：

```python
serial_target_point = center_camera
```

低置信、框中心、预测和未找到都不发送本帧目标坐标。

串口帧格式：

```text
@x,y\r\n
```

坐标来自原始相机坐标并保留两位小数。

如果 `serial_target_point is None`，发送固定丢失帧：

```text
@-1.00,-1.00\r\n
```

发送规则：

- 坐标变化发送
- 坐标未变化按心跳间隔发送
- 最小发送间隔至少覆盖字节传输时间乘 1.25
- 连续失败按指数退避
- 最大重试延迟为 300 秒
- 恢复成功后记录 `UART RECOVERED`

串口失败不会停止视觉循环。

## 十五、显示帧与下一帧

只有 `frame_count - 1` 能被 `DISPLAY_UPDATE_INTERVAL=3` 整除时，才绘制标注和状态栏。

靶框四角状态如下：

- 重检得到有效角点：`FRAME LOCKED`
- LK 更新有效：`FRAME TRACKED`
- 角点处于速度外推：`FRAME PREDICT`
- 四角不存在：`FRAME LOST`

靶心状态如下：

- 高置信：`TARGET LOCKED`
- 低置信拟合：`LOW CONF`
- 靶心失败但靶框有效：`FRAME CENTER`
- 卡尔曼预测：`PREDICTING`
- 靶框和目标都不存在：`TARGET NOT FOUND`

标注只在显示帧更新，检测、拟合、卡尔曼和串口逻辑仍每帧运行。

随后输出耗时快照并进入下一帧。

## 十六、所有异常处理分支

以下分支不是单独模块说明，而是按当前代码实际存在的失败处理方式汇总。没有全局异常捕获包住整个主循环：只有部分步骤使用局部捕获，其余硬件或数值异常会沿 Python 调用链抛出。

### 启动硬件初始化

`app.py::main()` 依次执行：

```python
pinmap.set_pin_function("B3", "GPIOB3")
gpio.GPIO("GPIOB3", gpio.Mode.OUT)
TargetSerialSender()
camera.Camera(...)
```

补光灯引脚通过 `err.check_raise()` 检查。返回失败会抛出应用初始化异常，不进入主循环。

串口引脚和 UART 初始化也通过 `err.check_raise()` 检查：

- TX 引脚初始化失败
- RX 引脚初始化失败
- 串口关闭失败

它们不会转换成靶心预测或低置信状态，属于硬件初始化失败。

摄像头初始化参数和显示初始化没有局部重试逻辑：

- `display.Display()` 初始化失败会中断程序
- `camera.Camera(...)` 初始化失败会中断程序
- `camera.skip_frames(20)` 没有错误重试分支
- `cam.read()` 没有空帧或异常帧恢复分支

因此主循环假定相机和图像格式转换正常。若 `cam.read()` 返回空数据或异常类型，后续图像处理可能抛出异常，并由平台进程退出机制处理，而不是进入靶心丢失状态。

### 正常退出和信号退出

SIGINT 和 SIGTERM 注册到 `stop_program()`。

退出时按固定顺序：

1. 补光灯输出低电平
2. 关闭串口
3. 抛出 `SystemExit(0)`

正常退出还由 atexit 注册：

```python
fill_light_gpio.value, 0
serial_sender.close
```

这类清理不会影响当前帧的靶心状态，主要保证进程退出后灯和串口不会保持占用。

### 图像和补光异常

补光逻辑直接读取 `frame.shape` 和 `cv2.mean(roi)`。

没有以下处理：

- 图像为 `None`
- 图像宽高为零
- ROI 切片为空
- 图像通道数不是三通道

正常帧假定是 `640×480` BGR 数据。

如果补光已开启，`update_fill_light()` 会立即返回，不再读取亮度，也不会根据亮度重新关闭补光灯。

补光判断失败不会自动复位为目标丢失状态；失败发生在主循环外的局部逻辑中时属于异常流程。

### 靶框候选几何异常

`order_points()` 遇到四角不是有限值时：

```python
return pts
```

但后续候选检测仍会检查凸性、面积、比例等几何约束。

`_matches_target_aspect()` 遇到：

- 边长度为零
- 中心边长度无效
- 最大边长度为零

时直接返回 `False`。

`_quadrilateral_border_quality()` 最终也会通过边缘覆盖、内部洁净度和质量分数拒绝候选。

`_fit_quad_edge_lines()` 具有独立异常保护：

- 边长度小于 1 px
- 黑框采样点不足
- `cv2.fitLine()` 抛出 `cv2.error`
-拟合方向长度为零
- 线交点分母接近零
- 交点不是有限值
- 修正后不为凸四边形
- 修正面积比超出 `0.75` 到 `1.25`
- 修正角点位移异常

以上情况都返回 `None`，主程序继续使用未修正候选或进入下一重检方式。

### HSV 和 Otsu 回退异常

HSV 和轮廓处理没有全局 try/except 包围。

真实回退逻辑是：

```text
HSV 候选为空
  -> 使用灰度 Otsu

Otsu 候选为空
  -> detect_target_corners 返回 None

有旧跟踪器
  -> 调用 LK 或预测

无旧跟踪器
  -> 本帧框状态为 LOST
```

轮廓本身不是凸四边形、近似后不是四角、面积过小或边框质量不足时，不进入透视校正。

### 重检参考候选异常

`reference_corners` 必须能计算面积。

旧框面积为零时不启用参考候选筛选，转为最高分候选。

候选面积比、中心偏移或角点偏移超出约束时进入：

```python
pending_corners
pending_hits
```

候选连续一致达到两帧后接管。候选回跳时重置 pending，不立即覆盖旧框。

这是一种候选稳定性保护，不是对最终靶心坐标做平滑。

### LK 特征异常

`TargetCornerTracker._find_features()`：

- 边缘特征不足时回退到整个框内特征
- 框内特征仍不足时返回 `None`
- 不会从特征不足处推导异常四角

正常 LK 分支遇到以下情况时调用 `_tracking_failed()`：

- `next_points is None`
- `forward_status is None`
- 有限有效特征不足
- RANSAC 无法生成同态矩阵或内点掩膜
- RANSAC 内点比例低于 `75%`
- 内点凸包面积比例低于 `1%`
- 新四角不是凸四边形
- 四角坐标包含非有限值
- 新旧面积比超出 `0.85` 到 `1.15`
- 最大角点位移超出限制
- 靠近画面边缘时，LK 位移偏离角点速度预测超过 `2.5 px`

每次失败都会增加 `failures`，但代码没有在达到固定失败次数后立即清空跟踪器；它优先进入角点预测。

### 初始化角点异常

`initialize()` 在强制预测接管且存在红环锚点时检查锚点是否落在候选框附近：

- 锚点相对候选框距离小于 -12 px 时拒绝候选
- 预测接管候选特征不足时返回 `None`
- 特征不足时不更新角点状态

候选几何异常时按 pending 两帧验证。

面积比正常但候选位移小于阈值时，本帧会按平滑系数平滑角点；位移符合速度预测且超过 `1 px` 时直接接管。

### 可见特征预测异常

预测状态中的 `_update_prediction_from_visible_features()` 对可见特征额外检查：

- LK 前向状态有效
- 特征坐标有限
- 特征仍落在灰度图范围内
- 至少 4 个有效特征
- 至少 4 个中位偏差鲁棒内点
- 位移后新四角仍与画面相交
- 位移后特征至少有部分位于预测四边形内
- 位移后四角坐标有限
- 内点不足时刷新特征或回退到盲预测

任一条件失败都返回 `False`，随后调用 `_tracking_failed(gray)`。

该分支不会接受部分无效或越界特征直接组成角点。

### 红环锚点预测异常

`_apply_prediction_center_anchor()` 在预测状态中检查：

- `predicted_corners` 已存在
- 四角仍为凸四边形
- 当前预测框能生成有效透视矩阵
- 几何中心能反投影到原图
- 修正量不是非有限值
- 修正量至少 `0.5 px`
- 修正量不超过 `180 px`
- 修正后的四角仍与画面相交

失败时不修正角点，只保留 LK 或盲预测结果。

### 完全离画和盲预测异常

盲预测继续外推时：

- `corner_velocity` 没有值时不能进入正常可见特征修正
- 每帧角点外推后检查矩形是否仍与画面相交
- 有交点时停止离画帧计数
- 无交点时增加离画计数
- 离画帧计数超过 `24` 后调用 `clear()`
- `clear()` 重置角点、特征、速度和所有预测计数

若矩形仍可见但连续 `8` 帧没有有效特征，角点速度置零，后续只等待重检恢复或继续盲保留。

### 透视和逆透视异常

`make_homography()` 直接由四角生成单应矩阵，没有显式 try/except 包围。

调用方假定：

- 四角形状有效
- 四角坐标有限
- 四角仍为凸四边形
- `cv2.getPerspectiveTransform()` 返回有效矩阵

`rectified_to_camera()` 在逆透视前检查：

- `center is None`
- `H is None`
- `H` 包含非有限值
- `np.linalg.inv(H)` 是否抛出 `LinAlgError`
-逆矩阵包含非有限值
- 输出坐标是有限值

任一检查失败返回 `None`。

主循环随后执行：

```python
else:
    center_camera = target_frame_center_to_camera(H)
    fit_status = "frame center fallback"
```

也就是靶心逆透视失败不直接丢失靶纸，若四角有效则回退到靶纸几何中心。

若目标几何中心反投影也失败：

- `center_camera=None`
- 靶心状态进入卡尔曼预测分支或 `TARGET NOT FOUND`
- 不发送预测点或几何中心到串口

### 靶心掩膜异常

`extract_red_mask()` 假定校正图是三通道 BGR 图像。

非三通道图像会在 `rectified[:, :, 0/1/2]` 处抛出异常，没有转换为低置信状态。

掩膜提取返回：

- 空掩膜
- 场景亮度数据
- 红色低亮度阈值信息

空掩膜不会在这里直接抛出；它会进入轮廓拟合并返回无候选或像素兜底失败原因。

### 快速轮廓拟合异常

`fit_target_center()` 中每个轮廓都先通过：

- 轮廓点数至少 5
- 外接框平均半径接近理论环
-椭圆拟合可生成有效结果
- 长短轴比不超过 `1.35`
- 半径匹配指定理论环
- 圆心落在掩膜范围内
- 至少覆盖 6 个扇区

满足后才进入候选评分。

候选不足四个环时直接进入像素兜底。

联合拟合前还检查：

- 各环圆心的中位数偏差小于等于 8 px 或 `RING_SEARCH_TOLERANCE`
- 组合线性方程没有奇异矩阵
- 独立拟合半径平方为正
- 相邻拟合半径间距不小于 `12*scale`
- 相邻间距偏离理论 20 px 不超过 `MAX_RADIUS_ERROR*scale`
- 联合圆心分散度受限
- 每个拟合半径接近所选理论半径
- 靶心偏离靶纸几何中心不超过 `25 px`

其中联合拟合线性求解遇到 `np.linalg.LinAlgError` 时返回 `None`，之后进入像素兜底或低置信状态。

### 像素兜底异常

`collect_ring_points()` 对每个理论环要求至少 30 个像素。

不足时返回：

```text
ring N: <point count> px
```

像素兜底没有值时返回 `empty red mask`。

多初始圆心结果按以下评分保留：

```text
RMS / scale
+ 0.02 * 靶纸中心偏移
```

每个像素兜底候选还检查：

- 每环至少覆盖 6 个扇区
- 所有拟合半径接近理论半径
- 共享圆心落在掩膜范围内
- 共享圆心偏离靶纸几何中心不超过 25 px

失败原因保存在 `fit_status` 的文本中，但主循环只依据 `center`、`rms` 和 `fit_status` 决定状态。

### 暗红和远距重试异常

暗红回退只有候选数量大于零才执行。

暗红选择逻辑要求：

- 新圆心不是 `None`
- 新 RMS 不是 `None`
- 新 RMS 比当前更低，或当前没有有效结果

远距重试的筛选相同：

- 远距只在靶框面积占画面比例小于等于 `8%` 时启用
- 重试依次使用 40% 和 55% 工作分辨率
- 最后使用红差阈值 1 的极弱红色掩膜
- 某次重试得到 `fit_status=="OK"` 时立即停止
- 每次重试都检查新点是否有限和 RMS 是否有限

最终点超出靶纸几何中心约束或不是有限值时，可继续由下一主循环分支处理为框中心或丢失状态。

### 靶心坐标非有限处理

主循环在使用靶心前执行：

```python
math.isfinite(float(center_camera[0]))
and math.isfinite(float(center_camera[1]))
```

只有两者都有限且 `fit_status=="OK"` 时进入 `TARGET LOCKED` 和串口发送。

`detect_target_center()` 最终也检查：

```python
math.isfinite(center[0])
and math.isfinite(center[1])
and math.isfinite(rms)
```

任一失败会清空：

- `center`
- `rms`
- `radii`

并把 `fit_status` 改为 `non-finite target center`。

因此非有限坐标不会进入高置信状态，也不会被当作有效卡尔曼测量。

### 卡尔曼异常处理

`predict()` 开始时若未初始化直接返回 `None`。

`dt` 会限制在 1 ms 到 200 ms：

```python
dt = max(0.001, min(float(dt), 0.2))
```

连续丢失帧达到 6 时开始衰减速度：

```python
decay = max(0.05, 1.0 - 0.12 * (missed_frames - 5))
```

丢失超过 12 帧时调用 `reset()` 并返回 `None`。

`update()` 首次有效测量初始化位置和零速度。

后续有效测量：

- 测量速度限制在 ±500 px/s
- 位移超过 120 px 时速度置零
- 普通位移按 25% 旧速度和 75% 新速度融合
- 非有限测量不会进入卡尔曼，因为主循环已做有限值检查

角点不存在且卡尔曼未初始化时不会调用预测，直接调用 `kalman.reset()`。

角点存在但卡尔曼预测返回 `None` 时，本帧仍保持 `TARGET NOT FOUND`，不会保留上一帧的预测点。

卡尔曼只负责预测速度，不回写本帧绿色靶心。

### 串口发送异常处理

串口发送入口在主循环中按两秒或配置间隔调用。

一次发送有以下提前返回：

- 状态和心跳都未到期
- 不到下一次重试时间
- 从上一帧开始的最小串口字节间隔未到

这些提前返回不会打印错误，只是本帧不发送。

坐标转换时：

- `center_camera is None` 转为 `-1.00,-1.00`
- 坐标不是有限值也转为丢失帧
- 坐标保留两位小数

实际串口写入失败分为：

```text
sent < 0
  -> UART send failed
  -> 记录实际错误值

sent != len(encoded)
  -> UART partial send
  -> 记录 partial
```

每次不同错误首次出现会打印 `UART SEND_ERROR`。

连续失败次数用于指数退避：

```text
30 * 2^(failure_count - 1)
```

最多计算到约 300 秒：

```python
retry_delay = min(300, ...)
```

发送成功后：

- 清除上次错误
- 失败计数归零
- 清空重试等待时间
- 更新最近发送状态
- 更新最后成功发送时间
- 若此前有错误则打印 `UART RECOVERED`

串口关闭时仍通过 `err.check_raise()` 检查关闭结果。

串口发送失败不会清空图像检测、卡尔曼或角点跟踪状态。

### 状态栏和显示异常

显示刷新只在：

```python
(frame_count - 1) % DISPLAY_UPDATE_INTERVAL == 0
```

时执行。

非显示帧仍执行：

- 相机读取
- 补光
- 靶框检测或跟踪
- 靶心拟合
- 卡尔曼更新或预测
- 串口发送

显示状态优先级为：

```text
corner_tracker.is_predicted
  -> FRAME PREDICT

corners_tracked
  -> FRAME TRACKED

corners != None
  -> FRAME LOCKED

否则
  -> FRAME LOST
```

画面标注角点和目标点时仍直接把坐标转换为 `int`。

没有额外检查目标坐标是否超出画面：

- 靶心标记会交给 `cv2.circle` 绘制
- 四角多半已被跟踪约束限制
- 卡尔曼预测点只在靶框有效时由角点分支产生

`fit_rms=None` 时状态栏显示 `RMS --`。

控制台日志通过 `_format_value()`：

- `None` 显示为 `--`
- 布尔值显示为 `true/false`
- 浮点数保留两位小数
- 换行和回车删除或替换为下划线
- 字符串中的空格转换为下划线

日志格式本身不会改变算法状态。
