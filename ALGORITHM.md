# targetDetect 算法与运行逻辑说明

本文档依据当前源码实现，用于说明程序每一帧如何从相机图像得到靶纸框、靶心和串口坐标。算法以纯 Python、OpenCV 和 NumPy 实现，不依赖 C++ 加速、舵机 PID 或相机姿态模块。

## 1. 整体入口

执行入口是 `main.py`：

```text
main.py
  -> app.main()
  -> 初始化相机、显示、补光灯、串口、卡尔曼和角点跟踪器
  -> while not app.need_exit():
       读取一帧
       补光判断
       靶纸框检测或跟踪
       透视校正
       靶心检测或框中心回退
       卡尔曼更新或预测
       状态栏、标注、串口和显示
```

主循环位于 `app.py::main()`。实际算法入口为：

- `vision/target_frame.py`
  - 靶纸框检测
  - 四角 LK 光流跟踪
  - 投影和透视校正
- `vision/target_center.py`
  - 红环掩膜
  - 靶心轮廓拟合和像素兜底
- `vision/kalman.py`
  - 高置信靶心连续帧的速度估计
  - 靶心短时丢失时的位置预测
- `control/serial_sender.py`
  - 状态变化帧和心跳帧串口发送

## 代码调用与状态映射

以下章节中的名称和变量均与源码直接对应，不是仅描述算法原理。

### `main.py -> app.main()`

`main.py` 只执行：

```python
from app import main

if __name__ == "__main__":
    main()
```

真正的逐帧逻辑全部位于 `app.py::main()`。

### 主循环中的核心变量

`app.py::main()` 在每帧开始时从外部状态中继续以下变量：

| 变量 | 当前代码来源 | 本帧含义 |
|---|---|---|
| `tracking_roi` | 上一帧靶框或靶心位置 | 靶纸重检区域 |
| `corner_tracker` | `TargetCornerTracker` 实例 | 保存角点、特征点、速度和预测帧数 |
| `corners` | 重检或 `corner_tracker.update()` | 当前帧完整四角 |
| `corners_tracked` | LK 更新是否成功 | 是否进入 `FRAME TRACKED` |
| `corner_mode` | 重检与跟踪组合状态 | 耗时日志中的角点模式 |
| `fit_status` | `detect_target_center()` 返回值 | 靶心拟合置信状态 |
| `fit_rms` | `detect_target_center()` 返回值 | 靶心联合拟合残差 |
| `center_camera` | 靶心逆透视或靶纸几何中心 | 原始相机坐标 |
| `serial_target_point` | 高置信靶心门控结果 | 当前可发送坐标 |

每帧结束时，`serial_target_point` 是否为 `None` 决定串口发送的是坐标帧还是丢失帧。

### 角点检测调用链

主循环按下面的真实调用关系处理靶纸：

```text
app.py::main()
  -> corner_tracker.needs_redetection(frame_count)
  -> corner_tracker.get_redetection_roi(...)
  -> detect_target_corners(roi_frame, reference_corners)
  -> corner_tracker.initialize(...)
      或 corner_tracker.update(...)
  -> make_homography(corners)
  -> rectify_image(frame, H)
```

`needs_redetection()` 的实现位于 `TargetCornerTracker`：

- 预测状态：第一帧重检，之后每 `CORNER_PREDICT_DETECT_INTERVAL=6` 帧重检
- 正常活动跟踪：每 `CORNER_DETECT_INTERVAL=15` 帧重检
- 不活动或丢失：每 `CORNER_LOST_DETECT_INTERVAL=2` 帧重检

重检通过 `detect_target_corners()` 后，角点会先加回 ROI 左上偏移：

```python
corners[:, 0] += detect_x1
corners[:, 1] += detect_y1
```

### `detect_target_corners()` 的实际分支

`vision/target_frame.py::detect_target_corners()` 内部实际执行顺序为：

1. 按 `FRAME_DETECT_SCALE=0.40` 缩放原图。
2. 使用 `FRAME_HSV_LOW/HIGH` 创建 HSV 黑色掩膜。
3. 对掩膜执行矩形核闭运算两次。
4. `cv2.findContours(..., RETR_TREE, CHAIN_APPROX_SIMPLE)` 查找轮廓。
5. `_deduplicate_frame_candidates()` 去重候选。
6. 对最高分候选调用 `_fit_quad_edge_lines()` 亚像素修正。
7. HSV 无候选时，调用灰度 Otsu 的 `THRESH_BINARY_INV` 重试。
8. 有参考角点时，按面积比、中心偏移、角点偏移筛选候选。
9. 最终以候选分数或参考几何一致性排序并返回四角。

候选是否进入下一阶段由以下两个实际约束共同控制：

- `_matches_target_aspect()` 检查靶纸与校正比例偏差
- `_quadrilateral_border_quality()` 检查边缘覆盖、内部洁净度和边框质量

当前实现中，`detect_target_corners()` 的返回值是二元组：

```python
corners, black_mask
```

主循环解包后，只有 `corners is not None` 的候选进入透视校正。

### LK 分支的实际代码对应

正常跟踪由 `TargetCornerTracker.update()` 调用：

```python
next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
    previous_gray,
    gray,
    previous_points,
    np.empty_like(previous_points),
    **LK_FLOW_OPTIONS
)
```

成功分支依次调用：

- `cv2.findHomography(..., cv2.RANSAC, 3.0)`
- `cv2.perspectiveTransform(...)`
- `cv2.isContourConvex(...)`
- `cv2.contourArea(...)`
- 每角位移和速度计算

失败分支不直接改变原角点，而是调用同一个 `_tracking_failed(gray)`；该方法会先尝试把旧角点按 `corner_velocity` 外推，而不是接受本帧异常 LK 点。

速度更新对应：

```python
CORNER_TRACK_VELOCITY_ALPHA * current_delta
+ (1.0 - CORNER_TRACK_VELOCITY_ALPHA) * old_velocity
```

正常微动时再按 `CORNER_TRACK_SMOOTH_ALPHA` 与旧角点平滑；快速运动且符合速度预测时直接采用 LK 新角点。

### 靶心检测调用链

主循环在四角有效时执行：

```python
H = make_homography(corners)

if corner_tracker.is_predicted:
    center_camera = target_frame_center_to_camera(H)
    fit_status = "frame center fallback"
else:
    rectified = rectify_image(frame, H)
    (
        center_rectified,
        fit_rms,
        radii,
        selected_mask,
        fit_status,
        red_low_light_info,
    ) = detect_target_center(
        rectified,
        distant=target_area_ratio <= FAR_TARGET_AREA_RATIO,
    )
```

因此预测状态直接跳过本帧红环拟合；它使用预测框的靶纸几何中心，不将预测点标记为红环靶心。

`detect_target_center()` 的实际返回类型是六元组：

```python
(
    center,
    rms,
    radii,
    selected_mask,
    fit_status,
    red_low_light_info,
)
```

主循环只使用前两个和第五个核心字段：

- `center_rectified` 用于逆透视
- `fit_rms` 用于状态栏和日志
- `fit_status` 决定靶心状态

## 2. 初始状态

程序启动时：

- `kalman.initialized=False`
- 靶心状态默认为 `TARGET NOT FOUND`
- 靶纸角点默认为 `None`
- `TargetCornerTracker` 没有上一帧灰度图、特征点或角点
- 补光灯从关闭状态开始
- 串口发送状态尚未记录

每一帧都会重新初始化局部变量：

```text
corners = None
corners_tracked = False
corner_mode = DETECT / TRACK / PREDICT / LOST
center_camera = None
fit_status = frame not found
fit_rms = None
target_status = TARGET NOT FOUND
serial_target_point = None
```

这保证一次失败不会把中间变量从上一帧错误地带入下一帧。

## 3. 补光状态

补光逻辑位于 `vision/lighting.py`。

每帧只在补光未开启时计算画面中心 1/2 宽度和高度区域的加权亮度：

```text
brightness =
  0.114 * B
  + 0.587 * G
  + 0.299 * R
```

亮度低于 `FILL_LIGHT_ON_THRESHOLD` 时打开补光灯并锁存开启状态。补光一旦开启，本帧及后续帧不再重复亮度计算，避免光照阈值附近频繁开关。

补光灯在正常退出、信号退出和 atexit 时关闭。

## 4. 靶纸框检测与跟踪

### 4.1 靶纸重检

`detect_target_corners()` 在必要时对原图做 40% 缩放，以降低全分辨率轮廓搜索成本。

第一层使用 HSV 黑色掩膜：

```text
H 0-180
S 0-255
V 0-100
```

掩膜经过闭运算后查找轮廓。候选必须满足：

- 不接触分析图像边界
- 四边形面积不少于画面面积的 1%
- 轮廓近似后为凸四边形
- 长宽比接近 A4 靶纸比例
- 外边较清晰且内部不存在大面积暗色区域
- 候选重复时去重

候选框按分数排序；最高分候选再进行边缘采样和亚像素线拟合。

### 4.2 HSV 失败回退

HSV 黑色掩膜没有可靠候选时，切换到灰度 Otsu 二值反色掩膜，重复相同的轮廓筛选流程。

回退顺序：

```text
HSV 黑色掩膜
  -> 无候选
  -> Otsu 反色掩膜
  -> 有候选则继续
  -> 无候选则返回 None
```

这样不会因为场景亮度变化直接放弃靶纸几何，只有灰度和颜色两种主检测方式都失败才进入跟踪预测或丢失状态。

### 4.3 重检参考约束

当跟踪器已有旧角点时，重检传入参考角点。

候选只有满足以下条件才被接受为新参考：

- 新旧面积比约为 0.65 到 1.55
- 候选中心偏移小于 100 px 或旧框面积平方根乘 0.45
- 最终按中心偏移、角点偏移和面积差排序

异常候选不会立即覆盖旧角点：

1. 候选连续或暂时与旧几何不一致时进入 pending 状态
2. 同一候选连续一致达到 `CORNER_TRACK_REJECTED_FRAMES=2` 次才接受
3. pending 候选回跳或几何恢复时可能被本帧再次拒绝

这个机制处理的是角点候选本身，不是最后显示位置的平滑滤波。

### 4.4 LK 特征跟踪

正常跟踪帧使用 `0.25` 分辨率灰度图和金字塔 Lucas-Kanade 光流。

特征提取优先放在靶纸四边附近：

- 提取最多 24 个特征
- 边特征不足时回退到框内特征
- 至少保留 12 个有效特征才能维持正常跟踪

前向光流返回后，模块检查：

- 前向状态是否有效
- 有限坐标
- 有效特征数
- RANSAC 单应矩阵
- RANSAC 内点比例，至少 75%
- 内点凸包面积占旧靶框面积的比例，至少 1%
- 新旧靶框面积比，限制在 0.85 到 1.15
- 单角最大位移，限制为 18 px 与框对角线 35% 的较大值
- 新四角仍为凸四边形

任一约束失败后进入 `_tracking_failed()`，而不是把异常结果直接投影为靶纸角点。

## 5. 角点预测与重检回退

角点跟踪器维护以下状态：

- `predicted_frames`
- `blind_prediction_frames`
- `offscreen_predicted_frames`
- `corner_velocity`
- `previous_gray`
- `previous_points`
- `corners`
- `predicted_corners`

周期重检间隔由状态决定：

- 正常跟踪：每 15 帧重检一次
- 预测状态：预测第一帧或每 6 帧重检一次
- 完全丢失：每 2 帧重检一次

重检会优先在跟踪 ROI 内执行。预测状态会：

1. 从原图提取低成本红环锚点
2. 放大到最小 240×240 的重检 ROI
3. 把 ROI 中心和框平移到红环锚点附近
4. 在扩展范围内重新检测黑框

### 5.1 可见特征预测

预测状态优先尝试由可见 LK 特征计算中位位移，再更新四角：

```text
每个特征位移
  -> 中位位移
  -> 中位绝对偏差鲁棒筛除
  -> 至少 4 个内点
  -> 位移后角点仍与画面相交
  -> 更新角点和角点速度
```

预测框内至少有一部分可见特征时，可以持续修正并退出盲预测。

### 5.2 无有效特征回退

可见 LK 特征不足时进入盲预测：

```text
predicted_corners = predicted_corners + corner_velocity
corner_velocity *= 0.90
blind_prediction_frames += 1
```

回退后有两个保护：

- 靶框矩形仍与画面相交时，不限制盲预测总帧数
- 连续 8 帧缺少特征且矩形仍可见时，把角点速度置零
- 四角完全离画时最多再外推 24 帧，超出后清空跟踪器

完全离画不是立即丢失，而是保留有限窗口等待重检恢复。

### 5.3 红环锚点修正

预测状态会调用 `detect_raw_target_center()`。该函数只在预测阶段使用：

1. 原图缩放到 50%
2. 提取红通道减去蓝绿最大值
3. 通道差超过 5 时作为候选
4. 提取椭圆候选
5. 按半径分箱和 18 px 聚类寻找同心中心
6. 至少聚集 3 个候选后返回锚点

锚点修正四角平移量不能超过 180 px；修正后也要求矩形仍与画面相交。

## 6. 透视校正

四角按固定顺序为：

```text
左上、右上、右下、左下
```

排序使用坐标和与差：

- 最小 `x+y`：左上
- 最大 `x+y`：右下
- 最大 `x-y`：右上
- 最小 `x-y`：左下

根据四角生成透视矩阵，把靶纸映射到 `210×297` 的标准校正图。

根据靶纸横边和竖边长度决定是否旋转标准靶纸方向。

校正图到原图使用逆透视矩阵：

```text
H         = 源四角到校正图
H_inv     = 校正图到源图
center_camera = perspectiveTransform(center_rectified, H_inv)
```

逆矩阵、变换坐标或坐标数值不是有限数时，返回原图坐标失败。

## 7. 靶心检测主流程

靶心检测位于 `vision/target_center.py::detect_target_center()`。

该函数的真实回退链以源码中的两个条件为控制入口：

```python
if center is None or rms is None or rms > FIT_RMS_WARNING_THRESHOLD:
    # 尝试暗红掩膜

if distant and (
    center is None
    or rms is None
    or rms > FIT_RMS_WARNING_THRESHOLD
):
    # 尝试远距低反差掩膜
```

这里的 `distant` 不是当前代码硬编码地根据像素半径判断，而是由 `app.py` 根据靶纸面积传入：

```python
distant=target_area_ratio <= FAR_TARGET_AREA_RATIO
```

其中 `target_area_ratio` 来自当前四角轮廓面积除以 `CAMERA_WIDTH * CAMERA_HEIGHT`。

校正图先缩放到约 40% 分辨率：

- `process_width = rectified_width * 0.4`
- `process_height = rectified_height * 0.4`
- 所有半径和坐标通过缩放比还原

比赛靶子的理论半径目前为：

```text
[23, 42, 62, 81, 100] px
```

半径约束：

- 搜索容差：7 px
- 最大半径误差：8 px
- 至少需要四个可靠环
- 单环椭圆长短轴比不能超过 1.35
- 圆心偏离靶纸几何中心不能超过 25 px
- RMS 高于 5 px 时标记低置信

### 7.1 标准红掩膜

标准掩膜使用红通道差值：

```text
red_excess = red - max(green, blue)
red_excess >= 8
```

掩膜经过一次椭圆形闭运算后进入拟合。

快速轮廓拟合会：

1. 查找轮廓
2. 用轮廓外接框半径粗筛
3. 拟合椭圆
4. 匹配理论半径
5. 检查角度覆盖
6. 汇集至少四个环候选
7. 检查各环圆心一致性
8. 联合拟合共享圆心和独立半径
9. 检查相邻环间距和拟合 RMS

快速拟合对应 `_fit_target_center()` 中的候选列表和联合拟合逻辑：

- `_candidate_has_angular_coverage()` 检查候选环角度覆盖
- `_candidate_fit_rms()` 计算候选评分
- `joint_circle_fit()` 使用共享圆心和独立半径拟合
- `calculate_fit_rms()` 计算最终残差
- `CHECK_RING_RADIUS` 和 `MAX_RADIUS_ERROR` 控制拟合半径约束

联合拟合失败后进入像素兜底：

1. 在掩膜中取得所有红色像素
2. 按理论环半径分组
3. 最多采集每环 80 个像素
4. 分别拟合椭圆
5. 中位数计算共享圆心
6. 检查角度覆盖、半径误差和画面边界
7. 若有多个初始圆心，按 RMS 和靶纸中心偏移评分

像素兜底只在轮廓拟合不足时执行，避免每帧重复高成本拟合。

像素兜底对应 `_fit_target_center_pixels()`：

- `collect_ring_points()` 按理论半径和 `RING_SEARCH_TOLERANCE` 收集像素
- `cv2.fitEllipse()` 为每环拟合椭圆
- 中位数用于估计共享圆心
- `check_angular_coverage()` 再次检查扇区覆盖
- 最后按 RMS 和靶纸中心偏移选择候选

### 7.2 暗红补充回退

无结果或 RMS 低于置信要求时，会尝试暗红 HSV：

```text
红色低色相 0-12
红色高色相 168-180
饱和度至少 30
亮度范围通常为 18-44
```

暗红掩膜只与主掩膜合并后重试。

选择规则：

- 主拟合没有结果：直接采用更优的暗红结果
- 主拟合结果 RMS 低于暗红结果：保留主结果
- 暗红 RMS 更低：采用暗红结果
- 暗红候选为 0：跳过暗红回退

暗红回退不会覆盖主算法；只有主拟合不足或低置信时才使用。

暗红回退对应源码中的：

```python
expanded_mask, low_light_candidate_count = extract_dim_red_mask(
    process_image,
    base_mask,
)
```

只有 `low_light_candidate_count > 0` 时才调用第二次 `fit_target_center()`。合并采用更低 RMS：

```python
expanded_rms < rms
```

### 7.3 远距低反差回退

靶纸面积小于画面面积 8% 时，若标准拟合未得到可信结果，启用远距重试：

```text
标准 40% 图像，红差 3
  -> 40% 图像红差仍失败
  -> 55% 图像，红差 3
  -> 55% 图像，红差 1
  -> 全部失败后结束
```

如果中间结果已经是 `OK`，停止后续重试。

远距回退只改变红色分割阈值和工作分辨率，不改变五环理论几何。

源码中的 `retry_options` 实际是：

```python
(
    (CENTER_DETECT_SCALE, FAR_RED_EXCESS_THRESHOLD),
    (FAR_CENTER_DETECT_SCALE, FAR_RED_EXCESS_THRESHOLD),
    (FAR_CENTER_DETECT_SCALE, FAR_WEAK_RED_EXCESS_THRESHOLD),
)
```

对应：

1. 40% 分辨率，红差阈值 3
2. 55% 分辨率，红差阈值 3
3. 55% 分辨率，红差阈值 1

### 7.4 靶心拟合失败回退

靶心拟合失败时程序不立即把靶心标记为丢失，只要靶纸四角仍有效就尝试靶纸几何中心：

```text
有效靶纸四角
  -> 靶心拟合 OK
  -> 使用红环靶心

靶心拟合失败
  -> 使用校正图几何中心
  -> 标记 FRAME CENTER

四角不存在
  -> 无靶心
  -> TARGET NOT FOUND
```

几何中心由标准校正图 `(104.5,148.0)` 反投影回原图得到。

实际回退由主循环完成，而不是由靶心拟合函数直接切换到卡尔曼：

```python
if center_rectified is not None:
    center_camera = rectified_to_camera(center_rectified, H)
else:
    center_camera = target_frame_center_to_camera(H)
    fit_status = "frame center fallback"
```

另外，当角点处于预测状态时，主循环根本不会调用 `detect_target_center()`，而直接执行：

```python
center_camera = target_frame_center_to_camera(H)
fit_status = "frame center fallback"
```

## 8. 卡尔曼状态

卡尔曼模型是二维匀速模型：

```text
state = [x, y, vx, vy]
```

可信靶心帧直接调用 `kalman.update()`：

- 首次测量初始化位置，速度置零
- 后续帧根据位置增量计算速度
- 新速度与旧速度按 25%/75% 融合
- 若位置跳变超过 120 px，速度置零
- 方法更新位置但不改变输出；主循环直接使用本帧绿色靶心坐标

卡尔曼不是目标位置平滑器，严格来说：

- `fit_status == OK` 时直接使用本帧测量坐标
- 卡尔曼只保存速度和短时预测状态
- 单次测量不会覆盖另一个本帧算法模块的点

测量时间间隔限制在 1-200 ms，用于防止异常 dt 污染速度。

### 8.1 短时预测

靶心不可用但靶纸角点有效且卡尔曼已初始化时，调用 `predict(dt)`：

```text
匀速状态外推
  -> 连续丢失帧数加一
  -> 从第 6 帧开始衰减速度
  -> 超过 12 帧后 reset 并停止预测
```

速度衰减公式：

```text
decay = max(0.05, 1.0 - 0.12 * (missed_frames - 5))
```

预测只在靶纸四角仍有效时执行，靶纸离画或角点丢失不会继续输出卡尔曼预测。

角点不存在时直接执行 `kalman.reset()`，清除位置、速度、协方差和丢失计数。

### 代码级更新和预测映射

主循环对卡尔曼的调用只有两处：

```python
kalman.update(center_camera, dt)
kalman.predict(dt)
```

`update()` 位于 `vision/kalman.py`，实际行为是：

- 首次测量：初始化位置并把速度置零
- 后续测量：从位置增量除以 `dt` 得到测量速度
- 速度限制在每轴 ±500 px/s
- 新旧速度按 `0.75` 新速度、`0.25` 旧速度融合
- 跳变超过 120 px 时不更新速度，只更新位置
- 每次高置信测量都会把 `missed_frames` 清零

主循环没有把 `update()` 的返回值写回 `target_point`；绿色靶心始终使用本帧 `center_camera`。也就是说，卡尔曼只维护状态和预测速度，不平滑绿色靶心输出。

## 9. 靶心状态机

主循环按以下优先级确定靶心状态：

```text
fit_status == OK 且坐标有限
  -> TARGET LOCKED

fit_status != OK 且存在几何中心或低置信靶心
  -> FRAME CENTER 或 LOW CONF

corners 存在且 kalman 已初始化且靶心没有本帧测量
  -> PREDICTING

没有四角且没有可用预测
  -> TARGET NOT FOUND
```

实际源码中的状态判断位于 `app.py::main()`，顺序是：

```python
measured_target_valid = (
    center_camera is not None
    and fit_status == "OK"
    and math.isfinite(float(center_camera[0]))
    and math.isfinite(float(center_camera[1]))
)

if measured_target_valid:
    serial_target_point = center_camera
    target_status = "TARGET LOCKED"
elif center_camera is not None:
    if fit_status == "frame center fallback":
        target_status = "FRAME CENTER"
    else:
        target_status = "LOW CONF"
elif corners is not None and kalman.initialized:
    predict_target = kalman.predict(dt)
    target_status = "PREDICTING"
else:
    kalman.reset()
    target_status = "TARGET NOT FOUND"
```

该分支与串口门控直接绑定：

- `TARGET LOCKED`：`serial_target_point=center_camera`
- `FRAME CENTER`：串口点仍为 `None`
- `LOW CONF`：串口点仍为 `None`
- `PREDICTING`：串口点仍为 `None`
- `TARGET NOT FOUND`：串口发送固定丢失帧

状态含义：

| 状态 | 触发条件 | 目标点来源 |
|---|---|---|
| `TARGET LOCKED` | 高置信靶心拟合成功且坐标有限 | 本帧红环拟合坐标 |
| `LOW CONF` | 靶心存在但 RMS 或置信度不足 | 本帧低置信拟合或像素兜底坐标 |
| `FRAME CENTER` | 靶心拟合失败但靶纸四角有效 | 靶纸几何中心 |
| `PREDICTING` | 当前没有可信靶心，已有靶纸角点和卡尔曼状态 | 卡尔曼短时预测 |
| `TARGET NOT FOUND` | 无靶纸角点且无法预测 | 无目标点 |

状态只影响显示、串口发送和标注，不回写靶纸框检测或靶心拟合的原始测量。

## 10. 串口状态与发送

串口发送位于 `control/serial_sender.py`。

只有高置信本帧靶心会进入：

```text
serial_target_point = center_camera
```

低置信、框中心和预测状态都不发送预测或框中心坐标。

发送帧格式：

```text
@x,y\r\n
```

坐标来自原始 `640×480` 相机坐标。

靶心丢失时发送固定帧：

```text
@-1.00,-1.00\r\n
```

发送规则：

- 坐标值发生变化时发送
- 坐标未变化时以心跳间隔发送
- 最小发送间隔至少为帧字节传输时间的 1.25 倍
- 连续发送失败时指数退避重试
- 重试延迟最高 300 秒
- 恢复成功后记录 `UART RECOVERED`

串口发送失败不会终止视觉主循环。

## 11. 四角和靶心的显示状态

显示帧按固定间隔刷新，由 `DISPLAY_UPDATE_INTERVAL=3` 控制。

靶纸框状态：

| 状态 | 含义 |
|---|---|
| `FRAME LOCKED` | 本帧重检得到有效角点 |
| `FRAME TRACKED` | 角点由 LK 光流维持 |
| `FRAME PREDICT` | 角点由速度和特征外推 |
| `FRAME LOST` | 无有效角点 |

角点和靶心标记只在显示帧绘制；检测、拟合、卡尔曼和串口逻辑仍每帧执行。

靶心标记颜色由目标状态决定：

- 绿色：`TARGET LOCKED`
- 橙色：低置信、框中心或预测
- 红色：未找到

## 12. 主循环失败回退总表

| 第一阶段失败 | 回退动作 | 最终状态 |
|---|---|---|
| 无 HSV 黑框候选 | 尝试灰度 Otsu | 有候选继续，无候选进入跟踪 |
| LK 无有效特征 | 进入角点速度预测 | `FRAME PREDICT` |
| LK 内点不足或面积异常 | 不采用异常角点，进入预测 | `FRAME PREDICT` 或重检恢复 |
| 重检候选几何跳变 | pending 两帧验证 | 合格后接管，不合格继续预测 |
| 靶纸角点完全离画超过 24 帧 | 清空角点跟踪器 | `TARGET NOT FOUND` |
| 红环轮廓拟合失败 | 尝试像素兜底 | 有效点继续，无效点进入框中心 |
| 主红掩膜低置信 | 尝试暗红掩膜 | 两者取 RMS 更低者 |
| 靶纸为远距小框且拟合失败 | 40%/55% 分辨率低阈值重试 | 可信环继续，否则框中心 |
| 靶心全部失败但靶纸有效 | 使用靶纸几何中心 | `FRAME CENTER` |
| 框中心或低置信且卡尔曼有效 | 使用卡尔曼短时预测 | `PREDICTING` |
| 靶纸角点不存在且卡尔曼有效外推已超时 | 重置卡尔曼 | `TARGET NOT FOUND` |
| 串口发送失败 | 指数退避重试 | 视觉循环不受影响 |

## 13. 关键工程约束

- 不得把卡尔曼预测点直接作为高置信靶心。
- 不得把卡尔曼预测点写入串口。
- 不得把框中心回退点写入串口。
- 不得把低置信拟合点写入串口。
- 靶纸几何失败时先清理卡尔曼状态。
- 非有限坐标必须在进入状态机前失效。
- LK 异常角点不能直接覆盖跟踪角点。
- 红环拟合必须同时检查形状、覆盖度、圆心一致性、半径和 RMS。
- 靶纸重检候选必须通过黑框几何约束。
- 完全离画预测只保留有限帧数。
- 串口丢失帧和可发送靶心帧都要保持固定和可识别。

## 14. 端到端状态示例

正常靶心帧：

```text
检测到黑框
  -> LK 或重检角点有效
  -> 透视校正
  -> 五环拟合 RMS <= 5
  -> 逆透视得到原图坐标
  -> TARGET LOCKED
  -> 更新卡尔曼速度
  -> 串口发送本帧坐标
```

暗红或远距回退帧：

```text
检测到黑框
  -> 标准红掩膜低置信或无结果
  -> 暗红或远距低阈值重试
  -> 重试结果 RMS <= 5
  -> TARGET LOCKED
  -> 串口发送重试得到的坐标
```

靶心遮挡帧：

```text
靶纸角点仍有效
  -> 靶心拟合失败
  -> 可以反投影靶纸几何中心
  -> FRAME CENTER
  -> 不发送框中心
  -> 卡尔曼短时预测可单独用于 PREDICTING
```

靶纸离画帧：

```text
无可靠黑框
  -> LK 已失效
  -> 有效预测窗口内继续外推角点
  -> 不再根据红环拟合靶心
  -> 超时后 TARGET NOT FOUND
  -> 串口发送 -1,-1
```
