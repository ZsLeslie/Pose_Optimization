# 左相机视觉与激光雷达联合优化

默认导出左相机 COLMAP 二进制稀疏重建和 [outputs/poses.json](outputs/poses.json)。三维点来自左图特征轨迹，激光点云用于约束优化。模型沿用输入前相机参考系，单位为米。

输出目录下的 `poses.json` 沿用 `poses/poses.json` 的结构、元数据和帧顺序。每帧仅更新 `poses.left` 的 `qvec_wxyz`、`tvec`、`camera_center_world`、`camera_from_world` 和 `world_from_camera`。四元数按 wxyz 排列，表示世界到相机的旋转。front、mid 和 right 位姿保持原值。

## 在 COLMAP 中使用

- 导入模型目录 [outputs/sparse/0](outputs/sparse/0)，将图像目录设为 [outputs/images](outputs/images)。也可使用 `pycolmap.Reconstruction("outputs/sparse/0")` 回读。
- `cameras.bin` 保存共享的 PINHOLE 内参，`images.bin` 保存图像名、位姿和实际二维观测，`points3D.bin` 保存三维坐标、RGB 颜色、重投影误差和观测轨迹。保留 `rigs.bin` 和 `frames.bin` 以支持新版 COLMAP 的单相机模型。
- 位姿沿用世界到相机的变换 `X_cam = R @ X_world + t`，光心为 `-R.T @ t`。COLMAP 像素中心从 (0.5, 0.5) 开始，导出时在 OpenCV 主点和二维观测上同时加 0.5。焦距、姿态和世界点保持不变。
- 原始左图是水平镜像。导出图像已翻转到标定方向，保留原时间戳并保存为无损 PNG。直接使用输出图像，避免再次翻转或混用根目录的原始 JPEG。若给定畸变系数，图像和观测会采用相同内参去畸变。

## 运行

本机使用 Python 3.10、NumPy、SciPy、OpenCV 和 PyCOLMAP 4.1.1。在项目根目录运行以下命令完成优化并验证结果。

```powershell
D:/Software/miniconda/envs/lidar/python.exe optimize_left_poses.py
D:/Software/miniconda/envs/lidar/python.exe -B -m unittest discover -s tests -v
```

默认读入 `poses/poses.json`、`images/left_*.jpg`、`left_camera_intrinsic.yaml` 和 `laser_456_reference.ply`。使用 `--lidar PATH` 指定同坐标系、同尺度且有重叠的 ASCII PLY，前三列为 x、y、z。控制台显示验证误差。

| 选项 | 用途 |
|---|---|
| `--output PATH` | 指定导出根目录。重复运行覆盖同名结果，换数据集时建议使用新目录 |
| `--visual-only` | 仅用视觉优化，默认写到 `outputs_visual/` |
| `--intrinsics PATH` | 读取标定方向的 OpenCV 内参文件，可含畸变系数 |
| `--no-mirrored` | 仅当原始输入已与标定方向一致时使用 |
| `--cache PATH.npz` | 可选的匹配缓存，默认不写。与 `--refresh` 一起使用可强制刷新 |

## 算法与假设

1. 从 `poses/poses.json` 读取位姿。按毫秒时间戳为每个 front 帧寻找最近的左图，要求一一对应且时间差不超过 `--max-dt-ms`（默认 50）。没有插值或估计时间偏移。
2. 读取 `left_camera_intrinsic.yaml`。当前文件没有畸变系数，默认图像符合针孔模型。若使用未校正的原图，可在 YAML 提供 OpenCV 标准模型的 `distortion_coefficients` 矩阵。已经去畸变的图像应使用对应的新内参并省略畸变系数。
3. 在半分辨率提取 RootSIFT，将特征坐标转换到原图尺度。在相邻帧和跨一帧图像间做双向匹配及 MAGSAC 基础矩阵筛选。可选缓存 仅保存原图坐标和匹配关系，按图像内容、分辨率、OpenCV 版本和匹配代码校验。每次运行都会重新应用镜像设置和内参。
4. 将匹配连成轨迹，剔除同帧有多个不同观测的冲突轨迹。按轨迹随机留出约 20% 做验证，其余轨迹用于拟合。基于原始 JSON 推导共享外参，保持相机光心不变。由于运动接近直线，只拟合垂直于主要运动方向的两个旋转分量。
5. 用多视图射线三角化，检查正深度、视差和初始重投影误差。以共享修正后的每帧旋转和原始光心为软约束，同时优化左相机位姿和三维点。用 Schur 消元求解两轮鲁棒 BA，Huber 阈值依次为 3 和 1.5 像素。每轮结束后剔除误差达到 4 像素的观测及不足两帧的点。
6. 联合求解时，沿世界 Z 轴每米留出中间 20 cm 的激光点。其余激光点构建近邻索引。取最近激光点周围的 32 个点拟合局部平面，排除分布接近直线、表面不平整、离边界过远或超出距离门限的对应。没有可靠平面的点保留视觉约束。
7. 在同一个目标函数中优化共享六自由度外参、逐帧左相机位姿和三维点，固定前相机和激光数据。目标由 Huber 重投影损失、Cauchy 点到面损失以及共享外参和逐帧先验组成。四轮重建对应，最大关联距离依次为 18、14、10、8 cm。所有轮次使用同一批视觉点，不因激光距离较大而删点。
8. `--position-sigma-m 0.002`、`--rotation-sigma-deg 0.15` 约束每帧相对共享外参的变化。`--lidar-sigma-m 0.020` 控制激光权重，首轮取两倍。参数越小约束越强，不代表测量精度或修正上限。行进方向缺少几何约束，共享光心偏移在前相机 X、Y、Z 三轴的先验尺度取 10、15、2 mm。视觉每轮最多 `--iterations 60` 步，联合阶段每轮最多 20 步。

## 验证方式

程序在控制台打印相邻帧留出匹配的 Sampson 距离中位数、全点云最近邻距离，以及对留出匹配重新三角化后到留出激光点的距离。留出分段来自同一次采集，不代表独立的绝对定位精度。导出时通过 PyCOLMAP 回读核对帧数、三维点数和观测数。
