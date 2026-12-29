# 相机位姿优化

## 一次优化左、中、右相机

在项目根目录运行以下命令，默认输出 `output/all/camera.json`。根目录的 `camera.json` 是输入样例，程序会保留它。

```bash
~/venvs/2dgs_env/bin/python src/optimize_all.py
```

程序从同一份 CAD 初值出发，先分别用前相机约束左、右相机，再固定左右相机的优化位姿和三维点，联合约束中相机。三个阶段在同一进程中复用 ALIKED、LightGlue 和跨相机求解器。前相机稀疏模型只读取一次，左右相机参考模型直接在内存中传递。中相机匹配时按需读取左右原图，水平翻转后转换为灰度图，不做去畸变。默认每台相机最多执行两轮匹配和 BA，可传入 `--device cuda`、`--warp-rounds 2`、`--pairs 4`。

批量优化只写最终的位姿文件，跳过中间 COLMAP 模型导出、PNG 编码、匹配缓存和分相机文件。已有的单相机结果保持不变。如需导出模型或复用磁盘匹配缓存，请使用下方的单相机命令。

如需改用视觉与激光点云方案，以下命令会复用 `optimize_poses.py` 的求解流程，独立优化三台相机。激光点云只读取一次，三台相机共享训练和验证用的 KD 树。

```bash
~/venvs/2dgs_env/bin/python src/optimize_all.py --lidar laser/laser.ply --output output/all_lidar
```

### 位姿格式与转换

已有三相机合并后的 `poses.json` 时，可以直接转换格式，无需重新优化。

```bash
~/venvs/2dgs_env/bin/python src/optimize_all.py --convert output/all/poses.json
```

- 新文件的 `frames[].cameras` 包含 `front`、`left`、`mid`、`right` 和 `laser`。四台相机保留优化结果的世界坐标系和朝向。`R` 和 `t` 将世界坐标变换到相机坐标，`cam_pos = -R.T @ t`，位置和平移单位为米。
- 样例中没有图像名，程序按前图时间戳升序逐帧对应样例的 `distance`。样例须与输入轨迹对应同一段采集数据，帧数一致。可用 `--camera-template PATH` 指定其他样例。每帧激光位姿由前相机位姿和样例的 `laser_rotation`、`laser_offset_mm` 计算。
- 前相机内参取自 `sparse_metric`，主点按 OpenCV 像素中心约定减去 0.5。左、中、右内参取自各自的 YAML 文件，对应水平翻转后的图像。未使用畸变校正的相机写入五个零。激光优化时仅右相机使用标定畸变参数。转换或合并已有结果时，若右相机使用了畸变校正，请加 `--right-distortion`。
- 重新优化或合并时传入 `--format poses` 可继续输出原格式的 `poses.json`，保留输入的帧顺序和元数据，此时无需样例。

### 仅合并已有结果

已有左、右和中相机的优化结果时，可跳过匹配与求解。

```bash
~/venvs/2dgs_env/bin/python src/optimize_all.py --merge-only
```

默认分别从 `output/left/poses.json`、`output/right/poses.json` 和 `output/mid_joint/poses.json` 提取对应相机的位姿。可用 `--left-poses`、`--right-poses`、`--mid-poses` 指定文件。以下命令保留左右相机跨视角结果，同时采用中相机的激光优化结果。

```bash
~/venvs/2dgs_env/bin/python src/optimize_all.py --merge-only \
  --mid-poses output/mid_lidar/poses.json --output output/all_mid_lidar
```

优化和合并可用 `--poses PATH` 指定 CAD 初值，所有模式均可用 `--output DIR` 指定最终目录。合并以 `front_image_name` 为键，检查帧集合、前相机轨迹和各位姿字段的一致性。仅在所有检查通过后才替换目标文件。

## 单独优化一台相机

以下两个入口都用 `--camera left`、`--camera mid` 或 `--camera right` 选择一个相机，省略时默认选择左相机。每次只更新所选相机的位姿，其他相机保持输入值。

- `optimize_cross.py` 使用 ALIKED + LightGlue 做跨相机优化。左右相机默认参考前相机，中相机默认联合参考已优化的左右相机。
- `optimize_poses.py` 使用所选相机的帧间 RootSIFT 匹配和激光点云，也可加 `--visual-only` 只做帧间视觉优化。

| 相机 | 图像 | 内参 | 跨相机输出 | 视觉与激光输出 | 纯视觉输出 |
|---|---|---|---|---|---|
| `left` | `images/left_*.jpg` | `intrinsics/left_camera_intrinsic.yaml` | `output/left/` | `outputs/` | `outputs_visual/` |
| `mid` | `mid_images/mid_*.jpg` | `intrinsics/mid_camera_intrinsic.yaml` | `output/mid/` | `outputs_mid/` | `outputs_mid_visual/` |
| `right` | `right_images/right_*.jpg` | `intrinsics/right_camera_intrinsic.yaml` | `output/right/` | `outputs_right/` | `outputs_right_visual/` |

## 跨相机优化

此入口需要 Python 3.10、NumPy、SciPy、OpenCV、PyCOLMAP、PyTorch、TorchVision、LightGlue 和相应权重。

首次运行时先分别优化左右相机，再优化中相机。已有完整的 `output/left/` 和 `output/right/` 时只需运行第三条命令。

```bash
~/venvs/2dgs_env/bin/python src/optimize_cross.py --camera left --reference front
~/venvs/2dgs_env/bin/python src/optimize_cross.py --camera right --reference front
~/venvs/2dgs_env/bin/python src/optimize_cross.py --camera mid --reference left right
```

### 中相机联合使用左右参考

`--camera mid` 默认使用 `--reference left right`。若要保留旧的 `output/mid/` 结果，可指定单独目录。

```bash
~/venvs/2dgs_env/bin/python src/optimize_cross.py --camera mid --output output/mid_joint
```

- 默认从 `output/left/` 和 `output/right/` 读取各自的 `poses.json`、`report.json`、`images/` 和 `sparse/0/`。自定义目录时用 `--reference-root PATH` 指定包含 `left/` 和 `right/` 的父目录。输出应与两个参考目录分开。
- 中相机以 CAD 位姿为初值。按 `front_image_name` 配对，核对两侧的前相机轨迹和各自 COLMAP 模型中的位姿。两侧导出的 PNG 已翻转，直接读取。中相机原图水平翻转、不去畸变。此模式无需再读取前图或 `sparse_metric`。
- 每帧分别将左中、右中图像旋转到两光轴之间的公共视角。对 ALIKED + LightGlue 置信度至少 0.2 的匹配做 MAGSAC 极线筛选，再将匹配关联到对应参考模型中距离不超过 5 像素的已三角化观测。按相机区分三维点 ID，防止两个模型的同号点混淆。
- 在同一次 BA 中固定左右位姿及其三维点，以两侧重投影误差、中相机帧间轨迹及 CAD 先验优化中相机的共享外参、逐帧位姿和自身三角化点。根据参考点的观测帧数、三角化夹角和重投影误差加权。每轮都要求两侧有有效约束。第二轮用更新后的中相机旋转重算公共视角，保留首轮留出集。
- `report.json` 中的 `reference_metrics` 记录各侧的训练和验证观测数、覆盖帧数及优化前后的留出误差。`rounds[].anchors_by_reference` 和每帧的 `left_anchors`、`right_anchors` 分别记录每轮和逐帧的贡献。输出 `poses.json` 只更新输入中的中相机位姿，左右参考结果保持在各自目录。两侧模型可能存在共同偏差，留出误差反映相对几何一致性。
- 如需复现以前的前图约束，显式指定 `--camera mid --reference front`。若首轮三维点不足，程序会尝试双向多尺度 ZNCC 补充匹配。`--pairs` 只控制前图模式的选图数量。

### 以前相机为参考

默认优先读取 `poses/cad/poses.json`。若缺失，仅在 `poses/poses.json` 的来源路径含 `pipeline_cad` 时使用该文件并打印提示。也可显式指定 `--poses PATH`。程序逐帧核对前相机位姿与 `sparse_metric` 中的同名图像，检查前相机与所选相机的初始外参在各帧间是否一致。图像按毫秒时间戳关联，容差为 50 ms。左、中、右图像均水平翻转，匹配和导出时均不去畸变。只使用标定文件中的图像尺寸和相机矩阵。`front_images` 已去畸变，使用稀疏模型的 PINHOLE 内参。缺少的前图跳过匹配，保留对应的目标相机帧。

1. 将稀疏点投影到所选相机，拟合侧墙或顶部的局部平面，并按平面内点的 COLMAP 观测轨迹选择最多 4 张共视前图。用平面单应矩阵把前图变换到近似目标相机视角，运行 ALIKED + LightGlue，再将前图匹配坐标映射回原始分辨率。
2. 保留置信度至少 0.2 且距前图已三角化观测不超过 5 像素的匹配。每张目标图像的特征和三维点各只用一次。检查正深度和初始投影偏差，按三维点 ID 留出约 20% 的对应关系。前图像素邻近关联存在误差，沿隧道方向的深度误差会放大目标图像纵向残差。
3. 目标相机的相邻帧和隔帧匹配也使用 ALIKED + LightGlue。对匹配做 MAGSAC 筛选、轨迹去冲突，按轨迹留出约 20%。从 CAD 位姿开始拟合共享外参，再联合优化共享外参、逐帧目标相机位姿和目标图像三角化点。前相机和 `sparse_metric` 三维点固定。跨相机重投影使用 Cauchy 损失，横、纵向尺度分别为 10、40 像素。帧间轨迹使用 Huber 损失。此入口不读取激光数据。
4. 默认最多两轮。首轮使用 CAD 位姿。后续轮次使用上轮优化后的逐帧旋转和光心，用 `[R | -R C]` 重建世界到目标相机的变换，重新筛选可见点、拟合局部平面、选择共视前图、计算单应矩阵并运行跨相机匹配。每个匹配点通过本轮单应矩阵的逆映射回前图。目标相机的帧间匹配只提取一次。新一轮 BA 从上轮的位姿、共享外参和三维点继续优化，先验仍以原始 CAD 为基准。某帧无有效新观测时，仅复用该帧通过本轮几何筛选的上轮训练观测。
5. 首轮固定留出的三维点 ID、目标图像匹配点及时间轨迹。各轮比较同一批观测的跨相机重投影误差中位数、跨相机 Sampson 距离中位数，以及目标相机各相邻帧对 Sampson 距离中位数的中位数。三项均须优于 CAD 初值。将每项分别除以首轮 BA 后的对应值再取平均，得到 `score`，首轮为 1。后续轮次若综合分数没有下降、未通过初值比较或缺少有效约束，则停止并保留上一轮。单项指标可能有波动。留出数据参与选轮，不能作为独立的绝对定位精度评估。

### 控制单应矩阵更新

`--warp-rounds` 指定包含首轮在内的最大轮数，默认值为 2。使用 1 可复现单轮流程。每轮内部仍执行两次鲁棒 BA。`--pairs` 独立控制每张目标图像最多匹配的前图数量。以下命令将两轮结果写入单独目录，保留已有的右相机输出。

```bash
~/venvs/2dgs_env/bin/python src/optimize_cross.py --camera right \
  --warp-rounds 2 --output output/right_iterative
```

`report.json` 的 `rounds` 记录每轮候选匹配数、参与优化的观测数、复用观测数、无直接约束的帧数、验证误差和是否接受。若某轮约束不足，记录停止原因。`selected_round` 对应最终导出的位姿、点云和逐帧统计。首轮缓存为 `matches.npz`，后续轮次只缓存跨相机匹配，例如 `matches_round_02.npz`。缓存校验包含本轮变换使用的逐帧位姿，`--refresh` 强制重新匹配所有执行的轮次。

每次只更新输入 JSON 中所选相机的位姿。若要在优化中相机时一并保留已优化的左右位姿，可以先在优化右相机时指定 `--poses output/left/poses.json`，再在优化中相机时指定 `--poses output/right/poses.json`。每次运行前，待优化相机的位姿仍须与前相机保持固定初始外参。

`report.json` 记录验证误差、共享外参、缺图和各帧观测数。帧记录中的 `anchors` 为零表示该帧依赖帧间轨迹和共享外参先验。`sparse/0` 和 `images` 是配套的目标相机 PINHOLE 模型与仅水平翻转的原分辨率 PNG。用 `--output PATH` 改变目录。重复运行会覆盖该目录内同名结果。匹配缓存 `matches.npz` 按相机、输入内容、匹配代码和 `--pairs` 校验。用 `--refresh` 重新提取匹配，`--device cuda` 或 `--device cpu` 可指定设备。

## 代码结构

| 模块 | 用途 |
|---|---|
| `optimize_all.py` | 按依赖顺序运行三台相机的优化或复用已有结果，合并输出一个位姿文件 |
| `camera_export.py` | 按采集顺序输出相机内参、四台相机位姿和激光位姿 |
| `optimize_cross.py`、`optimize_poses.py` | 跨相机优化、目标相机视觉与可选激光优化的命令入口 |
| `camera_io.py`、`camera_rig.py` | 图像与内参读取、时间戳配对、位姿校验和外参先验 |
| `side_references.py`、`landmark_matching.py` | 左右参考模型加载及公共视角匹配、前图模式下的补充匹配 |
| `cross_matching.py`、`sift_matching.py` | ALIKED + LightGlue 和 RootSIFT 特征匹配 |
| `feature_matching.py` | 相邻及隔帧匹配、MAGSAC 筛选、缓存校验和读写 |
| `track_geometry.py`、`bundle_adjustment.py` | 轨迹拆分、极线误差、三角化、鲁棒 BA 和轨迹筛选 |
| `lidar_constraints.py`、`colmap_export.py` | 激光点到面约束、COLMAP 与位姿 JSON 导出 |

## 视觉与激光雷达联合优化

左、中、右相机共用同一套匹配、BA 和激光约束参数。模型沿用输入前相机参考系，单位为米。

输出目录下的 `poses.json` 沿用输入 JSON 的结构、元数据和帧顺序。每帧仅更新选中相机的 `qvec_wxyz`、`tvec`、`camera_center_world`、`camera_from_world` 和 `world_from_camera`。四元数按 wxyz 排列，表示世界到相机的旋转。其他相机保持输入值。

某帧在几何筛选后没有可用观测时，程序会打印该帧文件名，保留由前相机位姿和共享外参提供的位姿，并在 COLMAP 中保留空的二维观测列表。此类帧缺少直接视觉约束。

## 在 COLMAP 中使用

- 导入对应输出目录下的 `sparse/0`，将图像目录设为同一输出目录下的 `images`。右相机可使用 `pycolmap.Reconstruction("outputs_right/sparse/0")` 回读。
- `cameras.bin` 保存共享的 PINHOLE 内参，`images.bin` 保存图像名、位姿和实际二维观测，`points3D.bin` 保存三维坐标、RGB 颜色、重投影误差和观测轨迹。保留 `rigs.bin` 和 `frames.bin` 以支持新版 COLMAP 的单相机模型。
- 位姿沿用世界到相机的变换 `X_cam = R @ X_world + t`，光心为 `-R.T @ t`。COLMAP 像素中心从 (0.5, 0.5) 开始，导出时在 OpenCV 主点和二维观测上同时加 0.5。焦距、姿态和世界点保持不变。
- 三台相机的原图默认均按水平镜像处理。导出图像已翻转到标定方向，保留原时间戳并保存为无损 PNG。直接使用输出图像，避免再次翻转或混用根目录的原始 JPEG。`optimize_poses.py` 仅对提供了畸变系数的右相机图像和观测做去畸变。

## 运行视觉与激光优化

在项目根目录选择对应的命令。以下示例显式指定本项目的 ASCII PLY，前三列为 x、y、z，单位为米。

```bash
~/venvs/2dgs_env/bin/python src/optimize_poses.py --camera left --lidar laser/laser.ply
~/venvs/2dgs_env/bin/python src/optimize_poses.py --camera mid --lidar laser/laser.ply
~/venvs/2dgs_env/bin/python src/optimize_poses.py --camera right --lidar laser/laser.ply
```

仅使用中相机帧间匹配时运行以下命令。

```bash
~/venvs/2dgs_env/bin/python src/optimize_poses.py --camera mid --visual-only
```

此入口默认读取 `poses/poses.json`。内参优先从 `intrinsics/` 读取，缺失时尝试根目录下同名文件。未指定激光路径时沿用 `laser_456_reference.ply`。显式传入的相对路径以运行命令时的工作目录为准。`--root` 只影响未指定的默认路径。

| 选项 | 用途 |
|---|---|
| `--root PATH` | 数据根目录，默认为项目根目录 |
| `--image-dir PATH` | 原图目录，按所选相机读取 `<相机名>_<毫秒时间戳>.jpg` |
| `--poses PATH` | 初始位姿 JSON，需包含前相机和所选相机的位姿，二者之间的初始外参须固定 |
| `--output PATH` | 指定导出根目录。重复运行覆盖同名结果，换数据集时建议使用新目录 |
| `--visual-only` | 仅用视觉优化，默认输出目录见文首表格 |
| `--intrinsics PATH` | 读取标定方向的 OpenCV 内参文件，仅右相机使用畸变系数 |
| `--no-mirrored` | 仅当原始输入已与标定方向一致时使用 |
| `--cache PATH.npz` | 可选的匹配缓存，默认不写。与 `--refresh` 一起使用可强制刷新 |

## 算法与假设

1. 从输入 JSON 读取位姿。按毫秒时间戳为每个 front 帧寻找所选相机最近的图像，要求一一对应且时间差不超过 `--max-dt-ms`（默认 50）。没有插值或估计时间偏移。
2. 读取对应的内参。左相机和中相机忽略文件中的畸变系数，此入口的右相机使用标定文件中的内参和畸变系数。已经去畸变的图像应使用对应的新内参并省略畸变系数。
3. 在半分辨率提取 RootSIFT，将特征坐标转换到原图尺度。在相邻帧和跨一帧图像间做双向匹配及 MAGSAC 基础矩阵筛选。可选缓存仅保存原图坐标和匹配关系，按图像内容、分辨率、OpenCV 版本和匹配代码校验。每次运行都会重新应用镜像设置和内参。
4. 将匹配连成轨迹，剔除同帧有多个不同观测的冲突轨迹。按轨迹随机留出约 20% 做验证，其余轨迹用于拟合。基于原始 JSON 推导共享外参，保持相机光心不变。由于运动接近直线，只拟合垂直于主要运动方向的两个旋转分量。
5. 用多视图射线三角化，检查正深度、视差和初始重投影误差。以共享修正后的每帧旋转和原始光心为软约束，同时优化所选相机位姿和三维点。用 Schur 消元求解两轮鲁棒 BA，Huber 阈值依次为 3 和 1.5 像素。每轮结束后剔除误差达到 4 像素的观测及不足两帧的点。
6. 联合求解时，沿世界 Z 轴每米留出中间 20 cm 的激光点。其余激光点构建近邻索引。取最近激光点周围的 32 个点拟合局部平面，排除分布接近直线、表面不平整、离边界过远或超出距离门限的对应。没有可靠平面的点保留视觉约束。
7. 在同一个目标函数中优化共享六自由度外参、所选相机的逐帧位姿和三维点，固定前相机和激光数据。目标由 Huber 重投影损失、Cauchy 点到面损失以及共享外参和逐帧先验组成。四轮重建对应，最大关联距离依次为 18、14、10、8 cm。所有轮次使用同一批视觉点，不因激光距离较大而删点。
8. `--position-sigma-m 0.002`、`--rotation-sigma-deg 0.15` 约束每帧相对共享外参的变化。`--lidar-sigma-m 0.020` 控制激光权重，首轮取两倍。参数越小约束越强，不代表测量精度或修正上限。行进方向缺少几何约束，共享光心偏移在前相机 X、Y、Z 三轴的先验尺度取 10、15、2 mm。视觉每轮最多 `--iterations 60` 步，联合阶段每轮最多 20 步。

## 验证方式

程序在控制台打印相邻帧留出匹配的 Sampson 距离中位数、全点云最近邻距离，以及对留出匹配重新三角化后到留出激光点的距离。留出分段来自同一次采集，不代表独立的绝对定位精度。导出时通过 PyCOLMAP 回读核对帧数、三维点数和观测数。
