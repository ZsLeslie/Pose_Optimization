# 左相机特征匹配与联合优化对照

本批 117 帧中，若希望为稠密重建提供更多跨帧观测，建议先用 [ALIKED + LightGlue，间隔 1、2 帧](output/left_aliked_gap2/poses.json)。它保留了基线的 3.03 倍三维点，且三帧及以上可见的点从 5,795 个增加到 42,936 个。若优先考虑相邻帧极线一致性，RootSIFT 在独立提取的 ORB 匹配上略好。三组都没有独立的绝对位姿真值。

## 导出模型

| 指标 | [RootSIFT](output/left) | [ALIKED 全量](output/left_aliked) | [ALIKED 间隔 ≤ 2](output/left_aliked_gap2) |
|---|---:|---:|---:|
| 输入匹配数（通过几何验证） | 48,857 | 299,436 | 279,617 |
| 稀疏点数 | 26,315 | 65,410 | 79,647 |
| 二维观测数 | 59,870 | 176,152 | 219,483 |
| 平均轨迹长度（帧） | 2.28 | 2.69 | 2.76 |
| 至少三帧可见的点数 | 5,795 | 32,801 | 42,936 |
| 单次观测重投影误差中位数（px） | 0.358 | 0.700 | 0.701 |
| 全部点到最近激光点的距离中位数（cm） | 0.929 | 0.992 | 0.927 |
| 同一距离的第 90 百分位（cm） | 7.21 | 7.07 | 6.64 |
| 距离超过 15 cm 的点数及占比 | 1,182（4.49%） | 1,651（2.52%） | 1,679（2.11%） |

三组重投影误差分别基于各自保留的观测。全点云距离包含参与拟合的激光点，受采样位置和覆盖范围影响。ALIKED 的远距离点占比降低，绝对数量仍有增加。距离超过 15 cm 也可能来自激光覆盖不足，不能一律视为误匹配。

数据库的 331 对有效图像中，116 对间隔 1 帧，115 对间隔 2 帧，100 对间隔 4 帧。去掉间隔 4 帧的 19,819 条边后，参与初始拟合的轨迹由 70,606 条增加到 82,165 条。跨帧边会合并连通分量，如果同一帧出现多个关键点，程序会剔除整条冲突轨迹。连通分量改变也会影响随机留出划分。这里的点数变化不能直接解释成间隔 4 帧的匹配都不可靠。

## 用相同匹配检验三组位姿

每行用一组固定的相邻帧匹配分别评估三条轨迹。极线误差取每对图像 Sampson 距离的中位数，再对图像对取中位数。激光验证用各组位姿单独三角化同一批匹配，不加入点到平面约束。只保留三组都通过几何检查、三组平均 Z 落入每米中间 12 cm 的样本。最近邻仅在优化时留出的每米中间 20 cm 激光点中查询。

| 验证观测及数量 | 指标 | RootSIFT | ALIKED 全量 | ALIKED 间隔 ≤ 2 |
|---|---|---:|---:|---:|
| RootSIFT 留出 7,979 条 | 极线误差（px） | 0.441 | 0.504 | 0.494 |
| 其中 822 条 | 激光距离中位数（cm） | 0.947 | 0.989 | 0.936 |
| 两次 ALIKED 共同留出 7,067 条 | 极线误差（px） | 0.814 | 0.765 | 0.754 |
| 其中 869 条 | 激光距离中位数（cm） | 1.350 | 1.141 | 1.122 |
| ORB 22,755 条 | 极线误差（px） | 0.515 | 0.566 | 0.537 |
| 其中 2,336 条 | 激光距离中位数（cm） | 0.926 | 0.958 | 0.912 |
| 同上 | 激光距离第 90 百分位（cm） | 6.045 | 4.169 | 4.413 |

ORB 只用于对照，使用同一批图像中的 115 对相邻帧，未参与任何一组优化。限制帧间隔的 ALIKED 与基线相比，ORB 激光距离中位数仅相差约 0.14 mm，第 90 百分位下降约 27%。主要收益是较大偏差减少和稀疏点覆盖增加。相对于基线，这组光心位置差异中位数为 1.25 cm，旋转差异中位数为 1.00°。这些是两种估计之间的差异，不能当作定位误差。实际稠密重建效果仍需用稠密模型检验。

## 复现

在项目根目录使用装有 PyCOLMAP、OpenCV、SciPy、NumPy 的 Python 环境。三组共用原始位姿、内参、激光点云、镜像设置、优化参数和验证规则。数据库图像名为 PNG。抽样检查 17 帧发现，关键点在仅水平翻转的原图上的角点响应中位数均高于原图和翻转后去畸变的图像，因此本次采用 `unmirrored`，只对关键点去畸变。若数据库对应的实际处理流程不同，应按实际状态设置 `--database-pixels`。

以下命令会写入对应输出目录。每个目录包含 `poses.json`、`images/` 和 `sparse/0/`。

```powershell
python src/optimize_poses.py --camera left --output output/left
python src/optimize_poses.py --camera left --database database.db --database-pixels unmirrored --output output/left_aliked
python src/optimize_poses.py --camera left --database database.db --database-pixels unmirrored --database-max-gap 2 --output output/left_aliked_gap2
```

以下命令只评估已有位姿，不写模型。对比时同时指定数据库和帧间隔上限，会对全量和限制间隔两次划分的留出匹配取交集。若更换数据库或优化时的输入数据，需要保证用于评估的匹配确实未参与拟合。

```powershell
$poses = @("output/left/poses.json", "output/left_aliked/poses.json", "output/left_aliked_gap2/poses.json")
python src/optimize_poses.py --camera left --compare-poses $poses
python src/optimize_poses.py --camera left --compare-poses $poses --database database.db --database-max-gap 2
python src/optimize_poses.py --camera left --compare-poses $poses --compare-orb
```
