# Piper X 双臂标注与逐帧回放

在完整仓库的 `HumanLabel/` 下运行。程序读取同仓库的 `PiperCapture` 数据格式、`PiperX_Teleop` 回放检查和 SDK 参数。默认流程保留视频的 30 Hz 时间轴。每帧对应一行双臂法兰位姿和夹爪指令。

## 环境和模型

从视频推理时，先按照[安装说明](SETUP.md)准备 CUDA、EgoHand、SOMA 和检测器。已有原始标注和 SOMA 的情况下，可只用 CPU 运行约束和视频导出。

```sh
python -m pip install -r requirements.txt -r requirements-piperx.txt Pillow
python -m humanlabel.piperx.assets --visual
```

资源脚本从 [AgileX 的固定版本](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de) 获取双臂和夹爪模型，逐文件校验 SHA-256，缓存到 `model/piperx_replay/`。已有该仓库的本地副本可加 `--source /path/to/agx_arm_urdf`。只做约束、状态检查或桌面回放时可以去掉 `--visual`，只准备 STL。导出视频额外需要 g++、C++17 和支持 libx264 的 FFmpeg。`--visual` 从 DAE 读取官方配色和法线，并编译 CPU 渲染器。

## 从单个视频生成动作

以下命令假设同一份标定下的 `head.mp4`、`manifest.json`、`timestamps.csv`、`intrinsics.json` 和 `extrinsics.yaml` 都放在 episode 内。矫正过的视频需要配套的矫正后内外参。桶流程会自动处理这一步。

```sh
ep=/path/to/episode_001
out=./result/example
python -m humanlabel label-parallel "$ep" --keep-intermediates \
  --intrinsics-json "$ep/intrinsics.json" --extrinsics-yaml "$ep/extrinsics.yaml"
python -m humanlabel constrain-piperx "$ep" --original "$ep/action.csv" \
  --soma "$ep/soma.npz" --output "$out"
python -m humanlabel playback-piperx "$ep" --labels "$out" --output "$out/playback.mp4"
```

已有基座系 `action.csv` 和同片段的 `soma.npz` 时，从第二条 Python 命令开始。若第一步已有 CSV 但缺少中间文件，给第一条命令加 `--relabel` 会重算并替换原始标注。约束步骤单独写入输出目录。

| 输出文件 | 内容 |
| --- | --- |
| `action_correct.csv` | 原时间戳和 16 个动作通道。每臂依次为基座系 xyz、xyzw 四元数、夹爪开度，长度单位为米 |
| `action_joint_constraints.npz` | 逐帧关节解、左右手观测掩码、夹爪指令、原始动作和校验记录 |
| `frame_sources.csv` | 每帧左右手是否有可用观测 |
| `replay_60hz.csv` | 在相邻帧之间插入一个控制点，共 2N−1 行。训练请使用 30 Hz 的标注 |
| `validation.json` | 双臂限位、速度、加速度、jerk、轨迹偏差和回放检查 |

只传 `--labels` 时，回放命令逐帧检查 CSV、关节轨迹与视频时间戳，并在 MuJoCo 中用正运动学校验法兰位置、方向和指间距。加 `--view` 可在有图形桌面的机器上打开 MuJoCo。无显示器时可设置 `MUJOCO_GL=disable` 并用 `--output` 导出人机并排视频。加 `--max-frames 90` 只渲染前三秒。视频中 Interpolated 表示至少一只手缺少有效观测。

## 批量标注

安装 rclone 和 FFmpeg。标定目录包含 `extrinsics.yaml` 和每台头部相机各一份 `intrinsics*.json`，相机由文件中的序列号匹配。输入支持 episode 和 clips 子目录。优先使用 `head_correct.mp4` 并核对 `head_rectification.json` 的相机编号和内参摘要，按单应矩阵更新标定。只有原视频时使用 `head.mp4`。跳过检测到黑帧的片段。

```sh
python -m humanlabel label-bucket --source 'remote:bucket/Human' \
  --task '20261121_收好餐具' --task '20261118_整理玩具' \
  --calibration-dir /path/to/calibration --work-dir ./result/bucket \
  --batch-size 128 --workers-per-gpu 4 --plan-only
```

先检查 `result/bucket/run/plan.json`。去掉 `--plan-only` 后会下载视频、标注、仅回传同目录下的 `action_correct.csv` 并用 rclone 校验。默认跳过已有结果。需要覆盖时，在创建计划时和执行时都加 `--overwrite`。重复执行相同命令可继续未完成的批次。换任务、标定或需要重新扫描源目录时使用新的工作目录。

`--task` 可重复指定一级目录。省略时扫描收好餐具、整理玩具、整理牙具、补充台面纸巾、拿下指定商品这五类。默认在回传成功后清理本地视频。计划和执行都加 `--keep-playback` 可保留回放输入，磁盘用量会随批次数增长。示例回放第一个批次的第一个有效样本时，请按实际的本地目录编号替换路径。

```sh
ep=./result/bucket/run/batch-0001/data/episode_0000
python -m humanlabel playback-piperx "$ep" --labels "$ep" --output ./result/sample.mp4
```

## 约束和适用范围

- 原始标注由 HumanLabel 生成，双臂在 GPU 上拟合。约束阶段按手分别插值，使用 SOMA 指尖距离和任务相关的夹爪指令，保持原时间戳。夹爪指令上限为 100 mm，开度是控制目标，不能用于推断被抓物体的厚度。
- `humanlabel/piperx/motion_limits.json` 保存当前的双臂初态、工作空间和速度限制。程序同时读取 URDF、Xacro 和 SDK 关节边界，检查逆解、运动平滑度、双臂扫掠碰撞与基座 z=0 支撑面。
- 回放只验证标注的运动学一致性。物体接触、抓取成功与真机执行需要另行验证。更换机械臂安装、工具或工作台后要重新核对标定和限位。

运行回归测试可使用 `python -m unittest humanlabel.piperx.test_piperx_robot_targets`。
