# 1215 R3 上传与部署

建议首轮部署对比累计 **18000 步和 20000 步**。18000 步是可先用的候选，20000 步等训练日志出现最终 checkpoint 记录后再传。固定同一份相机输入、初始姿态、指令和动作执行参数比较。每个断点单独保存在数字命名的目录中。

## 从训练机传权重

在训练机项目根目录执行。先把 `DEPLOY_DEST` 换成自己的部署机账号和目标目录。第一次传 18000，确认 20000 完整保存后将 STEP 改为 20000 再传。同一目标目录下会保留两个独立步数。

```bash
STEP=18000
ROOT=seal-r1/runs/r3-1215-20261219-0136
CKPT="$ROOT/stage-20000/R3-1215-joint-A-42-machine-v2/checkpoints/$STEP"
DEPLOY_DEST='user@deploy-host:/absolute/path/r3-checkpoints'
test -s "$CKPT/_CHECKPOINT_METADATA" &&
test -d "$CKPT/params" &&
test -s "$CKPT/assets/R3-1215-joint-A-42-machine-v2/norm_stats.json" &&
rsync -a --partial --info=progress2 "$CKPT/params" "$CKPT/assets" "$DEPLOY_DEST/$STEP/"
```

在部署机提前创建目标步数目录。传完后用相同命令加 `--dry-run --checksum --itemize-changes` 核对源和目标，确认没有待更新的文件。部署需要整个 `params/` 和 `assets/`，两者来自同一步。需要续训时，再传原步数目录里的 `train_state/` 和断点元数据。

## 在部署机启动策略

把此 Git 分支检出到部署机。本目录的入口从已有的 TRON2 OpenPI 环境运行，并读取同一个 Git 仓库里的 `r2.toml`。当前适配以检出的 TRON2 OpenPI 3c2cfa2 系列接口为准。

从部署机的 `tron2_openpi` 环境执行。先用 CPU 或空闲 GPU 做合成输入检查，再启动策略服务。

```bash
CHECKPOINT=/absolute/path/r3-checkpoints/18000
LAUNCHER=/absolute/path/shared-code/deploy_r3/serve.py
uv run python "$LAUNCHER" "$CHECKPOINT" --smoke-test
uv run python "$LAUNCHER" "$CHECKPOINT" --stage FULL --port 8000
```

合成输入检查的通过条件为输出有限且形状是 `50 × 16`。默认只监听本机。部署客户端在异机时，可用 SSH 本地端口转发保持服务只监听本机，或在机器人专用局域网内显式绑定服务端的内网地址。

客户端沿用部署机现有 TRON2 配置，接入头部、左腕、右腕三路 RGB。状态和输出是左臂 7、左夹爪、右臂 7、右夹爪。使用训练断点附带的分位数归一化，模型输出为绝对关节目标。R3 的模型一次预测 50 步，训练数据频率 30 Hz。保留实际设备配置里的关节单位、方向和夹爪尺度。阶段单测用服务端的 `--stage S2.1`、`--stage S2.2`、`--stage S2.3`，客户端可省略 prompt 以采用服务端指令。

实机之前先回放真实观测，核对动作连续性、入槽前是否提前松爪，以及左右夹爪索引。现有普通客户端会逐步执行返回的整个动作块，首次实机对照宜使用现有 RTC 客户端的小执行窗口和现场已有的限位、急停及退出接管机制。合成输入检查只用于验证部署接口和权重加载。
