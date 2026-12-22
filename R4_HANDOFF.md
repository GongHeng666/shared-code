# R4-B Mix · 单机 4 / 8 卡 A100 训练交接

模型从官方 π0.5 JAX 基座独立训练。使用 12 月 15 日 v2.1 示教，共 10 种指令，目标 20000 个有效优化步。每台服务器只启动一个 Python 进程，JAX 在同机 GPU 间做数据并行。两台机器分别训练时使用不同输出目录，不会跨机器同步梯度。请勿用 torchrun 或每卡启动一个进程。

**当前验证范围**　已在 CPU 虚拟 4 / 8 设备测试分片和梯度归约，已核对真实训练及验证数据的窗口、指令与归一化。尚未在 4 / 8 张 A100 上完成实机验收。此前本地双卡初版在 1200 步后退出，带逐步检查的版本从 100 步恢复后，在第 102 步四次遇到非有限值。输入抽检正常，原因未确定。请先按下方分段流程验证。不要直接接续本地的 101 步断点。

## 1. 已有 R1 / R2 环境的服务器

在 shared-code 仓库根目录执行。已有 .env 和数据不必覆盖。

```bash
git status --short
git switch main
git pull --ff-only origin main
git rev-parse HEAD
nvidia-smi
# 按实际已分配的 GPU 选其中一行
export R4_GPUS=0,1,2,3
# export R4_GPUS=0,1,2,3,4,5,6,7

./r4/run.sh test
./r4/run.sh check
```

R4_GPUS 优先于 .env 中原有的 CUDA_VISIBLE_DEVICES。若 .env 中还未写入 R4_GPUS，可直接使用上面的 export。新开终端需重新 export 或在 .env 中保存。推荐 A100 80 GB。默认预分配比例 0.88，40 GB 型号未验证，遇到 OOM 先看每卡空闲显存和其他任务。全局批量固定 24，4 卡每卡 6，8 卡每卡 3，不随卡数修改学习率。某些机器上视频解码、共享存储和卡间通信会限制吞吐。

## 2. 全新环境

先进入仓库根目录，安装 git、git-lfs、uv 和 NVIDIA 驱动，确保网络可访问依赖源。运行以下命令，再执行第 1 节的 GPU 选择和检查。

```bash
./setup.sh
# 根据实际机器编辑 .env。setup.sh 仅在 .env 不存在时从 env.example 创建。
# 已备齐基座和 tokenizer 可以用 ./base.sh --verify-only
./base.sh
```

- setup.sh 固定 tron2_openpi 到 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f 和 Python 3.11。已有相同版本可在 .env 指定 R4_OPENPI 和 R1_PYTHON 的绝对路径。上游仓库应干净。使用已有 JAX/CUDA 环境需确认能探测到所有分配卡。
- HF_LEROBOT_HOME 下有 seal1215_train_lerobotv2_1 与 seal1215_val_lerobotv2_1 两个目录，保留 meta、data、videos。R1_WINDOWS 指向原始 00_R1_windows.csv，R1_BASE 指向基座的 params 目录，OPENPI_DATA_HOME 指向 tokenizer 缓存根目录。数据、基座、私有配置和断点均不在 Git 内。
- R1_RUNS 设为本机或独立的可写目录，建议预留至少 200 GB。运行目录固定为其下的 R4-B-Mix-42。训练日志记录当前提交与 GPU 列表。相同目录会自动恢复，若要独立跑另一组，请另设 R1_RUNS。不要同时操作同一训练目录。
- test 不占 GPU，测试残差、梯度保护、RTC 形状以及模拟 4/8 设备。check 检查 GPU 数、基座校验值、数据与窗口、十条指令的图像及动作读取、分词和采样计划。看到 PASS 并核对 local batch 后再启动训练。无需 R1-A 权重，归一化统计在复制原子窗口前用原始训练集重新计算。

## 3. 分段训练和恢复

以 4 卡为例，8 卡只需按实际分配修改 R4_GPUS。tmux 使用 -e 将卡号传给新会话。命令失败会停止本次命令链，不会自动跳过异常批次。第一个阶段跑至 500 步，随后从 500 步恢复并跨过 1200 步区间。每段都使用同一个 20000 步计划，--to 为累计优化步数。

```bash
tmux new-session -d -s r4-mix -c "$PWD" -e R4_GPUS="$R4_GPUS" \
  './r4/run.sh train --to 500 && ./r4/run.sh verify 500 && ./r4/run.sh train --to 1500 && ./r4/run.sh verify 1500'
./r4/run.sh status
```

查看 train.log 中 saved 1500、exit 0、loss、proj_grad、ratio 和 rejected.jsonl。确认恢复后计数继续增长，残差投影梯度已非零且没有重复拒绝，再执行下方命令。若希望一次连续跑满，也可从空目录直接执行这一条，跳过分段重启。

```bash
tmux new-session -d -s r4-full -c "$PWD" -e R4_GPUS="$R4_GPUS" './r4/run.sh train --to 20000 && ./r4/run.sh verify 20000'
```

- 断线不会自动停止 tmux，但进程报错仍会退出。检查 status 的 active / stopped / complete，不要根据旧 loss 或绘图进程判断在训。确认原因已处理后，再运行同一训练命令即可从最新完整断点恢复。训练程序通过目录锁避免同目录重复启动。
- 第 100、500、1200、1500 步和每 1000 步保存。Orbax 保留最近完整断点以及所有 2000 倍数档，含 14000、16000、18000、20000。其余早期断点会被轮换，及时归档所需的额外版本。verify 只核对文件与元数据结构，不能证明权重数值有效。
- 每步检查 loss、梯度和更新范数。非有限值或全局梯度为零时，保留参数与 Adam 状态，在同一批上换随机数重试，连同初次共 4 次。连续失败会尝试保存最后接受的状态并报错退出。请保留 train.log、rejected.jsonl、settings.json、metrics.jsonl 和硬件信息定位问题，不要关闭检查。过往的异常步数仅供排查。
- 如目录已存在早期版本断点，优先在独立 R1_RUNS 下从基座复现，避免混用配置。

## 4. 曲线与离线推理

```bash
./r4/run.sh status
./r4/run.sh plot                       # 生成 loss.png，需 matplotlib
# ./r4/run.sh plot --watch             # 每 15 秒检查日志
source .env
tail -n 10 "$R1_RUNS/R4-B-Mix-42/train.log"
# 在有闲置 GPU 且对应断点保存完成后执行，只做本地推理
R4_GPUS=0 ./r4/run.sh serve "$R1_RUNS/R4-B-Mix-42/checkpoints/18000" --stage FULL --smoke-test
```

推理使用 r4/serve.py 的 R4Config 和双腕分支。普通 π0.5 加载器可能丢弃 wrist 参数。--stage 支持下表所有指令。--smoke-test 使用合成输入检查 50×16 有限动作，不连接机器人。去掉该选项会启动 WebSocket 服务，默认地址为 127.0.0.1，端口 8000。

## 5. 实验口径

保留三相机 VLM。双腕取 SigLIP 第 12 层 block11 的局部 2×2 池化结果，每腕 8×8，保留行列与相机编码。动作投影后通过四头交叉注意力融合 128 个空间 Token，门控初始为零，梯度回传至视觉编码器。全调视觉和动作专家，语言主干 LoRA。16 维物理状态和动作，内部补至 32 维，H=50。RTC 延迟均匀采样 0–9，15% 额外置零，5% 样本清空本体状态及其提示词中的数值。不使用力矩、R3 几何监督、历史视频或 DINO 教师。

|指令|训练抽样占比|指令|训练抽样占比|
|---|---:|---|---:|
|FULL|25%|S1|12%|
|S2|18%|S3|15%|
|S2.1|10%|S3.1|3%|
|S2.2|3%|S3.2|5%|
|S2.3|6%|S3.3|3%|

每 100 次抽样按配额打乱，合计 48 万次。原子样本沿用锁定的 R2 区间，S2、S3 保留阶段内部过渡。交付请记录 Git 提交、设备数量、训练步数、异常重试、损失曲线和检查点路径。关注真机右手前伸时高度、是否顶门和能否从上方进入，训练损失不能代替真机验收。
