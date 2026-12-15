# shared-code

## TRON2 密封条 R1 双卡训练

双方固定到此仓库同一提交。按 2026-12-16 团队简版，语言主干 LoRA rank/alpha 16，动作专家全调，视觉编码器、连接层、动作与时间投影全调。三组各训练一个联合策略，均从同一 π0.5 base 独立初始化。首轮 seed 42，复核时可加 `--seed 7`。

|入口|首轮设备与顺序|输入|物理输出|
|---|---|---|---|
|`train_A.sh`|合作方 2×A800 先跑|左右关节和夹爪 16 维|50×16|
|`train_B.sh`|合作方 A 完成 10k 并存档后|A 加两手位姿 30 维|50×16|
|`train_C.sh`|我方 2×A100 与 A 同期|A 加 14 轴负载 30 维|50×16|

### 第一次使用

准备 Linux 双卡服务器、Git、uv、同一份 π0.5 JAX base 权重和 12-15 数据包。仓库只发布训练代码，数据、窗口 CSV、权重由双方另行共享。已有解压数据可以跳过后面的解压步骤。

```bash
git clone https://github.com/GongHeng666/shared-code.git
cd shared-code
./setup.sh
# 按下面的路径表修改自动生成的 .env
nano .env
./doctor.sh
```

|.env 变量|默认示例|用途|
|---|---|---|
|HF_LEROBOT_HOME|/data/seal1215|含 train 和 val 两个目录的父目录|
|R1_WINDOWS|/data/seal1215/00_R1_windows.csv|共用窗口清单|
|R1_BASE|/models/pi05_base/params|应直接包含 _METADATA|
|R1_RUNS|$PWD/runs|存放每组独立的日志和断点|
|CUDA_VISIBLE_DEVICES|0,1|按分配的空闲卡号修改|

doctor 会检查路径、两张 GPU、分词长度和模型参数。安装不会覆盖已有 .env。两端用 `git rev-parse HEAD` 核对版本。每次只执行下表中的一个命令，通过本阶段检查后再进入下一列。

|机器与顺序|数据预检|冒烟|排错|正式对比|
|---|---|---|---|---|
|合作方第一轮|`./run.sh check A`|`./train_A.sh --to 100`|`./train_A.sh --to 2000`|`./train_A.sh --to 10000`|
|合作方 A 存档后|`./run.sh check B`|`./train_B.sh --to 100`|`./train_B.sh --to 2000`|`./train_B.sh --to 10000`|
|我方与 A 同期|`./run.sh check C`|`./train_C.sh --to 100`|`./train_C.sh --to 2000`|`./train_C.sh --to 10000`|

### 环境与数据

在 Linux 单机安装 Git、uv 和 CUDA 12 兼容的 NVIDIA 驱动。每台机器在本项目根目录执行。安装脚本检出 limxdynamics/tron2_openpi 的 `3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f`，用其 uv.lock 和 Python 3.11。首次分词需访问 OpenPI tokenizer 资源，离线机器可预置 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`。

编辑本机 .env 指向数据集父目录、双方共用的原始 CSV、π0.5 JAX 权重的 params 目录和输出位置。当前开发机已有独立 .env，复用现有 Python 环境。正式复现优先双方都执行 setup.sh 并使用默认解释器。仅信任自己创建的 .env，启动脚本会用 Bash 加载它。

在 01 分卷目录执行以下命令，把路径改成 .env 中的 HF_LEROBOT_HOME。保留 SHA256SUMS.txt 与校验结果供对账。

```bash
set -e
sha256sum -c SHA256SUMS.txt
mkdir -p /data/seal1215
for f in *.tar; do tar -xf "$f" -C /data/seal1215; done
```

父目录下应有 seal1215_train_lerobotv2_1 和 seal1215_val_lerobotv2_1。CSV 原件 SHA256 为 `731e2964982fe3dfdaccb9a9fadb1d5390ea7eb3b60e10325d90c03387ba2529`。读取时兼容首列“那个split”和“split”，锁定规范化后的清单内容和行序。两端仍需用相同字节的文件。无需旧 YAML 或补丁。

### 先核对，再训练

回到项目根目录，双方先运行 inspect。check 按各自负责的组运行。它检查训练、验证窗口和四类 P2 文本，抽查验证三路视频，只用训练起点计算统计量，导出首批及文件指纹。每次启动都重新校验，读取全部训练视频文件计算 SHA256 需要时间。

```bash
./run.sh inspect
# 合作方
./run.sh check A
./run.sh check B
# 我方
./run.sh check C
```

核对输出的可训练参数共 872,771,344，其中动作专家 427,932,672、语言 LoRA 27,869,184、视觉含连接层 414,803,696、其余投影 2,165,792。训练和验证起点分别为 262,616 和 34,679。seed 42 的训练首行是 episode 28、局部帧 952、task_index 1。把三组各自的 identity.json、first32.json、norm_stats.json 用双方认可的私有方式汇总到对应目录，再运行下方比对。若不一致，先排查版本、清单、视频解码和权重来源。

```bash
python3 compare.py runs/E-A-42 runs/E-B-42 runs/E-C-42
```

每次命令占用两张卡，单进程 JAX 数据并行。以下每行单独运行，检查通过后再执行下一行。合作方先把 C 替换成 A，A 达到 10k 后再换成 B 重走三步。

```bash
./train_C.sh --to 100
./train_C.sh --to 2000
./train_C.sh --to 10000
```

- 100 步检查 weights-1.json、weights-100.json 和 metrics.jsonl。冻结部分 SHA256 必须保持一致，100 步时各训练模块哈希应变化。首次吞吐含编译和参数核验耗时。
- 2k 检查损失、梯度、采样比例与吞吐。10k 同点对比。每 2k 保留完整 Orbax 断点，100 步临时断点可能在 2k 后被清理。预留充足磁盘。意外中断重跑相同目标，自动从最新完整断点恢复优化器和样本位置。已完成的目标会拒绝重跑。重新实验用新的 R1_RUNS。
- 输出位于 `$R1_RUNS/E-C-42/` 等目录。交接训练记录、版本、归一化和 `checkpoints/10000/`。该目录含 params、train_state 及 assets。B 只读取自己的断点。若显存不足，双方先统一分片或累积方案再更改脚本。
- 日志和首批文件含原始数值、文件指纹或路径。请勿把它们、数据或权重推到代码仓库。

### 复现口径

按清单顺序展开 [start,stop_exclusive)，PCG64(seed + epoch) 全排列，跨轮补齐全局 32，每卡 16。无额外 FULL 权重。使用原 timestamp 在三路视频按半帧容差取 RGB，等比缩放补边至 224。训练使用固定上游默认增强，顶视随机裁剪和旋转，三路颜色扰动。逐样本取原任务英文并在补维前编码状态，256 token 上限，溢出即报错。

C 从 30 Hz 原始 effort 的前 14 轴取 [t−4,t] 均值。训练起点按清单每 8192 个一批，OpenPI RunningStats 用 float64 统计状态和全部 50 步绝对动作的 q01/q99。模型内部补至 32 维。RTC 均匀取 0 至 9，已承诺前缀用干净动作，剩余时步平均速度平方误差。AdamW、裁剪 1、无 EMA、1k warmup、30k 余弦调度均沿用锁定版本，分段续训不重置。

本仓库提供训练与输入核验。check 不执行模型验证推理。正式评测另依联合协议，复用本组统计量，关闭增强，固定验证清单顺序、d=0、相同推理噪声和十步采样，仅比较反归一化后的前 16 维。负载有效位、突变和跨录制配对仍需结合原始记录复核。

### CPU 自测

```bash
export PYTHONPATH="$PWD/openpi-base/src:$PWD/openpi-base:$PWD/openpi-base/packages/openpi-client/src"
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 openpi-base/.venv/bin/python test_r1.py -v
```

测试用合成数值、视频、小型优化器断点和完整训练计算图形状检查。GPU 显存、吞吐和真实样本仍以双方实测为准。
