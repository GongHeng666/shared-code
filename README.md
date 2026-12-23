# shared-code

## R5 当前交付 · 94 条 Stage4 双 LoRA

**本轮只跑 Stage4，不单训 FULL20。** 按 [R5 SOP 开头的交接步骤](./R5_SOP.md) 准备环境和网盘四个文件，执行 `./stage4.sh train --data /data/R5_1223_94 --to 100`。无需解压、编辑 CSV 或准备 MCAP。原有 `run_r5.sh` 不是本批入口。

### 历史分目录方案（不适用本批）

先读 [采集、审核、训练和验收 SOP](./R5_SOP.md)。首批 20 条用 `full20`（18 训、2 验、仅 FULL），完整批用 `mix`（170/180 条、十任务）。两者分别从官方基座启动，使用 [R5 英文指令](./prompts_r5.csv) 和 [配额](./collection_r5.csv)，不使用下方旧版窗口和启动命令。

## R4-B Mix · 双腕空间残差与十种指令

[单机 4 / 8 卡 A100 训练、验收与恢复说明](./R4_HANDOFF.md)。[网盘下载清单、校验与解压](./R4_HANDOFF.md#r4-数据要求)。入口为 `./r4/run.sh`，全局 batch 24，目标 20000 优化步。请先阅读交接中的数值异常记录，运行 test 和 check。

## R2.0 · 12 月 15 日 v2.1 数据分段重训

服务器执行请先看 [R2 交接与使用文档（含 Codex 指令）](./R2_HANDOFF.md)。合作方先 A；下方 C 是我方示例。

在已配好 R1 的服务器仓库执行，保留原 `.env`、训练/验证目录及 `00_R1_windows.csv`。无需重传视频。C 可换成 A 或 B。**必须带 `--r2`**，否则是原 R1。

```bash
git pull --ff-only
./run.sh check C --r2
./run.sh train C --r2 --to 100
# 检查首批、loss、各模块更新和检查点，确认正常后再逐步执行：
./run.sh train C --r2 --to 2000
./run.sh train C --r2 --to 30000
```

从官方 π0.5 base 独立初始化，输出到 `R1_RUNS` 下的 `R2-C-42`，不续接 R1。H50、RTC 延迟 0–9、损失和网络结构不变。`check` 会从原始命令和末端状态重算两份索引，对照 [匿名起点区间](./r2_windows.tsv)（左闭右开），不一致即停止。归一化用未加权的训练起点，验证集不重采样。推理分段指令按 [P3 配置](./r2.toml) 手动切换，FULL 沿用原指令。

|任务|训练起点|验证起点|每 100 次抽样|
|---|---:|---:|---:|
|S1 抓取递送|61551|6540|10|
|S2.1 右侧对齐下放|20145|2642|20|
|S2.2 右松爪|1372|190|12|
|S2.3 右压紧|38490|6289|13|
|S3.1 左松爪|1240|146|10|
|S3.2 左压紧|34497|4882|15|
|S3.3 撤手|9182|1048|8|
|FULL 全流程|64011|8682|12|

仅保留原 R1 合法窗口内可分段的起点。右对齐动作最晚止于首次开爪前，松爪窗口从首次开爪前 1–15 帧开始并持续开至窗口结束；两段最多共享 0.5 秒，不跨原任务界限补帧。再次连续闭爪 5 帧代理压紧起点，双腕前向坐标最小值最后一次超过 0.5 后估计撤手边界，提前 15 帧留上下文。这些是候选标签，不能证明实际接触或脱手。未明确归属的过渡窗口不参与分段训练。

右/左松爪来自 94/103 个训练 episode，3 万步时平均每个松爪起点约复用 84/77 次。抽样比例不等于 RTC 掩码后有效事件比例。2k 验收通过后直接续至 30k，每 2k 保存完整断点。训练后对比 10k、20k、24k、30k 的松爪及提前释放情况。

## TRON2 密封条 R1 双卡训练 · 每组 30,000 步

**首轮 A、B、C 各更新 30,000 次，seed 42，全局 batch 32。** 每组共消费 960,000 个样本。100 和 2,000 步检查通过后直接续至 30,000，途中自动保存 10,000 和 20,000 步对照点。合作方先 A 后 B，我方同期跑 C。

双方固定到此仓库同一提交。按 2026-12-16 团队简版，语言主干 LoRA rank/alpha 16，动作专家全调，视觉编码器、连接层、动作与时间投影全调。三组各训练一个联合策略，均从同一 π0.5 base 独立初始化。首轮 seed 42，复核时可加 `--seed 7`。

|入口|首轮设备与顺序|输入|物理输出|
|---|---|---|---|
|`train_A.sh`|合作方 2×A800 先跑|左右关节和夹爪 16 维|50×16|
|`train_B.sh`|合作方 A 完成 30k 并存档后|A 加两手位姿 30 维|50×16|
|`train_C.sh`|我方 2×A100 与 A 同期|A 加 14 轴负载 30 维|50×16|

### 快速开始

需要 Linux、Git、[uv](https://docs.astral.sh/uv/)、两张可用 GPU 和兼容 CUDA 12 的驱动。双方单独接收同一份 12-15 数据及 `00_R1_windows.csv`。默认把两个解压目录和 CSV 放在 `/data/seal1215/`。服务器需要能访问 GitHub、依赖源和 Google Cloud Storage，也可以离线复用已校验的权重。

```bash
git clone https://github.com/GongHeng666/shared-code.git
cd shared-code
./setup.sh
# 数据位置或卡号与默认值不同时，先编辑 .env
./base.sh
./doctor.sh
git rev-parse HEAD
```

已克隆旧版的机器先在仓库内执行 `git pull --ff-only`，再从 `./setup.sh` 开始。安装会保留已有 .env，双方应核对最后打印的提交号。旧版 835fdde 的断点可复用，程序只在旧代码指纹已知且数据、基座、训练配方、首批等核验一致时继续，旧身份文件备份为 identity-835fdde.json。已完成 10k 的组可以直接执行对应的 30k 命令，不必重跑前两阶段。

### 统一基座与分词器

采用 [Physical Intelligence 官方 OpenPI 基座列表](https://github.com/Physical-Intelligence/openpi#base-models)中的 **JAX π0.5 base**，地址为 `gs://openpi-assets/checkpoints/pi05_base`。直接查看[官方 params 对象清单](https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_base%2Fparams%2F)及 [PaliGemma 分词器](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)。

- `./base.sh` 从官方存储按 [base.lock](base.lock) 中的对象版本下载 20 个 params 文件（12,441,721,931 字节）及分词器。中断后重跑相同命令即可续传。已存在的文件只做校验，冲突时保留原文件并报错。
- 已有权重可在 .env 中指定 R1_BASE 和 OPENPI_DATA_HOME，执行 `./base.sh --verify-only` 全离线校验。分词器位置为 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`。每次 check 和 train 都逐文件核对 SHA256。
- 只下载 JAX 参数。各组训练归一化由同一训练清单重算。请为每组预留 15 份完整断点及临时写入空间。

|.env 变量|新安装默认值|用途|
|---|---|---|
|HF_LEROBOT_HOME|/data/seal1215|含 train 和 val 两个目录的父目录|
|R1_WINDOWS|/data/seal1215/00_R1_windows.csv|共用窗口清单|
|R1_BASE|$PWD/.models/pi05_base/params|应直接包含 _METADATA|
|OPENPI_DATA_HOME|$PWD/.models/cache|分词器缓存|
|R1_RUNS|$PWD/runs|每组独立的日志和断点|
|CUDA_VISIBLE_DEVICES|0,1|按分配的空闲卡号修改|

### 两端执行表

每次只执行一个命令，检查通过后再进入下一列。`--to` 表示累计更新次数。最后一列可省略 `--to 30000`，新任务必须显式跑前两次检查。需要暂停评估时，可在 2k 后使用 `--to 10000` 或 `--to 20000`，随后续至 30k。

|机器与顺序|数据预检|冒烟|排错|正式训练|
|---|---|---|---|---|
|合作方第一轮|`./run.sh check A`|`./train_A.sh --to 100`|`./train_A.sh --to 2000`|`./train_A.sh --to 30000`|
|合作方 A 完成后|`./run.sh check B`|`./train_B.sh --to 100`|`./train_B.sh --to 2000`|`./train_B.sh --to 30000`|
|我方与 A 同期|`./run.sh check C`|`./train_C.sh --to 100`|`./train_C.sh --to 2000`|`./train_C.sh --to 30000`|

### 环境与数据

安装脚本检出 limxdynamics/tron2_openpi 的 `3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f`，用其 uv.lock 和 Python 3.11。首次分词需访问 OpenPI tokenizer 资源，离线机器可预置 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`。

编辑本机 .env 指向数据集父目录、双方共用的原始 CSV、π0.5 JAX 权重的 params 目录和输出位置。正式复现优先双方都执行 setup.sh 并使用默认解释器。仅信任自己创建的 .env，启动脚本会用 Bash 加载它。

在 01 分卷目录执行以下命令，把路径改成 .env 中的 HF_LEROBOT_HOME。保留 SHA256SUMS.txt 与校验结果供对账。

```bash
set -e
sha256sum -c SHA256SUMS.txt
mkdir -p /data/seal1215
for f in *.tar; do tar -xf "$f" -C /data/seal1215; done
```

父目录下应有 seal1215_train_lerobotv2_1 和 seal1215_val_lerobotv2_1。旧版 CSV 的 SHA256 为 `731e2964982fe3dfdaccb9a9fadb1d5390ea7eb3b60e10325d90c03387ba2529`。读取时兼容首列“那个split”和“split”，锁定规范化后的清单内容和行序。当前网盘版 SHA256 为 `521b6c8d95b4376c8f7f663f8508f5e9885333efed76f2223a3c92f787d0e10c`。为方便核对文件指纹，同一组实验沿用相同字节的文件。无需旧 YAML 或补丁。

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

- 100 步检查 weights-1.json、weights-100.json 和 metrics.jsonl。冻结部分 SHA256 必须保持一致，100 步时各训练模块哈希应变化。首次吞吐含编译和参数核验耗时。
- 2k 检查损失、梯度、采样比例与吞吐。10k、20k、30k 同点对比。每 2k 保留完整 Orbax 断点，100 步临时断点可能在 2k 后被清理。预留充足磁盘。意外中断重跑相同目标，自动从最新完整断点恢复优化器和样本位置。已完成的目标会拒绝重跑。重新实验用新的 R1_RUNS。
- 输出位于 `$R1_RUNS/E-C-42/` 等目录。交接训练记录、版本、归一化和 `checkpoints/{10000,20000,30000}/`。该目录含 params、train_state 及 assets。B 只读取自己的断点。若显存不足，双方先统一分片或累积方案再更改脚本。
- 日志和首批文件含原始数值、文件指纹或路径。请勿把它们、数据或权重推到代码仓库。

### 复现口径

按清单顺序展开 [start,stop_exclusive)，PCG64(seed + epoch) 全排列，跨轮补齐全局 32，每卡 16。无额外 FULL 权重。使用原 timestamp 在三路视频按半帧容差取 RGB，等比缩放补边至 224。训练使用固定上游默认增强，顶视随机裁剪和旋转，三路颜色扰动。逐样本取原任务英文并在补维前编码状态，256 token 上限，溢出即报错。

C 从 30 Hz 原始 effort 的前 14 轴取 [t−4,t] 均值。训练起点按清单每 8192 个一批，OpenPI RunningStats 用 float64 统计状态和全部 50 步绝对动作的 q01/q99。模型内部补至 32 维。RTC 均匀取 0 至 9，已承诺前缀用干净动作，剩余时步平均速度平方误差。AdamW β=(0.9,0.95)、ε=1e−8、权重衰减 1e−10、裁剪 1、无 EMA、1k warmup 至 2.5e−5、余弦衰减至 30k 的 2.5e−6，分段续训不重置。

本仓库提供训练与输入核验。check 不执行模型验证推理。正式评测另依联合协议，复用本组统计量，关闭增强，固定验证清单顺序、d=0、相同推理噪声和十步采样，仅比较反归一化后的前 16 维。负载有效位、突变和跨录制配对仍需结合原始记录复核。

### CPU 自测

```bash
export PYTHONPATH="$PWD/openpi-base/src:$PWD/openpi-base:$PWD/openpi-base/packages/openpi-client/src"
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 openpi-base/.venv/bin/python -m unittest -v test_assets test_r1
```

测试用合成数值、视频、小型优化器断点和完整训练计算图形状检查。GPU 显存、吞吐和真实样本仍以双方实测为准。
