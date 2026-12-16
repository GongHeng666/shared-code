# TRON2 密封条 R2.0｜服务器交接与使用

## 直接复制给服务器 Codex

```text
请实际执行 TRON2 R2.0 训练，不只是给出命令。当前是合作方双 A800，只跑 R2-A-42，seed 42，累计目标 30000 步。不要自动跑 B、C。
定位 GongHeng666/shared-code，先确认仓库、main 分支、工作树及是否有训练正在使用该目录。干净且空闲时 git pull --ff-only；没有仓库才克隆 https://github.com/GongHeng666/shared-code.git。阅读根目录 R2_HANDOFF.md，核实训练基线 d20f2ff 和本机数据、权重、双卡、空间、已有断点。遇到本地冲突、资源未分配、路径不明或版本不符先停下报告。
沿用本机可信 .env 和 12 月 15 日 LeRobot v2.1。按文档执行 check → 100 → 2000 → 30000，每步均带 --r2，逐关验收，正常自动继续，中断从本组完整断点恢复。每 2000 步保存完整断点，10k、20k、24k 不停训。预留 15 份完整断点及临时写入空间。用本机作业调度器或允许的持久会话，保存日志。不要改训练代码、数据、指纹、超参数或覆盖旧实验。不要上传数据、日志、权重。
请先回报预检结果和作业标识；逐关报告实际步数、loss、梯度、吞吐、八类计数、最新完整断点、日志位置和查看命令。失败立即停止，给首个错误和建议。只启动未完成时明确说运行中，不能据此宣布训练完成。
```

**换机器时先改指令第一行。** 合作方 A 为 16 维关节与夹爪；A 存档并获确认后，B 独立从官方基座开始，加双手位姿至 30 维。我方双 A100 用 C，加 14 轴因果负载至 30 维。每组独占两张分配卡，不串用断点。若仅做环境验收，把上限改成 100。

## 1. 版本、数据和环境

代码基线 `d20f2ff8374066a4e38f8be25147590281ec0613`。文档提交在其后。进入仓库根目录，在 Bash 中检查；命令失败不要往下执行。

```bash
git --no-pager status -sb
git rev-parse HEAD
git merge-base --is-ancestor d20f2ff HEAD
git --no-pager diff --exit-code d20f2ff HEAD -- r1.py samples.py samples_r2.py r2.toml r2_windows.tsv run.sh base_assets.py base.lock
sha256sum r2_windows.tsv
nvidia-smi
```

索引 SHA256：`29a25248186eabbdc378da3a081ea6b85d01a46d100dd481f56b69bd148d4f34`。原 R1 环境可复用。首次安装按 [README 快速开始](./README.md#快速开始) 执行 `./setup.sh`，参考 [env.example](./env.example) 设置本机 `.env`。不要重新初始化已工作的环境。上游 `openpi-base` 必须干净且为 `3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f`。

|变量|检查内容|
|---|---|
|`HF_LEROBOT_HOME`|父目录含 `seal1215_train_lerobotv2_1` 和 `seal1215_val_lerobotv2_1`，不是单个 split|
|`R1_WINDOWS`|原 `00_R1_windows.csv`，975 个区间；不能改指向 TSV|
|`R1_BASE`|官方 JAX π0.5 base 的 `params` 目录，内含 `_METADATA`，不是 R1 训练产物|
|`OPENPI_DATA_HOME`|包含 `big_vision/paligemma_tokenizer.model`|
|`CUDA_VISIBLE_DEVICES`|仅两张已分配的空闲卡，注意 `.env` 会覆盖外部变量|
|`R1_RUNS`|可写、持久、空间足够保存完整模型和优化器断点；不清理他人文件|

确认 `.env` 来源可信后执行。已有基座先离线校验；缺权重时经授权才运行 `./base.sh` 下载约 12.4 GB。哈希冲突不能覆盖。

```bash
source .env
GROUP=A  # 仅按授权改为 B 或 C；换终端需重新设置
OUT="${R1_RUNS:?}/R2-${GROUP}-42"
mkdir -p "$R1_RUNS"
df -h "$R1_RUNS"
./base.sh --verify-only
./run.sh check "$GROUP" --r2 --seed 42
```

## 2. 验收后按累计步数运行

`check` 会重算分段并比对提交的区间、抽查视频、生成训练统计量和首批记录。读全量视频计算摘要可能较慢。**这不是模型推理或成功率评测。** 不要使用 README 后半部分的 R1 四类数值、首行或不带 `--r2` 的命令。

|顺序|训练起点|验证起点|采样 %|
|---|---:|---:|---:|
|S1 抓取递送|61551|6540|10|
|S2.1 右对齐下放|20145|2642|20|
|S2.2 右松爪|1372|190|12|
|S2.3 右压紧|38490|6289|13|
|S3.1 左松爪|1240|146|10|
|S3.2 左压紧|34497|4882|15|
|S3.3 撤手|9182|1048|8|
|FULL 完整流程|64011|8682|12|
|合计|230488|30419|100|

确认可训练参数 872,771,344，输出是 `R2-组名-42` 而非 `E-组名-42`。检查 `$OUT` 下 `identity.json`、`first32.json`、`norm_stats.json`，首批 32 条、动作 50×16、八条提示词对应 [r2.toml](./r2.toml)。保留 H50、模拟 RTC 延迟 0–9、全局 batch 32、256 token、30k 学习率曲线和原损失。没有新事件头或自动调度。

以下每次仅运行一行，通过该关才执行下一行。使用调度器记录标准输出和错误；如用持久 Bash 会话，确保在仓库根目录重新设置上述变量，启用 `set -o pipefail`，避免 `tee` 掩盖训练失败。

```bash
set -o pipefail
./run.sh train "$GROUP" --r2 --seed 42 --to 100   2>&1 | tee -a "$OUT/train-100.log"
./run.sh train "$GROUP" --r2 --seed 42 --to 2000  2>&1 | tee -a "$OUT/train-2000.log"
./run.sh train "$GROUP" --r2 --seed 42 --to 30000 2>&1 | tee -a "$OUT/train-30000.log"
```

每关要求退出码 0、目标步完整保存于 `$OUT/checkpoints/步数/`，且 `metrics.jsonl` 末条对应目标步，指标有限、`grad_norm > 0`、`truncated = 0`。`task_counts` 是累计抽样次数，不是独立示教数。

|步数|按上表顺序的预期累计 task_counts|额外检查|
|---|---|---|
|100|320,640,384,416,320,480,256,384|核对 `weights-1.json` 和 `weights-100.json`；冻结部分不变，100 步时可训练模块均变化|
|2000|6400,12800,7680,8320,6400,9600,5120,7680|检查最近多条 loss、梯度、吞吐与剩余空间；首个 100 步含编译，不据此估时|
|30000|96000,192000,115200,124800,96000,144000,76800,115200|确认 15 份每 2k 的完整断点，重点核对 10k、20k、24k、30k；交接统计量、指标和版本|

```bash
tail -n 3 "$OUT/metrics.jsonl"
ls -lh "$OUT/checkpoints/"
```

## 3. 续训、故障与交付

- 已有同组任务在跑：只查看，不重复启动。意外中断时确认没有写入中的作业，核实身份、日志和最新完整 Orbax 断点，重跑**尚未达到**的目标；不要仅凭日志步数判断。已完成的关卡不重跑，100 步临时断点可能在 2k 后清理。
- 数据不符、身份冲突、显存不足、磁盘不足、非有限指标或写盘失败：停下报告。不要重写索引、删除身份文件、放宽检查或改 batch。新实验必须另设输出根目录。
- 分段不改视频，最多共享松爪前 15 帧。开爪依据命令，压紧和撤手是代理标签。30k 时右、左松爪起点平均复用约 84、77 次。训练后由现场团队对比中间和最终模型，复核是否提前松爪、能否按时松爪和连续压紧。服务器任务不操作机器人。
- 按以下格式回报，不把原始记录或权重发到 GitHub：

```text
组别 / commit / GPU 分配 / 作业 ID：
check 结果、训练与验证起点数：
状态（运行中/完成/中断）、实际步数、最新完整断点：
loss、grad_norm、samples_per_second、truncated、task_counts：
输出目录、日志查看命令、下一步或首个报错：
```
