# baidupcs：百度网盘登录、上传和下载

封装第三方 [BaiduPCS-Go v4.0.2](https://github.com/qjfoidnh/BaiduPCS-Go/releases/tag/v4.0.2)，安装时自动下载并校验固定版本的 Linux amd64 安装包，依赖系统 Python 3。客户端、版本信息在 `vendor/`，登录态及缓存在 `.private/`。

```bash
tools baidupcs              # 数字菜单，逐项输入
tools baidupcs -h           # 直接命令帮助
tools baidupcs login
tools baidupcs diagnose     # 无凭据输出的目录访问诊断
tools baidupcs upload "./model.zip" "/Checkpoints"
tools baidupcs download "/Datasets/example.zip" "./datasets"
tools baidupcs upload "./my data" "/Datasets" --overwrite
tools baidupcs download "/Datasets/example.zip" "~/datasets" --overwrite
tools baidupcs download "/Datasets/example.zip" "./datasets" --mode pcs
```

- 参数统一是 **来源、目标目录**。本地指运行本命令的服务器；支持 `~`、相对路径。数字菜单中含空格的路径直接输入即可，一行命令需加引号。网盘路径从 `/` 开始。
- 来源可以是文件或目录；目标始终是目录，保留来源名称，缺失目标目录自动创建。同名文件默认跳过，`--overwrite` 才覆盖。
- 只下载自己网盘内的内容。分享链接先在百度网盘中转存，再使用对应网盘路径下载。
- 前台显示原生进度、速度和结果。一行命令结束后退出；菜单中完成、失败或取消后返回功能菜单。上传使用四线程、单文件并行、最多三次重试并跳过秒传；下载保留客户端原生校验和续传能力，上传中断不支持断点续传。
- 下载默认 `locate` 模式，也可选 `pcs` 或 `stream`。三种模式都需要先读取网盘文件信息；目录接口返回 `-6` 时先诊断，不直接认定 Cookie 已失效。
- 只在本工具子进程中对百度域名设置 `NO_PROXY`，不修改系统或其他程序的代理。

## 登录

浏览器登录 `https://pan.baidu.com/`，推荐运行 `tools baidupcs login` 后选默认模式 1，使用完整 Cookie。从 Network 中找到 `pan.baidu.com` 刷新后的请求 → Request Headers → Cookie，复制完整值，不能用 Set-Cookie。登录后会额外确认目录可读取，避免仅显示账号登录成功却无法下载。

模式 2 仍支持独立字段：F12 → Application → Cookies，复制名称恰好为 `BDUSS` 的 Value；`STOKEN` 可选。输入不显示、不进 shell 历史，不保存登录输出；不要把 Cookie 发到聊天或截图。已有有效登录态会直接复用，无需每次登录。

## 数字菜单

```text
$ tools baidupcs
百度网盘：
1. 上传
2. 下载
3. 登录
0. 返回
请选择：1
本地来源（文件或整个目录） [.]：
网盘目标目录 [/Uploads]：
同名文件处理：1 跳过，2 覆盖 [1]：

将执行：
tools baidupcs upload . /Uploads
回车执行，输入 0 返回：
```

每项回车使用方括号中的默认值，也可直接输入新值；错误输入在当前项重试。预览前不启动传输、不创建下载目录，默认上传来源 `.` 表示当前工作目录，直接回车会上传该目录；预览中的本地路径转为绝对路径，命令可复制执行。

## 下载目录浏览

选择 `2 下载` 后，从网盘根目录列出真实的文件夹、文件名和大小：

- 输入目录序号进入下一级；输入 `0` 回到上一级，根目录保持在根目录。
- 输入文件序号选中文件，再按回车确定；文件选择中 `0` 返回所在目录。
- 浏览目录时直接回车，选择下载整个当前目录。
- `n` / `p` 翻页，每页显示 20 项；`q` 或 Ctrl+C 取消。

接着浏览本地保存位置：从**启动 tools 时的当前工作目录**开始，只列子目录。数字进入下一级、`0` 上一级，回车保存到当前目录。此过程不改变终端工作目录。

选择完后再选同名处理与下载模式，预览完整命令并确认执行。下载只支持自己网盘里的内容，不自动解析分享链接。

若只出现“当前下载最大并发量”“下载结束”而没有“加入下载队列”，表示没有创建任务，不是下载成功。新版会提前检查目录授权和实际路径，并显示原因。网络超时会单独提示；模式对应的链接错误由原客户端显示，不能仅凭退出码确定原因。

遇到“账号登录成功但目录拒绝”时，先运行 `tools baidupcs diagnose`。它只输出登录字段是否存在，以及原生客户端、百度 HTTPS 直连目录接口的结果，不显示凭据、账号或网盘文件名，也不下载文件：

- 两种目录请求都成功：可重新尝试下载，之前可能是暂时性拒绝。
- HTTPS 接受身份、原生客户端失败：保留登录态，反馈诊断输出，检查客户端请求或网络差异。
- HTTPS 也返回 `-6`：从浏览器网盘页面中成功的 `api/list` 请求复制完整 Cookie，再登录。
- HTTPS 超时或非正常响应：检查新机器的网络，不能据此直接认定 Cookie 失效。

诊断 HTTPS 请求直连百度，且不跟随重定向。诊断不会覆盖已保存的 Cookie。

`0` 返回上层；直接运行本工具时返回终端。参数输入或传输时 `Ctrl+C` 取消当前操作，`Ctrl+D` 退出工具。登录先隐藏输入凭据，预览只显示 `tools baidupcs login`，确认后提交，不会再次询问凭据。菜单不会清屏。

固定默认值在本工具的 `defaults.json`，不保存上次输入：

| 配置 | 默认值 |
| --- | --- |
| `upload_source` | `.` |
| `upload_destination` | `/Uploads` |
| `download_source` | `/`，网盘浏览起始目录 |
| `overwrite` | `false`（跳过） |
| `download_mode` | `locate` |

来源可为整个目录，直接采用目录默认值会处理该目录内容。下载的本地保存位置从启动工作目录浏览，不再使用固定的 `download_destination`。下载模式菜单为 `1 locate`、`2 pcs`、`3 stream`。默认值修改后重新进入工具生效；一行命令仍以显式参数为准。

交互只在本工具的 `ui.py` 中实现，`run` 提供公共执行逻辑，顶层不依赖这两个文件的内部接口。一行调用适合脚本，失败返回非零，取消返回 130。
