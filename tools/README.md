# tools：个人命令行工具集

互相独立的小工具，统一入口管理。依赖系统 Python 3，无需 pip 安装。

```bash
tools                    # 数字菜单选择工具
tools -h                 # 列出工具
tools baidupcs -h         # 查看工具帮助
tools baidupcs            # 直接进入百度网盘数字菜单
```

| 工具 | 用途 | 命令 |
| --- | --- | --- |
| baidupcs | 百度网盘登录、上传和下载 | `tools baidupcs` |

## 一键安装

支持 **Linux x86_64、Bash、Python 3.8+、Git**，无需 sudo 或 pip。
首次安装需连接 GitHub，自动下载 BaiduPCS-Go v4.0.2（约 5.3 MB），校验安装包和客户端 SHA256。

```bash
git clone --depth 1 https://github.com/GongHeng666/shared-code.git "$HOME/shared-tools" && source "$HOME/shared-tools/tools/install.sh"
```

已下载仓库或 ZIP 并解压的用户，进入仓库的 `tools/` 目录运行：

```bash
source ./install.sh
```

看到“已安装”后即可运行 `tools`。若使用 `bash install.sh` 安装，当前终端需运行
`export PATH="$HOME/.local/bin:$PATH"`，新 Bash 终端自动生效。

安装器将 `~/.local/bin/tools` 链接到本目录，向 `~/.bashrc` 添加一条 PATH 配置；重复安装不会重复追加。
**安装后请保留工具目录，不要删除或移动。** 已有非符号链接的同名命令会阻止安装，不会被覆盖。
客户端校验正确时直接复用，下载失败时重新运行安装命令即可。

## 开始使用

```bash
tools -h                         # 检查安装
tools baidupcs login              # 隐藏输入自己的 Cookie 登录
tools baidupcs diagnose           # 检查网盘目录访问
tools baidupcs                    # 菜单选择上传或下载
# 或使用一行命令：
tools baidupcs upload "./example.zip" "/Uploads"
tools baidupcs download "/Uploads/example.zip" "./downloads"
```

上传、下载及登录教程见 [baidupcs/README.md](baidupcs/README.md)。操作的本地路径属于运行命令的机器。
默认上传来源为当前工作目录 `.`，请确认预览后执行；可编辑 `baidupcs/defaults.json` 修改默认值。
每位使用者需要自行登录。登录态在 `baidupcs/.private/`，权限受限并排除 Git；不要分享这个目录。

## 更新、卸载与检查

在安装目录运行 `git pull --ff-only`，然后 `source ./install.sh`。
卸载时仅删除指向本工具的 `~/.local/bin/tools` 符号链接，再按需删除工具目录（包含本机登录态）。
`~/.local/bin` 也可能被其他程序使用，PATH 配置可以保留。

离线检查（不访问网盘，不需要登录）：

```bash
python3 -m unittest discover -s tests -v
```

第三方客户端固定版本、来源和许可证见 [baidupcs/vendor/README.md](baidupcs/vendor/README.md)。

## 新增工具

顶层仅读取 `tools.json`，按登记顺序显示菜单，启动对应入口，不导入工具代码，也不处理工具参数。
工具退出后回到顶层菜单，`0` 退出；调用时保持原工作目录。

新增独立工具入口和 README，然后在 `tools.json` 登记：

```json
{
  "baidupcs": {
    "description": "百度网盘上传和下载",
    "entry": "baidupcs/run"
  }
}
```

`entry` 可以是相对此目录的路径，也可以是绝对路径；入口必须可执行，支持 `-h`。
各工具自行管理菜单、默认配置、依赖和运行数据。修改工具位置只需更新登记入口，不必改顶层代码。
同步维护上表；开发约定见 [AGENTS.md](AGENTS.md)。
