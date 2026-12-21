"""Numbered menus and parameter prompts, local to this tool."""
import json
from pathlib import Path
import posixpath
import shlex


def choose(label, options, default=None):
    text = "，".join(f"{key} {value}" for key, value in options.items())
    suffix = f" [{default}]" if default is not None else ""
    while True:
        answer = input(f"{label}：{text}{suffix}：").strip() or default
        if answer in options:
            return answer
        print("请输入选项中的数字。")


def ask_path(label, default, kind):
    while True:
        value = input(f"{label} [{default}]：").strip() or default
        try:
            if not value or "\0" in value:
                raise ValueError("路径不能为空或包含空字符。")
            if kind == "remote":
                if not value.startswith("/"):
                    raise ValueError("网盘路径必须从 / 开始。")
                return value
            path = Path(value).expanduser().absolute()
            if kind == "source" and not (path.is_file() or path.is_dir()):
                raise ValueError("本地来源必须是已存在的文件或目录。")
            if kind == "destination":
                ancestor = next(p for p in (path, *path.parents) if p.exists())
                if not ancestor.is_dir():
                    raise ValueError("本地目标或其父路径不是目录。")
            return str(path)
        except (OSError, ValueError) as exc:
            print(f"输入无效：{exc}")


def confirm(argv):
    print("\n将执行：\n" + shlex.join(["tools", "baidupcs", *argv]))
    while True:
        answer = input("回车执行，输入 0 返回：").strip()
        if answer in ("", "0"):
            return answer == ""
        print("请直接回车执行，或输入 0 返回。")


def report(code):
    if code == 0:
        print("\n[完成] 操作成功。")
    elif code == 130:
        print("\n[取消] 任务已中断。")
    else:
        print(f"\n[失败] 操作未完成，退出码：{code}；请查看上方错误。")


def show_entries(title, current, entries, page):
    page_size = 20
    last = max(0, (len(entries) - 1) // page_size)
    page = min(max(page, 0), last)
    print(f"\n{title}：{current}  （第 {page + 1}/{last + 1} 页）")
    for index in range(page * page_size, min(len(entries), (page + 1) * page_size)):
        entry = entries[index]
        kind = "目录" if entry["is_dir"] else "文件"
        print(f"{index + 1}. [{kind}] {entry['name']}  {entry.get('size', '')}")
    if not entries:
        print("（空目录）")
    print("0. 上一级目录；回车确定当前目录；n/p 翻页；q 取消")
    return page, input("请选择：").strip()


def browse_remote(list_remote, start="/"):
    current = posixpath.normpath(start)
    loaded = None
    page = 0
    while True:
        if loaded != current:
            print("正在读取网盘目录……", flush=True)
            entries = list_remote(current)
            loaded, page = current, 0
        page, answer = show_entries("网盘来源", current, entries, page)
        if answer == "":
            return current
        if answer == "q":
            return None
        if answer == "0":
            current = posixpath.dirname(current.rstrip("/")) or "/"
        elif answer in ("n", "p"):
            page += 1 if answer == "n" else -1
        elif answer.isdigit() and 1 <= int(answer) <= len(entries):
            entry = entries[int(answer) - 1]
            if entry["is_dir"]:
                current = entry["path"]
            else:
                print(f"\n已选择文件：{entry['path']}  {entry['size']}")
                while True:
                    confirm_file = input("回车确定文件，输入 0 返回目录：").strip()
                    if confirm_file == "":
                        return entry["path"]
                    if confirm_file == "0":
                        break
                    print("请直接回车或输入 0。")
        else:
            print("请输入显示的序号、0、n、p 或 q。")


def browse_local():
    current = Path.cwd()
    loaded = None
    page = 0
    while True:
        if loaded != current:
            directories = []
            try:
                children = list(current.iterdir())
            except OSError as exc:
                print(f"无法读取目录：{exc}")
                if current == current.parent:
                    return None
                current = current.parent
                continue
            for path in children:
                try:
                    if path.is_dir():
                        directories.append(path)
                except OSError:
                    continue
            directories.sort(key=lambda path: path.name.casefold())
            entries = [{"name": path.name, "path": path, "is_dir": True} for path in directories]
            loaded, page = current, 0
        page, answer = show_entries("本地保存位置", str(current), entries, page)
        if answer == "":
            return str(current)
        if answer == "q":
            return None
        if answer == "0":
            current = current.parent
        elif answer in ("n", "p"):
            page += 1 if answer == "n" else -1
        elif answer.isdigit() and 1 <= int(answer) <= len(entries):
            current = entries[int(answer) - 1]["path"]
        else:
            print("请输入显示的目录序号、0、n、p 或 q。")


def transfer_args(operation, defaults, list_remote):
    if operation == "upload":
        source = ask_path("本地来源（文件或整个目录）", defaults["upload_source"], "source")
        destination = ask_path("网盘目标目录", defaults["upload_destination"], "remote")
    else:
        source = browse_remote(list_remote, defaults["download_source"])
        if source is None:
            return None
        destination = browse_local()
        if destination is None:
            return None
    overwrite = choose("同名文件处理", {"1": "跳过", "2": "覆盖"}, "2" if defaults["overwrite"] else "1")
    args = [operation, source, destination]
    if overwrite == "2":
        args.append("--overwrite")
    if operation == "download":
        modes = {"1": "locate", "2": "pcs", "3": "stream"}
        default = next(key for key, mode in modes.items() if mode == defaults["download_mode"])
        args.extend(["--mode", modes[choose("下载模式", modes, default)]])
    return args


def menu(execute, collect_login, submit_login, list_remote):
    try:
        defaults = json.loads(Path(__file__).with_name("defaults.json").read_text(encoding="utf-8"))
        for key in ("upload_source", "upload_destination", "download_source"):
            if not isinstance(defaults[key], str):
                raise ValueError(f"{key} 必须为路径字符串。")
        if not isinstance(defaults["overwrite"], bool) or defaults["download_mode"] not in ("locate", "pcs", "stream"):
            raise ValueError("overwrite 必须是布尔值，download_mode 应为 locate、pcs 或 stream。")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"默认配置读取失败：{exc}；请检查本工具的 defaults.json。")
        return 1
    while True:
        try:
            print("\n百度网盘：\n1. 上传\n2. 下载\n3. 登录\n0. 返回")
            action = input("请选择：").strip()
            if action not in ("0", "1", "2", "3"):
                print("请输入菜单中的数字。")
                continue
            if action == "0":
                return 0
            if action == "3":
                credentials = collect_login()
                if confirm(["login"]):
                    report(submit_login(credentials))
                else:
                    print("[取消] 未执行登录。")
                del credentials
            else:
                args = transfer_args("upload" if action == "1" else "download", defaults, list_remote)
                if args is not None and confirm(args):
                    report(execute(args))
                else:
                    print("[取消] 未执行传输。")
        except KeyboardInterrupt:
            print("\n[取消] 当前操作已中断。")
        except EOFError:
            print("\n已退出百度网盘工具。")
            return 0
        except (OSError, ValueError) as exc:
            print(f"[失败] {exc}")
