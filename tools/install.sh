#!/usr/bin/env bash
# Source this script to make tools available in the current Bash session too.

_tools_install() {
    case "${1:-}" in
        -h|--help)
            printf '%s\n' \
                '用法：source ./install.sh' \
                '为当前用户安装 tools 快捷命令，立即生效，并写入 ~/.bashrc。' \
                '也可运行 bash install.sh，随后在新终端使用 tools。' \
                '依赖：Linux x86_64、Python 3.8+；无需 sudo 或 pip。' \
                '首次安装联网下载并校验网盘客户端；工具目录请勿删除或移动。' \
                '重复安装不会重复添加 PATH 配置。'
            return 0
            ;;
    esac
    if [[ $# -ne 0 ]]; then
        printf '不支持的参数；运行 bash install.sh -h 查看帮助。\n' >&2
        return 1
    fi
    if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
        printf '当前版本需要 Linux x86_64。\n' >&2
        return 1
    fi
    if ! command -v python3 >/dev/null 2>&1 ||
        ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))'; then
        printf '需要 Python 3.8 或以上；Debian/Ubuntu 可运行 sudo apt install python3 ca-certificates。\n' >&2
        return 1
    fi

    local root bindir target bashrc path_line item
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
    bindir="$HOME/.local/bin"
    target="$bindir/tools"
    bashrc="$HOME/.bashrc"
    path_line='export PATH="$HOME/.local/bin:$PATH"'

    for item in tools tools.json baidupcs/run baidupcs/install_client.py; do
        if [[ ! -f "$root/$item" ]]; then
            printf '缺少文件：%s，请完整下载仓库或解压工具包。\n' "$root/$item" >&2
            return 1
        fi
    done
    if [[ -e "$target" && ! -L "$target" ]]; then
        printf '%s 已存在且不是符号链接，请先移走或重命名该文件。\n' "$target" >&2
        return 1
    fi
    if [[ -e "$bashrc" && ! -f "$bashrc" ]]; then
        printf '%s 不是普通文件，无法写入 PATH 配置。\n' "$bashrc" >&2
        return 1
    fi

    python3 "$root/baidupcs/install_client.py" || return 1

    chmod u+x "$root/tools" "$root/baidupcs/run" "$root/baidupcs/vendor/BaiduPCS-Go" || return 1
    mkdir -p -- "$bindir" || return 1
    ln -sfnT -- "$root/tools" "$target" || return 1
    touch -- "$bashrc" || return 1
    if ! grep -Fqx -- "$path_line" "$bashrc"; then
        printf '\n%s\n' "$path_line" >> "$bashrc" || return 1
    fi

    case ":$PATH:" in
        *":$bindir:"*) ;;
        *) export PATH="$bindir:$PATH" ;;
    esac
    hash -r
    printf '已安装：%s → %s/tools\n' "$target" "$root"
    if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
        printf '现在可直接运行 tools，新 Bash 终端也会生效。\n'
    else
        printf '新 Bash 终端可直接运行 tools。当前终端立即使用请执行：\n'
        printf 'export PATH="$HOME/.local/bin:$PATH"\n'
    fi
}

if _tools_install "$@"; then
    unset -f _tools_install
else
    unset -f _tools_install
    return 1 2>/dev/null || exit 1
fi
