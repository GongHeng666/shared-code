#!/usr/bin/env python3
"""Install the pinned Linux amd64 client without pip or system changes."""
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = ('https://github.com/qjfoidnh/BaiduPCS-Go/releases/download/v4.0.2/'
       'BaiduPCS-Go-v4.0.2-linux-amd64.zip')
ARCHIVE_SHA256 = 'b5f51388b510433668ca22fa5a1cb8840fb4d9725c5edc830554645010a62339'
BINARY_SHA256 = 'c687ef202e467ea1dfb1bb938a4c0550173d277651e3fbc8a26f37cad2a35359'
MEMBER = 'BaiduPCS-Go-v4.0.2-linux-amd64/BaiduPCS-Go'


def install():
    target = ROOT / 'vendor' / 'BaiduPCS-Go'
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == BINARY_SHA256:
        target.chmod(0o755)
        print('BaiduPCS-Go v4.0.2 校验通过，复用本地客户端。')
        return
    print('正在下载 BaiduPCS-Go v4.0.2（约 5.3 MB）……', flush=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read(16 * 1024 * 1024 + 1)
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('安装包 SHA256 校验失败，未安装。')
    with zipfile.ZipFile(io.BytesIO(archive)) as package:
        binary = package.read(MEMBER)
    if hashlib.sha256(binary).hexdigest() != BINARY_SHA256:
        raise ValueError('客户端 SHA256 校验失败，未安装。')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(binary)
        temporary.chmod(0o755)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print('BaiduPCS-Go v4.0.2 下载并校验完成。')


if __name__ == '__main__':
    try:
        install()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f'客户端安装失败：{exc}；请检查网络后重新运行 install.sh。', file=sys.stderr)
        sys.exit(1)
