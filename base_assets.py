"""Download only the locked JAX params and PaliGemma tokenizer, or verify offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

LOCK = json.loads(Path(__file__).with_name("base.lock").read_text())
STORAGE = "https://storage.googleapis.com"
BASE_URL = STORAGE + "/openpi-assets/checkpoints/pi05_base/params/"
TOKEN = "big_vision/paligemma_tokenizer.model"


def paths():
    base = (
        Path(os.getenv("R1_BASE", "../tron2_models/base/pi05_base/params"))
        .expanduser()
        .resolve()
    )
    cache = (
        Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve()
    )
    return base, cache / TOKEN


def verify(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError(f"Wrong size: {path}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != spec["sha256"]:
        raise ValueError(
            f"SHA256 mismatch: {path}. Move the invalid file aside before retrying."
        )
    return actual


def fetch(path, spec, url):
    if path.exists():
        return verify(path, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print("Downloading", path.name, spec["size"], flush=True)
    with part.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        if path.exists():
            return verify(path, spec)
        failures = 0
        while True:
            offset = part.stat().st_size
            try:
                if offset > spec["size"]:
                    out.truncate(0)
                    offset = 0
                if offset < spec["size"]:
                    request = Request(
                        url, headers={"Range": f"bytes={offset}-"} if offset else {}
                    )
                    with urlopen(request, timeout=120) as response:
                        if response.status == 200:
                            out.truncate(0)
                        elif response.status != 206 or not response.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {offset}-"):
                            raise OSError("Unexpected byte range")
                        shutil.copyfileobj(response, out, 1024 * 1024)
                        out.flush()
                size = part.stat().st_size
                if offset < size < spec["size"]:
                    print(path.name, size, "/", spec["size"], flush=True)
                    failures = 0
                    continue
                if size != spec["size"]:
                    raise OSError("Incomplete download")
                try:
                    actual = verify(part, spec)
                except ValueError:
                    out.truncate(0)
                    raise
                part.replace(path)
                return actual
            except (OSError, ValueError, HTTPException) as exc:
                out.flush()
                failures = 0 if part.stat().st_size > offset else failures + 1
                if failures >= 5:
                    raise
                print(path.name, exc, "retrying", flush=True)
                time.sleep(2**failures)


def prepare(download=False):
    base, tokenizer = paths()
    jobs = [
        (name, base / name, spec, BASE_URL + name + "?generation=" + spec["generation"])
        for name, spec in LOCK["params"].items()
    ]
    jobs.append(("tokenizer", tokenizer, LOCK["tokenizer"], STORAGE + "/" + TOKEN))

    def process(job):
        name, path, spec, url = job
        return name, fetch(path, spec, url) if download else verify(path, spec)

    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(process, jobs))
    hashes.pop("tokenizer")
    extra = {
        str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()
    } - hashes.keys()
    if extra:
        raise ValueError(f"Unexpected files in base params: {sorted(extra)}")
    print(f"Verified {len(hashes)} pi05_base files and PaliGemma tokenizer (SHA256)")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    prepare(not parser.parse_args().verify_only)
