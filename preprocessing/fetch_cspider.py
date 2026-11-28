"""下载固定版本的 CSpider 官方完整包，不修改现有 Conda 环境。"""

import argparse
import hashlib
from pathlib import Path
import urllib.request


URL = "https://drive.usercontent.google.com/download?id=1ecF1YUhbvFgN6lXzzIQeEwdiuhWj_o32&export=download&confirm=t"
SHA256 = "edea769706e91bd71741e61de30c41ab8da97b365e15eb492c02ed281f3ebaf8"


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    target = args.data_root / "datasets/raw/cspider/full_CSpider.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if checksum(target) != SHA256:
            raise ValueError("已有原始包与固定版本不同，拒绝覆盖")
        print("原始包已存在且 SHA256 正确，无需重复下载")
        return
    temporary = target.with_suffix(".zip.part")
    request = urllib.request.Request(URL, headers={"User-Agent": "SchemaTune-Qwen/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
        while chunk := response.read(1024 * 1024):
            stream.write(chunk)
    if checksum(temporary) != SHA256:
        raise ValueError("下载结果校验失败，可能是网盘验证页面；保留 .part 供检查")
    temporary.replace(target)
    print("下载并校验完成：", target)


if __name__ == "__main__":
    main()
