"""获取固定版本的官方 NLTK 分词资源，供 Spider 解析器离线使用。"""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile


COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
URL = f"https://raw.githubusercontent.com/nltk/nltk_data/{COMMIT}/packages/tokenizers/punkt_tab.zip"
SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/SchemaTune-Qwen"))
    args = parser.parse_args()
    cache = args.data_root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "punkt_tab.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(URL, timeout=60) as response:
            temporary.write_bytes(response.read())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError("NLTK 资源下载校验失败")
        temporary.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("已有 NLTK 资源包与固定版本不同")
    root = cache / "nltk_data"
    destination = root / "tokenizers"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError("NLTK 压缩包路径越界")
        bundle.extractall(destination)
    # NLTK 要求资源树不能被其他账号写入，仅调整本脚本自己的资源目录。
    for path in [root, *root.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    metadata = {"url": URL, "commit": COMMIT, "archive_sha256": SHA256}
    (cache / "nltk_resource.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("NLTK 分词资源已校验并安装：", root)


if __name__ == "__main__":
    main()
