"""
一键下载并解压官方 BIRD-SQL Mini-Dev 数据集（阿里云北京 OSS 直链，国内极速下载）
包含 11 个真实多表 SQLite 数据库与 500 道带 Evidence 和 Gold SQL 的评测题。
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
BIRD_DIR = ROOT_DIR / "data" / "bird"
ZIP_PATH = BIRD_DIR / "minidev.zip"
OFFICIAL_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"


def main() -> None:
    BIRD_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading BIRD Mini-Dev from {OFFICIAL_URL} ...")
        urllib.request.urlretrieve(OFFICIAL_URL, ZIP_PATH)
        print(f"Downloaded to {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024 / 1024:.1f} MB)")
    else:
        print(f"Zip already exists: {ZIP_PATH}")

    print(f"Extracting into {BIRD_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(BIRD_DIR)

    sqlites = sorted(BIRD_DIR.rglob("*.sqlite"))
    jsons = sorted(BIRD_DIR.rglob("*sqlite*.json"))
    print(f"Done! Found {len(sqlites)} SQLite databases and {len(jsons)} JSON files.")
    for db in sqlites[:15]:
        print(f"  - DB: {db.stem}")


if __name__ == "__main__":
    main()
