"""Download public examples without credentials. Verify decoded arrays."""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
import time
import shutil
import tifffile

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle/"


def verify(path, expected):
    a = tifffile.imread(path)
    if a.shape not in ((256, 256, 256), (320, 320, 320)) or str(a.dtype) != "uint8":
        raise ValueError("Unexpected grid or type")
    if hashlib.sha256(a.tobytes()).hexdigest() != expected:
        raise ValueError(f"Decoded array differs from the benchmark for {path}")


def fetch(root, name, expected):
    dest = root / name
    if dest.exists():
        verify(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tif.partial")
    for attempt in range(4):
        try:
            with urlopen(BASE + name, timeout=90) as response, tmp.open("wb") as file:
                shutil.copyfileobj(response, file)
            verify(tmp, expected)
            tmp.replace(dest)
            return
        except (URLError, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subset", choices=["example", "reviewed", "stress", "figure", "all"])
    p.add_argument("--out", type=Path, default=Path("inputs"))
    args = p.parse_args()
    with Path(__file__).with_name("arrays.csv").open() as f:
        for row in csv.DictReader(f):
            if args.subset == "all" or args.subset in row["sets"].split():
                print(row["path"], flush=True)
                fetch(args.out, row["path"], row["decoded_sha256"])


if __name__ == "__main__":
    main()
