"""Local visual review and selection of ScrollFill suggestions."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from scrollfill import components, box, repair, validate


def pack(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def check(raw, delta):
    validate(raw)
    if delta.shape != raw.shape or not np.isin(delta, [0, 1]).all():
        raise ValueError("Expected a 0/1 additions TIFF aligned with the label")
    if np.any((raw != 0) & (delta != 0)):
        raise ValueError("Overlaps a protected label")
    sha = hashlib.sha256(str(raw.shape).encode())
    for a in (raw, delta):
        sha.update(a.astype(np.uint8).tobytes())
    return sha.hexdigest()


def make_page(raw, delta, ct):
    identity = check(raw, delta)
    if ct.shape != raw.shape or ct.dtype != np.uint8:
        raise ValueError("Expected the corresponding uint8 CT in the same ZYX grid")
    cases = []
    for q in components(delta != 0):
        sl, a = box(q, raw.shape, 15)
        shape = raw[sl].shape
        if np.prod(shape) > 12_000_000:
            raise ValueError("Review this long region in smaller crops")
        tag = raw[sl].astype(np.uint8)
        idx = q - a
        tag[tuple(idx.T)] = 3
        centers = [int(np.bincount(v).argmax()) for v in idx.T]
        cases.append(dict(origin=a.tolist(), shape=shape, center=centers, count=len(q),
                          ct=pack(ct[sl]), tag=pack(tag)))
    template = Path(__file__).with_name("review.html").read_text()
    payload = json.dumps(dict(id=identity, cases=cases), separators=(",", ":"))
    return template.replace("/*PAYLOAD*/null", payload)


def apply_choices(raw, delta, selection):
    if selection.get("id") != check(raw, delta):
        raise ValueError("Selections belong to a different volume or addition mask")
    changes = list(components(delta != 0))
    picks = selection.get("accept")
    if not isinstance(picks, list) or any(type(i) is not int or not 0 <= i < len(changes) for i in picks):
        raise ValueError("Invalid selection")
    allowed = np.zeros(raw.shape, bool)
    for i in picks:
        allowed[tuple(changes[i].T)] = True
    new, actual, _ = repair(raw, allowed)
    if not np.array_equal(allowed, actual):
        raise ValueError("The selected subset failed revalidation. Inspect these sites separately.")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("added", type=Path)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--ct", type=Path, help="Write a local HTML reviewer")
    opts.add_argument("--choices", type=Path, help="Read exported decisions and write a new TIFF")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw, delta = tifffile.imread(args.labels), tifffile.imread(args.added)
    if args.ct:
        html = make_page(raw, delta, tifffile.imread(args.ct))
        with args.out.open("x") as f:
            f.write(html)
    else:
        new = apply_choices(raw, delta, json.loads(args.choices.read_text()))
        with args.out.open("xb") as f:
            tifffile.imwrite(f, new, photometric="minisblack",
                             metadata={"axes": "ZYX"}, compression="deflate")


if __name__ == "__main__":
    main()
