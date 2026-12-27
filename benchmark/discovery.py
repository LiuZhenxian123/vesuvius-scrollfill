"""Check end-to-end discovery on crops outside the original benchmark."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from benchmark.fetch import fetch
from scrollfill import BALL, closing_additions, propose, repair, topology

HERE = Path(__file__).resolve().parent
styles = ["small", "medium", "slot", "ragged"]
grid = np.mgrid[-24:25, -24:25, -24:25].astype(float)
d2 = np.sum(grid * grid, axis=0)


def masks(rng, kind):
    """Fix the deletion shape before observing any repair."""
    if kind == "small":
        return d2 <= 4
    if kind == "medium":
        return d2 <= 9
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    x = np.tensordot(u, grid, axes=1)
    if kind == "slot":
        return d2 - x * x + np.maximum(np.abs(x) - 3, 0) ** 2 <= 4
    return (d2 <= 9) | ((d2 <= 16) & (x >= 0) & (rng.random(d2.shape) < 0.68))


def cases(a, rng):
    """Sample non-overlapping windows around holes that create a single tunnel."""
    pts = np.argwhere(a[24:-24, 24:-24, 24:-24] == 1) + 24
    kept = []
    for i in rng.choice(len(pts), min(len(pts), 500), replace=False):
        p = pts[i]
        if any(np.max(np.abs(p - q)) < 49 for q in kept):
            continue
        region = a[tuple(slice(int(t) - 24, int(t) + 25) for t in p)].copy()
        if np.any(region[d2 <= 100] == 2):
            continue
        kind = styles[len(kept) % len(styles)]
        comp = ndi.label(region == 1, BALL)[0]
        fg = comp == comp[24, 24, 24]
        hole = fg & masks(rng, kind)
        if ndi.label(hole, BALL)[1] != 1:
            continue
        if topology(fg) != (1, 0, 0) or topology(fg & ~hole) != (1, 1, 0):
            continue
        kept.append(p)
        yield p, kind, region, hole
        if len(kept) == 12:
            break


def add(a, method):
    if method == "proposals":
        delta = np.zeros(a.shape, dtype=bool)
        for points in propose(a):
            delta[tuple(points.T)] = True
    elif method == "ScrollFill":
        _, delta, _ = repair(a)
    else:
        delta = closing_additions(a == 1, int(method[-1])) & (a == 0)
    assert not np.any(delta & (a != 0))
    return delta


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    hits = np.array([r["hits"] for r in rows])
    size = np.array([r["size"] for r in rows])
    extra = np.array([r["extra"] for r in rows])
    return {
        "cases": n,
        "majority": int((2 * hits > size).sum()),
        "exact_mask": int(((hits == size) & (extra == 0)).sum()),
        "hidden": int(size.sum()),
        "restored": int(hits.sum()),
        "other_additions": int(extra.sum()),
        "clean_control_additions": sum(r["control"] for r in rows),
        "incremental_other": sum(r["new_extra"] for r in rows),
        "voxel_recall": float(hits.sum() / size.sum()),
        "agreement_on_additions": float(hits.sum() / max(1, hits.sum() + extra.sum())),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/discovery"))
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing labels from the public ScrollPrize bucket",
    )
    args = parser.parse_args()
    with (HERE / "discovery_inputs.csv").open() as f:
        manifest = list(csv.DictReader(f))
    with (HERE / "arrays.csv").open() as f:
        old = list(csv.DictReader(f))
    for key in ("path", "decoded_sha256"):
        new = {r[key] for r in manifest}
        if len(new) != 24 or new.intersection(r[key] for r in old):
            raise ValueError("Repeated or overlapping input")
    args.out.mkdir(parents=True, exist_ok=False)
    assert len(manifest) == 24
    allrows = []
    methods = ["ScrollFill", "proposals", "closing1", "closing3"]
    for j, row in enumerate(manifest):
        name = Path(row["path"]).name
        if args.fetch:
            fetch(args.input, row["path"], row["decoded_sha256"])
        arr = tifffile.imread(args.input / row["path"])
        if (
            arr.shape not in ((256,) * 3, (320,) * 3)
            or arr.dtype != "u1"
            or arr.max() > 2
        ):
            raise ValueError("Unexpected label grid")
        if hashlib.sha256(arr.tobytes()).hexdigest() != row["decoded_sha256"]:
            raise ValueError("Decoded input digest differs")
        rng = np.random.default_rng(473201 + j)
        count = 0
        for p, kind, region, hole in cases(arr, rng):
            # Only the corrupted input is passed for restoration. The mask stays with the scorer.
            broken = region.copy()
            broken[hole] = 0
            count += 1
            for method in methods:
                delta = add(broken.copy(), method)
                sham = add(region.copy(), method)
                allrows.append(
                    dict(
                        crop=name,
                        site=count,
                        zyx=" ".join(map(str, p)),
                        kind=kind,
                        method=method,
                        size=int(hole.sum()),
                        hits=int((delta & hole).sum()),
                        extra=int((delta & ~hole).sum()),
                        control=int(sham.sum()),
                        new_extra=int((delta & ~hole & ~sham).sum()),
                    )
                )
        print("crop", j + 1, "cases", count, flush=True)
    out = {}
    for method in methods:
        rows = [r for r in allrows if r["method"] == method]
        out[method] = {
            "all": summarize(rows),
            "by_shape": {
                s: summarize([r for r in rows if r["kind"] == s]) for s in styles
            },
        }
    with (args.out / "sites.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=allrows[0].keys())
        w.writeheader()
        w.writerows(allrows)
    report = {
        "crops": len(set(r["crop"] for r in allrows)),
        "window_width": 49,
        "methods": out,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["all"] for k, v in out.items()}))


if __name__ == "__main__":
    run()
