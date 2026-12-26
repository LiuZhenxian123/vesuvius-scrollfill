"""Controls disjoint from the annotated crops. They test the filter, not discovery."""
import argparse
from pathlib import Path
import csv
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scrollfill import decide, topology, BALL

EXTRA = (1, 2, 3, 4, *range(812, 820))


def punctures(root):
    rng = np.random.default_rng(20261226)
    for n in EXTRA:
        name = f"sample_{n:05d}"
        labels = tifffile.imread(root / "labels" / (name + ".tif"))
        margin = 20
        interior = (slice(margin, -margin),) * 3
        pts = np.argwhere(labels[interior] == 1) + margin
        offsets = np.ogrid[-20:21, -20:21, -20:21]
        dist2 = sum(v**2 for v in offsets)
        used = []
        for i in rng.choice(len(pts), min(len(pts), 1000), replace=False):
            p = pts[i]
            if any(np.linalg.norm(p - u) < 30 for u in used):
                continue
            region = labels[tuple(slice(v-20, v+21) for v in p)]
            radius = 2 + len(used) % 2
            if np.any(region[dist2 <= 36] == 2):
                continue
            cc = ndi.label(region == 1, BALL)[0]
            fg = cc == cc[20, 20, 20]
            hole = fg & (dist2 <= radius**2)
            if ndi.label(hole, BALL)[1] != 1:
                continue
            raw = fg & ~hole
            if topology(fg) != (1, 0, 0) or topology(raw) != (1, 1, 0):
                continue
            x = region.copy()
            x[hole] = 0
            decision = decide(x, np.argwhere(hole))
            yield ("puncture", name, *p, radius, int(hole.sum()), decision.reason)
            used.append(p)
            if len(used) == 12:
                break


def pockets():
    # Two already joined leaves with two web-like bridges. A plug across the
    # pocket improves topology while destroying real separation.
    z, y, x = np.mgrid[-20:21, -20:21, -20:21]
    for thick in (1, 2, 3, 4):
        for gap in (1, 2, 3, 4):
            for slope in (0, .25, .5):
                for curve in (0, .01):
                    h = z - np.rint(x * slope + curve * y**2) + gap // 2
                    sheets = ((h >= -thick) & (h < 0)) | ((h >= gap) & (h < gap+thick))
                    strip = (h >= 0) & (h < gap) & (np.abs(y) <= 3)
                    bridge = strip & (np.abs(x) >= 4) & (np.abs(x) <= 6)
                    plug = strip & (np.abs(x) < 4)
                    volume = sheets | bridge
                    decision = decide(volume.astype(np.uint8), np.argwhere(plug))
                    yield ("pocket", f"thickness_{thick}", slope, curve, "", gap,
                           int(plug.sum()), decision.reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/stress.csv"))
    args = p.parse_args()
    with args.out.open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["control","source","z_or_slope","y_or_curve","x","radius_or_gap","voxels","decision"])
        for group in (punctures(args.input), pockets()):
            rows = list(group)
            writer.writerows(rows)
            print(rows[0][0], "suggested", sum(r[-1]=="suggest_fill" for r in rows), "/", len(rows),flush=True)


if __name__ == "__main__":
    main()
