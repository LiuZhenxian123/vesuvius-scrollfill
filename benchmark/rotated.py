"""Stress the fixed rule on oblique joined planes with continuous parameters."""
import csv
import numpy as np
from scrollfill import decide, BALL
from scipy import ndimage as ndi


def cases():
    rng = np.random.default_rng(1012409)
    grid = np.moveaxis(np.mgrid[-20:21, -20:21, -20:21], 0, -1)
    for i in range(192):
        rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        x, y, z = np.moveaxis(grid @ rot, -1, 0)
        thick = rng.uniform(1.1, 3.6)
        gap = rng.uniform(1., 3.7)
        width = rng.uniform(2., 5.)
        curve = rng.uniform(-0.015, 0.015)
        dz = np.abs(z + curve*x*x + rng.uniform(-.5, .5))
        leaves = (dz >= gap/2) & (dz < gap/2+thick)
        band = (dz < gap/2) & (np.abs(y) < 3.5)
        joined = leaves | (band & (np.abs(x) >= width) & (np.abs(x) < width+2.5))
        plug = band & (np.abs(x) < width)
        if ndi.label(plug, BALL)[1] != 1:
            yield (i, thick, gap, width, curve, "disconnected_plug")
            continue
        d = decide(joined.astype(np.uint8), np.argwhere(plug))
        yield (i, thick, gap, width, curve, d.reason)


if __name__ == "__main__":
    data = list(cases())
    with open("results/rotated.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["index","thickness","gap","half_width","curvature","decision"])
        w.writerows(data)
    from collections import Counter
    print(Counter(row[-1] for row in data))
