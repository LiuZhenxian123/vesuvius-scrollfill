"""Conservative hole repair proposals for isotropic 0/1/2 scroll surface labels."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import euler_number
import tifffile

BALL = np.ones((3, 3, 3), bool)
CROSS = ndi.generate_binary_structure(3, 1)
RADII = (9, 14)
LIMIT = 1.4
MAX_SIZE = 4096
HALO = 16


def validate(labels):
    if labels.ndim != 3 or labels.size == 0 or labels.dtype.kind not in "biu":
        raise ValueError("Expected a nonempty integer ZYX volume")
    if labels.min() < 0 or labels.max() > 2:
        raise ValueError("Expected 0 background, 1 surface and 2 ignored")


def box(points, shape, halo):
    lo = np.maximum(points.min(0) - halo, 0)
    hi = np.minimum(points.max(0) + halo + 1, shape)
    return tuple(map(slice, lo, hi)), lo


def topology(mask):
    """Foreground components, tunnels, enclosed voids using the 26/6 pair."""
    n = ndi.label(mask, BALL)[1]
    voids = ndi.label(~np.pad(mask, 1), CROSS)[1] - 1
    chi = int(euler_number(mask, connectivity=3))
    return n, n + voids - chi, voids


def closing_additions(surface, radius=3):
    # Padding prevents crop faces from being treated as an infinite solid wall.
    n = 2 * radius + 1
    outside = np.pad(surface, radius + 1)
    a = ndi.maximum_filter(outside, n, mode="constant")
    b = ndi.minimum_filter(a, n, mode="constant")
    inner = (slice(radius + 1, -radius - 1),) * 3
    return b[inner] & ~surface


def components(mask):
    ids, _ = ndi.label(mask, BALL)
    for i, s in enumerate(ndi.find_objects(ids), 1):
        yield np.argwhere(ids[s] == i) + [a.start for a in s]


def propose(labels, candidates=None):
    """Return proposed 26-connected sets in global ZYX, never modifying labels."""
    validate(labels)
    if candidates is not None:
        if candidates.shape != labels.shape or np.any((candidates != 0) & (labels != 0)):
            raise ValueError("Candidate mask must match shape and mark only background")
        yield from components(candidates != 0)
        return
    cc, _ = ndi.label(labels == 1, BALL)
    for i, sl in enumerate(ndi.find_objects(cc), 1):
        a = cc[sl] == i
        if a.sum() < 12:
            continue
        fill = closing_additions(a) & (labels[sl] == 0)
        offset = np.array([b.start for b in sl])
        for q in components(fill):
            yield q + offset


@dataclass
class Decision:
    center: list
    voxels: int
    reason: str = "review"
    interior_fraction: float | None = None
    rim_fraction: float | None = None
    rms9: float | None = None
    rms14: float | None = None
    loops_removed: int = 0
    voids_removed: int = 0


def thickness(sheet, points):
    """90th percentile of local orthogonal RMS distances to least-squares planes."""
    xyz = np.argwhere(sheet)
    tree = cKDTree(xyz)
    scores = []
    for radius in RADII:
        residuals = []
        for start in range(0, len(points), 96):
            groups = tree.query_ball_point(points[start:start + 96], radius)
            covs = []
            for group in groups:
                p = xyz[group]
                p = p - p.mean(0)
                covs.append(p.T @ p / len(p))
            v = np.linalg.eigvalsh(np.stack(covs))[:, 0]
            residuals.extend(np.sqrt(np.maximum(0, v)))
        scores.append(float(np.quantile(residuals, 0.90)))
    return scores


def decide(labels, q):
    """Score a single connected background proposal. Use repair() for input checks."""
    result = Decision(np.round(q.mean(0), 3).tolist(), len(q))

    def review(why):
        result.reason = why
        return result

    if len(q) > MAX_SIZE:
        return review("large")
    sl, origin = box(q, labels.shape, HALO)
    x = labels[sl]
    points = q - origin
    h = np.zeros(x.shape, bool)
    h[tuple(points.T)] = True
    if np.any(x[h]):
        return review("protected_or_overlap")
    fg = x == 1
    # Cheap local Euler check before allocating topology and plane-fit work.
    sub, _ = box(points, x.shape, 1)
    if euler_number((fg | h)[sub], 3) <= euler_number(fg[sub], 3):
        return review("no_euler_gain")
    ids, _ = ndi.label(fg, BALL)
    ids_near = np.unique(ids[ndi.binary_dilation(h, BALL) & fg])
    if len(ids_near) != 1:
        return review("would_join_or_island")
    before = topology(fg)
    after = topology(fg | h)
    result.loops_removed = before[1] - after[1]
    result.voids_removed = before[2] - after[2]
    if before[0] != after[0] or result.voids_removed < 0 or result.loops_removed <= 0:
        return review("unsafe_topology")
    # Fit only the contacted component. A nearby disjoint winding is irrelevant.
    sheet = (ids == ids_near[0]) | h
    result.interior_fraction = float(ndi.binary_erosion(sheet, CROSS)[h].mean())
    original = ids == ids_near[0]
    rim = ndi.binary_dilation(h, BALL, iterations=3) & original
    result.rim_fraction = float(ndi.binary_erosion(original, CROSS)[rim].mean())
    result.rms9, result.rms14 = thickness(sheet, points)
    if result.interior_fraction == 0:
        return review("thin_bridge")
    if result.rim_fraction < 0.1:
        return review("thin_rim")
    if max(result.rms9, result.rms14) > LIMIT:
        return review("wide_or_bent")
    return review("suggest_fill")


def repair(labels, candidates=None):
    """Return a reviewable copy, additions and decisions. Refuse an unsafe batch."""
    validate(labels)
    out = labels.copy()
    records = []
    for q in propose(labels, candidates):
        r = decide(out, q)
        if r.reason == "suggest_fill":
            out[tuple(q.T)] = 1
        records.append(asdict(r))
    delta = out != labels
    if delta.any():
        a, b = topology(labels == 1), topology(out == 1)
        if a[0] != b[0] or a[1] <= b[1] or a[2] < b[2]:
            raise RuntimeError(f"Whole volume failed topology check {a} to {b}. No output written.")
        if np.any(labels[delta] != 0) or np.any(out[delta] != 1):
            raise RuntimeError("Unexpected edit")
    return out, delta, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("outdir", type=Path, help="New directory only")
    parser.add_argument("--mask", type=Path, help="Optional TIFF of proposed additions")
    args = parser.parse_args()
    labels = tifffile.imread(args.labels)
    mask = tifffile.imread(args.mask) if args.mask else None
    new, delta, rows = repair(labels, mask)
    args.outdir.mkdir(exist_ok=False, parents=True)
    for name, array in [("proposal", new), ("added", delta.astype(np.uint8))]:
        tifffile.imwrite(args.outdir / f"{name}.tif", array, photometric="minisblack",
                         metadata={"axes": "ZYX"}, compression="deflate")
    report = dict(before=topology(labels == 1), after=topology(new == 1),
                  added=int(delta.sum()), decisions=rows)
    (args.outdir / "decisions.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(rows)} proposals, {int(delta.sum())} voxels suggested. Review before use.")


if __name__ == "__main__":
    main()
