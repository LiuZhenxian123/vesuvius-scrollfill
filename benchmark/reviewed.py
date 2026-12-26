"""Get reviewed sites from label geometry, never using the verdict for repair."""
from __future__ import annotations
import argparse
import collections
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import tifffile
from scrollfill import propose, decide, repair, topology, validate

REF = Path(__file__).parent / "reference"


def load_rows():
    with (REF / "errata.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["human_verdict"] in {"FILL", "CUT"}]
    with (REF / "fill_then_audit_errata.csv").open() as f:
        baselines = {r["id"]: r for r in csv.DictReader(f)}
    by_crop = collections.defaultdict(list)
    for r in rows:
        b = baselines[r["id"]]
        assert (b["human"], b["crop"]) == (r["human_verdict"], r["crop"])
        r["baseline"] = [float(b[k]) for k in ("frac_2d_hole_fill", "frac_closed_k2", "frac_closed_k3")]
        by_crop[r["crop"]].append(r)
    return by_crop


def site(volume, row):
    # Match the public coordinate and size, or fail loudly on input drift.
    p = np.array(json.loads(row["center_zyx"]))
    half = np.array([45, 75, 75])
    lo = np.maximum(p - half, 0)
    hi = np.minimum(p + half + 1, volume.shape)
    roi = volume[tuple(map(slice, lo, hi))]
    targets = [q + lo for q in propose(roi)
               if len(q) == int(row["hole_voxels"]) and np.all(np.rint(q.mean(0) + lo) == p)]
    if len(targets) != 1:
        raise ValueError(f"{row['id']} matched {len(targets)} candidates, expected exactly one")
    return targets[0]


def evaluate(volume, rows, delta=None):
    validate(volume)
    for r in rows:
        q = site(volume, r)
        decision = decide(volume, q)
        yes = int(decision.reason == "suggest_fill")
        actual = "" if delta is None else float(delta[tuple(q.T)].mean())
        fmt = lambda v: "" if v is None else round(v, 6)
        yield [r["id"], r["crop"], r["human_verdict"], len(q), *r["baseline"],
               yes, actual, decision.reason, fmt(decision.interior_fraction),
               fmt(decision.rim_fraction), fmt(decision.rms9), fmt(decision.rms14),
               decision.loops_removed if yes else 0]


def write_results(sites, audit, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "reviewed.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("id crop verdict voxels published_2d published_k2 published_k3 filter auto reason interior rim rms9 rms14 local_tunnels_removed".split())
        w.writerows(sorted(sites))
    if audit:
        with (out / "volumes.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("crop b0 b1 b2 b0_after b1_after b2_after added reviewed_added additional_unscored input_array_sha256".split())
            w.writerows(sorted(audit))
    for i, label in enumerate(["published_2d", "published_k2", "published_k3", "filter", "auto"], 4):
        if sites[0][i] != "":
            print(label, [sum(r[i] > 0.5 for r in sites if r[2] == t) for t in ("FILL", "CUT")])


def audit_row(name, raw, before, after, n, records):
    hits = sum(round(r[8] * r[3]) for r in records)
    return [name, *before, *after, n, hits, n-hits, hashlib.sha256(raw.tobytes()).hexdigest()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--full", action="store_true", help="Also process each entire volume independently")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    records, audit = [], []
    for name, rows in sorted(load_rows().items()):
        volume = tifffile.imread(args.input / "labels" / (name + ".tif"))
        delta = None
        if args.full:
            corrected, delta, _ = repair(volume)
        output = list(evaluate(volume, rows, delta))
        records.extend(output)
        if args.full:
            audit.append(audit_row(name, volume, topology(volume==1), topology(corrected==1),
                                   int(delta.sum()), output))
        print(name, len(output), flush=True)
    assert len(records) == 30
    write_results(records, audit, args.out)


if __name__ == "__main__":
    main()
