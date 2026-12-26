# Reproducing the label repair experiments

## Inputs

The public [ScrollPrize bucket](https://huggingface.co/buckets/scrollprize/datasets) supplies the labels and matching CT crops. The [manifest](benchmark/arrays.csv) stores SHA-256 digests of the decoded uint8 ZYX arrays, so lossless TIFF recompression does not affect the check. The experiments use 18 reviewed label crops, a disjoint set of 12 label crops for artificial punctures, and four paired CTs for illustration. No input volume or model is bundled. Allow about 1 GB of disk and several GB of RAM. Processing one crop at a time limits peak memory.

Reproduction from a Python 3.12 environment uses the commands below. Run them from the repository root after reading the [source conditions](README.md#sources-and-licenses).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m benchmark.fetch all
python -m benchmark.reviewed inputs --full
python -m benchmark.stress inputs
python -m benchmark.rotated
MPLBACKEND=Agg python -m benchmark.figure inputs
```

Use `python -m benchmark.fetch reviewed` for just the 18 annotated crops. Omitting `--full` evaluates only the isolated sites. Add `--out quick` to avoid replacing the full results. The tested environment used Python 3.12.4, NumPy 1.26.4, SciPy 1.13.1, scikit-image 0.23.2, tifffile 2023.4.12 and imagecodecs 2023.1.23. Check the array digests if the upstream data change. On the example crop the command-line tool took about 12 seconds on the development Mac.

## Reference cases

Wittmoon's [errata](https://github.com/Wittmoon/vesuvius-label-topology-audit/blob/b1df126f0558a6e03ae3c97073374aa8ed5e38eb/data/errata.csv) and [per-hole baseline fractions](https://github.com/Wittmoon/vesuvius-label-topology-audit/blob/b1df126f0558a6e03ae3c97073374aa8ed5e38eb/validation/fill_then_audit_errata.csv) are included under their original MIT terms. The later reference table has 19 CUT and 11 FILL calls, more than the original issue. No new human votes were collected.

- Individual test. The published center identifies a local window extending up to 45 voxels along Z and 75 along Y and X on either side. Cubic closing candidates are matched by the recorded rounded centroid and exact voxel count. Missing or ambiguous matches are an error. The filter sees only the label and candidate coordinates.
- Whole-crop test. Label-only discovery and filtering run on each full 320³ array, without reference coordinates, verdicts or masks. The reconstruction above is used solely to count the fraction of each reference region covered by the output. The arrays are rated by the same greater-than-half criterion as the published results.
- In [reviewed.csv](results/reviewed.csv), `filter` is the binary decision on the isolated region. `auto` is the actual fraction covered in the independent whole-crop run. The baseline columns are fractions reported by Wittmoon. Blank geometry fields indicate an early veto. The local tunnel column counts gains only for accepted patches and should not be summed as a global measure. See [volumes.csv](results/volumes.csv) for whole-volume component, tunnel and cavity counts.
- The source verdicts informed the design. Our first pass with two-scale thickness alone let through E17 and E25, both CUT sites. The six-face interior check rejects these thin bridges. E12 remains a false negative. E31 is near the cutoff, with a maximum score of 1.393. Replacing 1.4 by 1.5 would let through E20. Treat these cutoffs as provisional.
- The reviewer supplied a site-level action. Reconstructing the closing blob does not establish a correct contour for every voxel. Unreviewed additions and uncertain entries, including E03, have no accuracy score. Inspect each proposed patch before creating training targets.

## Stress tests and their limits

The following tests supply candidate masks directly. They probe the filter and do not measure automatic discovery. They cannot demonstrate safety on new natural errors.

| Control | N | Suggested fills | Intended action |
|---|---:|---:|---|
| Spherical deletions from real labels | 141 | 141 | Restore |
| Synthetic pockets between joined leaves | 96 | 0 | Preserve gap |
| Additional randomly oriented synthetic pockets | 192 | 0 | Preserve gap |

[Punctures and pockets](results/stress.csv) use 12 other label volumes and a deterministic 96-case synthetic grid. For each real crop we sample up to 1,000 centers and keep up to 12 qualifying deletions, separated by at least 30 voxels. We require a local single sheet component with no initial tunnel or cavity, exactly one tunnel after deletion, and no ignore voxel within radius six. Radii alternate between two and three voxels. The complete missing region is supplied. This design favors simple defects and the original label can itself be imperfect.

Two leaves joined at two bridges can form a tunnel. Filling the central gap reduces the tunnel count while damaging the separation. The synthetic grid varies thickness, gap, slope and curvature. An early version suggested filling 9 of the 96, all on one-voxel leaves. The pre-existing rim check was added in response. Those cases are development controls. The [additional rotation sweep](results/rotated.csv) varies rotation, gap, thickness, width, offset and curvature after the rule was fixed. These artificial shapes share a construction and cannot stand in for 192 independent papyrus specimens.

The next useful external check would be blinded review of new naturally occurring pockets, followed by a held-out surface-training comparison. No such training was run for this release.
