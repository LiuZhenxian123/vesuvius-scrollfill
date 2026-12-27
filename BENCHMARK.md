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

## End-to-end discovery check

This follow-up uses the original repair code from commit c6bc4df. It was run after development. The 24 [additional input labels](benchmark/discovery_inputs.csv) share no filenames or decoded-array digests with the original benchmark. The public file names do not establish whether the physical rolls or scan regions overlap. No scans or source labels are distributed here.

```bash
python -m benchmark.discovery inputs --fetch --out output/discovery
```

The command downloads about 22 MB of label TIFFs if missing. It verifies their array digests, then writes sites.csv and summary.json in a new output directory. Omit --fetch for a local rerun. Compare the latter file with [the recorded summary](results/discovery.json). The fetching check accepts both 256³ and 320³ grids. The selection has one 256³ and 23 larger crops. For reproducibility use the same package versions as the inputs section.

* We sampled 24 paths without replacement from the sorted public label listing using Python's random.Random with seed 12272026. We excluded the first benchmark, all earlier review crop IDs and files of at least 2,000,000 bytes. This compressed-size restriction can bias the sample toward simpler labels. The manifest fixes the exact input set.
* In manifest order, NumPy generators use seeds 473201 through 473224. For each crop the test draws up to 500 foreground centers and accepts up to 12 non-overlapping 49³ windows. It excludes ignore voxels within radius 10 of the center. It deletes one connected subset of the contacted sheet. The selected component must begin with no tunnel or enclosed void and retain exactly one component with one tunnel and no void afterwards. The windows came from a range of 6 to 12 sites per crop.
* Deletions cycle through spheres of radii 2 and 3, a rounded slot in a random direction and a radius-3 core with a partial irregular shell. The scorer keeps the mask separate from every repair method. Each method also runs on the same window before deletion. Both runs receive only a label window.
* The closest control accepts every addition from the same per-component proposal generator, without geometry or topology filtering. Two additional comparisons close the entire foreground with cubic radii 1 and 3. Their different proposal mechanism can connect nearby components. The results file reports all four methods for every shape.
* A majority restoration covers more than half of the removed voxels. Exact recovery requires every hidden voxel and no other addition. The denominator for voxel recall is the total number hidden. Agreement on additions divides the recovered count by all proposed additions. Other additions count everything outside the known mask, even if also made on the unmodified control. The incremental count excludes such shared additions. The original background can itself be wrong.

| Artificial defect | Windows | ScrollFill majority restorations |
|---|---:|---:|
| Radius 2 | 71 | 64 |
| Radius 3 | 71 | 53 |
| Slot | 69 | 55 |
| Irregular | 69 | 56 |

The selection criteria favor simple local topology. A clean control denotes the original window before the artificial deletion. Neither its original correctness nor model-training benefit was independently verified. No extra human judgments were used. OpenAI Codex assisted with the follow-up implementation, evaluation and writing. See the [main credits and data terms](README.md#sources-and-licenses).
