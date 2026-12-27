# ScrollFill

**Suggest repairs for small holes in 3D papyrus labels and review them against the CT before changing a training set.** A hole can be a missed part of one surface or a pocket between two leaves that the label already joins. Closing either one can improve a topology score. Only the first should be patched.

ScrollFill reads a ZYX label TIFF, proposes additions, and writes a new TIFF and a change mask. The optional offline viewer lets an annotator inspect proposed additions in all three planes and export only the ones they accept. The geometry filter runs on CPU and requires no trained weights, CT intensities, or network service.

![Four public CT crops showing raw data, original annotation, unconditional filling of the candidate and ScrollFill's proposed edit](results/comparison.png)

In the first two rows, adding the orange region would fill a reported inter-sheet gap. ScrollFill leaves those sites alone. In the bottom two, green marks suggested repairs. Each row uses the axial slice with the most candidate voxels. The third column shows the whole candidate as a visual control. The published 2D and closing baselines below often fill only part of that region.

## Try three repairs on a real crop

Run from the repository root in a fresh Python environment. Python 3.12 was used for the reported run. The example downloads one CT crop and its labels from [ScrollPrize's public bucket](https://huggingface.co/buckets/scrollprize/datasets), about 37 MB. See [data terms and credits](#sources-and-licenses) before downloading.

```bash
python -m pip install -r requirements.txt
python -m benchmark.fetch example
python scrollfill.py inputs/labels/sample_00895.tif output/example
python review.py inputs/labels/sample_00895.tif output/example/added.tif \
  --ct inputs/images/sample_00895.tif --out output/example/review.html
```

Open `output/example/review.html` locally. Select a patch, scroll through Z, Y and X, and check **Accept this entire 3D patch** only if the CT supports it. The page starts with zero accepted patches. Export the choices file, then run the command below with its actual path.

```bash
python review.py inputs/labels/sample_00895.tif output/example/added.tif \
  --choices ~/Downloads/choices.json --out output/example/accepted.tif
```

The example proposes three patches totalling 53 voxels. The candidate copy reduces the tunnel count from 4 to 0, with 8 components and 6 cavities before and after. A partial selection is rechecked. Selecting nothing produces an unchanged copy. Only the JSON selection leaves the browser when you download it. The local HTML itself includes cropped CT and label bytes, so treat it as data.

For your data, use matching isotropic arrays at the same scale and annotation thickness as the examples. Label values are 0 for background, 1 for surface and 2 for ignore. The CT viewer takes aligned uint8 data. Output files retain the ZYX grid and values. Copy over any external calibration and provenance you require separately.

- `proposal.tif` contains every suggested addition. Inspect before training.
- `added.tif` holds the 0/1 change mask. No original foreground or ignored voxel is changed.
- `decisions.json` lists candidate centers, sizes, scores when computed, rejection reasons, and before/after topology. A rejection leaves a site for review, with **no attempt to separate** already joined leaves.
- `--mask path/to/candidates.tif` on the first command accepts an existing aligned hole mask, e.g. from a topology audit. It must mark only background. Adjacent additions form a single 26-connected selection in the viewer. A new output directory prevents overwrites.

## What changed on real labels

The reference comes from [Wittmoon's review](https://github.com/Wittmoon/vesuvius-label-topology-audit/tree/b1df126f0558a6e03ae3c97073374aa8ed5e38eb) of the public `surfaces/kaggle` labels. One reviewer classified 33 sites. The comparison uses all 30 decided sites across 18 crops, excluding E03, E16 and E22 as unclear. These are difficult, selected **development cases**. The verdicts were available during design. Independent validation on new natural errors is still needed.

Count a site as filled if more than half its candidate voxels were added, following the [published comparison](https://github.com/Wittmoon/vesuvius-label-topology-audit/blob/b1df126f0558a6e03ae3c97073374aa8ed5e38eb/validation/fill_then_audit.md). On a FILL site, more is better. On a CUT site, less is better.

| Method | Missed label patched / 11 | Real gaps filled / 19 |
|---|---:|---:|
| Published 2D hole fill | 5 | 8 |
| Published closing, kernel 2 | 6 | 0 |
| Published closing, kernel 3 | 6 | 4 |
| ScrollFill, individual candidates | **10** | **0** |
| ScrollFill, full crop discovery | **10** | **0** |

We use the original author's per-site fractions for the first three methods. The two ScrollFill rows come from this code. The site test reconstructs each proposal from a local label crop and checks the centroid and voxel count against the public table. Full discovery runs on each whole TIFF **before** looking up sites. The accepted additions cover 581 voxels on the ten FILL sites and zero voxels on the 19 CUT sites. The missed FILL site is E12, a wide, bent region with plane residuals of 1.92 and 1.81 voxels. A human should inspect it.

Full discovery suggested 1,597 added voxels overall. **1,016 of those lie outside the 30 scored regions**, including the unclear E03. Their correctness is unknown. The number of connected components stayed fixed on all 18 volumes. Topological improvements alone do not certify physical continuity. This is why the viewer starts with every suggestion unchecked.

[Per-site decisions and baseline fractions](results/reviewed.csv) · [Whole-volume changes and input digests](results/volumes.csv) · [Reproduce and inspect controls](BENCHMARK.md)

## Finding artificial holes without a supplied mask

A follow-up test used 24 additional public label crops. We hid 280 small patches and gave the unchanged repair code only the damaged 49³ windows. It restored more than half the missing voxels at **228 of 280** sites. Just **14** outputs matched the exact deletion mask. Always inspect the contours.

| Method | Sites over half restored | Hidden voxels restored | Additions outside the deletion | Additions on clean controls |
|---|---:|---:|---:|---:|
| All per-component proposals | 241 | 12,347 | 100,388 | 100,734 |
| ScrollFill | 228 | 11,057 | 1,179 | 0 |

The filter traded coverage for fewer changes outside the artificial holes. It recovered 65.85% of the 16,792 withheld voxels. Of all suggested additions, 90.36% coincided with the deletion. The original labels are a reference for this experiment only. They can have their own defects. These selected artificial cases do not establish accuracy on unseen natural gaps.

[Reproduce the comparison](BENCHMARK.md#end-to-end-discovery-check) · [Aggregate measurements](results/discovery.json)

## How it works

1. For each connected surface, propose background additions from a cubic closing with radius 3, or take a supplied mask. Split candidates with 26-connectivity. Defer candidates over 4,096 voxels.
2. In a window with a 16-voxel margin, require contact with exactly one foreground component. Require a positive Euler change, a lower tunnel count, and no increase in cavities. The foreground uses 26-neighbors and the background uses 6-neighbors.
3. Tentatively add the patch to the contacted sheet. At least one added voxel must be surrounded on its six faces. At least 10% of the original sheet voxels within three Chebyshev steps of the patch must already have that support. These checks guard against very thin bridges and fragile rims.
4. Fit a local plane around each proposed voxel at radii 9 and 14. The root of the smallest eigenvalue of the population covariance gives the RMS distance to the plane. At both scales require the 90th percentile of that distance across the patch to be at most 1.4 voxels. Adjacent disconnected windings are excluded from this fit.
5. Recheck the combined volume. If any edits were made, the foreground component count must stay fixed, the tunnel count must fall and the cavity count cannot increase. Export a copy for CT review.

**Limits.** Overlapping or closely apposed layers can look like a single sheet. Strong curvature or a true tear can fool this heuristic. The numbers are in voxels and changing resolution or annotation thickness can change the decision. The code works on in-memory training crops. It has no direct evidence of improved model scores, legibility or recovered letters.

## Sources and licenses

- The [2026 open problems](https://scrollprize.org/2026_open_problems) call for more precise training labels. [Issue #2144](https://github.com/ScrollPrize/villa/issues/2144), [PR #2147](https://github.com/ScrollPrize/villa/pull/2147) and Wittmoon's review established the gap-versus-missed-label problem, closing proposals and reference sites. The new work here is a conservative geometry filter, full-crop repair path, review and selective write-back. This is an independent contribution.
- [Original code](LICENSE) is MIT. The two reference tables in [benchmark/reference](benchmark/reference) are from Wittmoon under the [included MIT license](benchmark/reference/LICENSE). Original input volumes are not redistributed. CT comparison plots are derived from public data, with overlays and crops by this project, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Respect any additional [source-specific terms](https://scrollprize.org/data#licenses).
- Data used in preparing these comparisons were obtained from the ScrollPrize curated surface dataset. Credit to Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. For legacy data, credit to EduceLab / University of Kentucky. Data from EduceLab-Scrolls are described by Parsons et al. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). Crop identifiers are used throughout because the bucket paths do not identify each source scroll.
- OpenAI Codex implemented the code, ran the experiments and drafted the documentation with the entrant's authorization. The human verdicts are credited to the earlier public review. No additional human or papyrological validation is claimed.
