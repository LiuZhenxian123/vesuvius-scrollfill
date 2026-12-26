"""Make the four-case comparison from public CT arrays and label geometry."""
import argparse
from pathlib import Path
import numpy as np
import tifffile
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from .reviewed import load_rows, site
from scrollfill import decide

EXAMPLES = ("E14", "E04", "E28", "E30")


def build(root, outfile):
    lookup = {r["id"]: r for group in load_rows().values() for r in group}
    fig, axes = plt.subplots(4, 4, figsize=(12, 9.5), facecolor="#101821")
    fig.subplots_adjust(left=.137, right=.985, bottom=.109, top=.846, wspace=.032, hspace=.085)
    def text(x, y, s, size, color="#eeeff1", bold=False):
        fig.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                 color=color, va="center", family="DejaVu Sans")
    text(.017, .959, "When should a hole stay open?", 22, bold=True)
    text(.018, .913, "Four micro-CT sections   /   Same slice and coordinates across each row", 11, "#adbdc9")
    for ax, title in zip(axes[0], ("CT only", "Input label", "Fill entire candidate", "ScrollFill proposal")):
        text(ax.get_position().x0, .869, title, 11.5, bold=True)

    for row_axes, key in zip(axes, EXAMPLES):
        row = lookup[key]
        name = row["crop"]
        labels = tifffile.imread(root / "labels" / (name + ".tif"))
        ct = tifffile.imread(root / "images" / (name + ".tif"))
        q = site(labels, row)
        decision = decide(labels, q)
        fill = decision.reason == "suggest_fill"
        # Show the axial section intersecting the most candidate voxels.
        z = np.argmax(np.bincount(q[:, 0]))
        y, x = np.rint(q[q[:, 0] == z, 1:].mean(0)).astype(int)
        w = 48 if key == "E04" else 33 if key == "E14" else 23
        h = round(w * .69)
        y = np.clip(y, h, len(ct[0])-h)
        x = np.clip(x, w, len(ct[0,0])-w)
        view = (z, slice(y-h, y+h), slice(x-w, x+w))
        d = np.zeros(labels.shape, bool)
        d[tuple(q.T)] = 1
        add = d[view]
        source = labels[view] == 1
        accent = "#ff926c" if not fill else "#74e4bb"
        frame = row_axes[0].get_position()
        text(.017, frame.y1-.038, key, 14, bold=True)
        text(.017, frame.y1-.069, "Leave open" if not fill else "Suggest fill", 10, accent, True)
        text(.017, frame.y1-.102, name, 9, "#bdcad5")
        text(.017, frame.y1-.130, f"z = {z}", 9, "#bdcad5")
        text(.017, frame.y1-.153, f"{2*w} × {2*h} voxels", 8, "#bdcad5")
        for j, ax in enumerate(row_axes):
            ax.set_axis_off()
            ax.imshow(ct[view], cmap="gray", vmin=0, vmax=190, interpolation="nearest")
            lay = np.zeros((*source.shape, 4), float)
            if j > 0:
                lay[source] = [.20, .73, 1, .69]
            if j == 2:
                lay[add] = [1, .46, .26, 1]
            if j == 3 and fill:
                lay[add] = [.24, 1, .65, 1]
            ax.imshow(lay, interpolation="nearest")
    legend = [Patch(color=c, label=t) for c,t in (("#3db5ed","Existing label"),("#ff7941","Candidate voxels"),
                                                   ("#52ffa3","Suggested additions"))]
    fig.legend(handles=legend, frameon=False, loc="lower left", bbox_to_anchor=(.128,.050),
               ncol=3, fontsize=10, labelcolor="white")
    text(.017, .029, "Vesuvius Challenge / EduceLab-Scrolls    •    Annotation sites from Wittmoon    •    CC BY-NC 4.0    •    CT is shown for review only.", 9, "#adbdc9")
    fig.savefig(outfile, dpi=148, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    args = p.parse_args()
    build(args.input, "results/comparison.png")
