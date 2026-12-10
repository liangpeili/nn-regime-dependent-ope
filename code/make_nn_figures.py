#!/usr/bin/env python3
"""Generate the six M3-derived Neural Networks figures with NN-local provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import make_scis_figures as base

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures" / "nn"
DATA_RC = base.plt.rcParams.copy()

import make_scis_boundary as boundary

DPI = 300
TITLES = {
    "fig3-l0-coverage": ["(a) Held-out regime", "(b) Logging strategy"],
    "fig4-l1-boundary": ["(a) LORO coverage", "(b) Identified minus naive"],
    "fig5-l2-branches": ["(a) Wide branch coverage", "(b) Union dominance"],
    "fig6-l3-h": ["(a) Kernel memory", "(b) OPEN noise", "(c) Coverage change"],
    "fig7-general-pomdp": ["(a) MAE", "(b) LORO", "(c) Branch union"],
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_dimensions(path: Path) -> list[int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    return [int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")]


def save(fig, stem, input_names, comparison_scope=None, fixed_size_in=None):
    for ax, title in zip(fig.axes, TITLES.get(stem, [])):
        y = ax.title.get_position()[1]
        ax.set_title(title, fontsize=8.5, fontweight="bold", y=y, pad=0)
    if stem == "fig5-l2-branches":
        for text in fig.axes[0].get_legend().texts:
            if text.get_text() == "Union":
                text.set_text("Rebal. union")
    if stem == "fig6-l3-h":
        fig.axes[0].set_ylabel("Estimated EXTENDED memory")
        fig.axes[1].set_ylabel(r"Estimated OPEN SD ($\times 10^{-4}$)")
        fig.set_size_inches(4.40, 1.35)
        fig.subplots_adjust(wspace=1.05)
        fixed_size_in = (4.70, 2.30)
    if stem == "fig7-general-pomdp":
        fig.axes[2].set_ylim(0, 1.08)
    OUT.mkdir(parents=True, exist_ok=True)
    if fixed_size_in is None:
        bbox_inches = "tight"
    else:
        tight = fig.get_tightbbox(fig.canvas.get_renderer())
        cx, cy = (tight.x0 + tight.x1) / 2, (tight.y0 + tight.y1) / 2
        w, h = fixed_size_in
        bbox_inches = base.Bbox.from_bounds(cx - w / 2, cy - h / 2, w, h)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, bbox_inches=bbox_inches, pad_inches=0.08)
    fig.savefig(png, dpi=DPI, bbox_inches=bbox_inches, pad_inches=0.08)
    base.plt.close(fig)
    hashes = {"generator": sha(Path(__file__)), "pdf": sha(pdf), "png": sha(png)}
    hashes["inputs"] = {f"results/{name}": sha(RES / name) for name in input_names}
    provenance = {
        "figure": stem,
        "canvas_in": [round(value, 4) for value in fig.get_size_inches()],
        "png_dpi": DPI,
        "png_dimensions": png_dimensions(png),
        "sha256": hashes,
    }
    if comparison_scope is not None:
        provenance["comparison_scope"] = comparison_scope
    (OUT / f"{stem}.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(pdf)
    print(png)


def figure0():
    fig, ax = boundary.plt.subplots(figsize=(6.5, 3.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boundary.box(ax, 0.015, 0.73, 0.29, 0.17,
                 "Latent trajectory\n$X_{0:H}$, rewards, value", boundary.LIGHT_BLUE, edge=boundary.BLUE)
    boundary.box(ax, 0.355, 0.73, 0.29, 0.17,
                 "Observation kernels $h_r$\nnoise, bias, stale, freeze", boundary.LIGHT_BLUE, edge=boundary.BLUE)
    boundary.box(ax, 0.695, 0.73, 0.29, 0.17,
                 "Logged observations\n$P_{0:H}$, actions, costs", boundary.LIGHT_BLUE, edge=boundary.BLUE)
    boundary.arrow(ax, (0.317, 0.815), (0.343, 0.815))
    boundary.arrow(ax, (0.657, 0.815), (0.683, 0.815))
    boundary.box(ax, 0.13, 0.44, 0.74, 0.17,
                 "Off-policy evaluator: identify what the log supports\nbefore assigning coverage",
                 "#ffffff", edge=boundary.INK, weight="bold")
    boundary.arrow(ax, (0.5, 0.718), (0.5, 0.622))
    boundary.arrow(ax, (0.84, 0.718), (0.70, 0.622))
    boundary.box(ax, 0.015, 0.12, 0.278, 0.23,
                 "Identified\nKernels and dynamics\nBelief and policy value",
                 boundary.LIGHT_GREEN, edge=boundary.GREEN, fontsize=10)
    boundary.box(ax, 0.341, 0.12, 0.318, 0.23,
                 "Recoverable\nRegime calibration\nBranch labels + width cost",
                 boundary.LIGHT_GREEN, edge=boundary.GREEN, fontsize=10)
    boundary.box(ax, 0.707, 0.12, 0.278, 0.23,
                 "Not identified\nPost-decision coverage\nNo cross-event variation",
                 boundary.LIGHT_GRAY, edge=boundary.GRAY, fontsize=10)
    for start_x, end_x in ((0.28, 0.154), (0.5, 0.5), (0.72, 0.846)):
        boundary.arrow(ax, (start_x, 0.428), (end_x, 0.362))
    stem = "fig0-observation-boundary"
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    boundary.plt.close(fig)
    provenance = {
        "figure": stem,
        "conceptual": True,
        "canvas_in": [round(value, 4) for value in fig.get_size_inches()],
        "png_dpi": DPI,
        "png_dimensions": png_dimensions(png),
        "sha256": {"generator": sha(Path(__file__)), "pdf": sha(pdf), "png": sha(png), "inputs": {}},
    }
    (OUT / f"{stem}.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(pdf)
    print(png)


def main():
    figure0()
    base.plt.rcParams.update(DATA_RC)
    base.OUT = OUT
    base.save = save
    base.figure3()
    base.figure4()
    base.figure5()
    base.figure6()
    base.figure7()


if __name__ == "__main__":
    main()
