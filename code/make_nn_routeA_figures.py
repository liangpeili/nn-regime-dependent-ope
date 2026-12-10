#!/usr/bin/env python3
"""Generate Route A figures from the three neural-OPE result JSON files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures" / "nn"
INPUT_NAMES = [
    "amm_neural_branch_study.json",
    "gym_sensor_pomdp_ope.json",
    "auc_phase_transition_study.json",
]
FONT = RES / "fonts" / "Times New Roman.ttf"
if not FONT.exists():
    raise FileNotFoundError(f"Times font missing: {FONT}")
font_manager.fontManager.addfont(str(FONT))
font_manager.fontManager.addfont(str(RES / "fonts" / "Times New Roman Bold.ttf"))
font_manager.fontManager.addfont(str(RES / "fonts" / "Times New Roman Italic.ttf"))

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#7b61b3"
GOLD = "#c28b13"
CYAN = "#168c9e"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NOMINAL = 0.90
DPI = 300
LEGEND_KW = dict(
    frameon=False,
    fontsize=8,
    handlelength=1.15,
    columnspacing=0.65,
    labelspacing=0.25,
    handletextpad=0.35,
    borderaxespad=0.1,
)
ERR_KW = dict(elinewidth=0.8, capsize=2.1, capthick=0.8)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def tidy(ax: plt.Axes, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if ygrid:
        ax.grid(axis="y", zorder=0)


def panel_title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, fontsize=8.5, fontweight="bold", pad=3)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, dpi=DPI, facecolor="white")
    fig.savefig(png, dpi=DPI, facecolor="white")
    plt.close(fig)
    paths = {"generator": Path(__file__), "pdf": pdf, "png": png}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    hashes["inputs"] = {
        f"results/{name}": hashlib.sha256((RES / name).read_bytes()).hexdigest()
        for name in INPUT_NAMES
    }
    with png.open("rb") as handle:
        header = handle.read(24)
    dimensions = [int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")]
    provenance = {
        "figure": stem,
        "canvas_in": [round(fig.get_size_inches()[0], 4), round(fig.get_size_inches()[1], 4)],
        "png_dpi": DPI,
        "png_dimensions": dimensions,
        "sha256": hashes,
    }
    (OUT / f"{stem}.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(pdf)
    print(png)


def main_aggregates(gym: dict, amm: dict) -> list[dict]:
    return [
        gym["environments"]["Pendulum-v1"]["main"]["aggregate"],
        amm["policies"]["Wide_Rebalance_2pct"]["main_tau2"]["aggregate"],
        gym["environments"]["Acrobot-v1"]["main"]["aggregate"],
    ]


def figure8(gym: dict, amm: dict) -> None:
    methods = [
        ("Marginal-NCQR", "Marginal", BLUE, "o"),
        ("Pre-Mondrian-NCQR", "Pre-Mondrian", ORANGE, "s"),
        ("CovShift-WCP", "CovShift", AQUA, "^"),
        ("Scalar-Branch-Union", "Scalar", PURPLE, "D"),
        ("BS-NCQR-Union", "BS-NCQR-Union", GOLD, "v"),
        ("CG-BAN-COPE", "CG-BAN-COPE", CYAN, "P"),
    ]
    aggregates = main_aggregates(gym, amm)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(6.2, 2.3),
        gridspec_kw={"width_ratios": [1.60, 0.80, 1.25]},
    )
    fig.subplots_adjust(left=0.085, right=0.910, bottom=0.23, top=0.67, wspace=0.44)

    group_x = np.arange(3)
    offsets = np.linspace(-0.29, 0.29, len(methods))
    for method_index, (key, label, color, marker) in enumerate(methods):
        ys, lows, highs = [], [], []
        for aggregate in aggregates:
            branch = aggregate["methods"][key]["branches"]["1"]
            ys.append(branch["coverage_mean"])
            ci = branch["coverage_wilson_ci95_repeated_fit_descriptive"]
            lows.append(branch["coverage_mean"] - ci[0])
            highs.append(ci[1] - branch["coverage_mean"])
        ax1.errorbar(
            group_x + offsets[method_index],
            ys,
            yerr=np.array([lows, highs]),
            fmt=marker,
            linestyle="none",
            ms=4.2,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            ecolor=color,
            label=label,
            zorder=3,
            **ERR_KW,
        )
    ax1.axhline(NOMINAL, color=MUTED, lw=0.9, ls="--", zorder=2)
    benchmark_labels = ["Pendulum\n-v1", "AMM\nWide", "Acrobot\n-v1"]
    ax1.set_xticks(group_x, benchmark_labels)
    ax1.set_xlim(-0.52, 2.52)
    ax1.set_ylim(0.775, 1.005)
    ax1.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax1.set_ylabel("$B=1$ coverage (95% Wilson)")
    for boundary in [0.5, 1.5]:
        ax1.axvline(boundary, color=GRID, lw=0.6, zorder=0)
    ax1.set_title("(a) Branch coverage", fontsize=8.5, fontweight="bold", y=1.35, pad=0)
    tidy(ax1)
    fig.legend(
        loc="upper left",
        bbox_to_anchor=(0.055, 0.995),
        ncol=6,
        **LEGEND_KW,
    )

    ratios = [
        aggregate["methods"]["CG-BAN-COPE"]["width_ratio_vs_scalar"]
        for aggregate in aggregates
    ]
    bars = ax2.bar(group_x, ratios, width=0.58, color="#8a8a8a", zorder=3)
    ax2.axhline(1.0, color=MUTED, lw=0.9, ls="--", zorder=2)
    for bar, value in zip(bars, ratios):
        ax2.annotate(
            f"{value:.3f}×",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
        )
    ax2.set_xticks(group_x, ["Pend.", "Wide", "Acro."])
    ax2.set_xlim(-0.65, 2.65)
    ax2.set_ylim(0, 1.18)
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_ylabel("CG width / Scalar")
    ax2.set_title("(b) Relative width", fontsize=8.5, fontweight="bold", y=1.35, pad=0)
    tidy(ax2)

    pendulum = gym["environments"]["Pendulum-v1"]["main"]
    budgets = gym["metadata"]["gate_budgets"]
    labels = [f"{budget:.2f}" for budget in budgets] + ["Rand."]
    sensitivity = [pendulum["gate_sensitivity_frozen_predictors"][str(b)] for b in budgets]
    sensitivity.append(pendulum["random_p1_ablation"]["aggregate"])
    b1 = [rec["methods"]["CG-BAN-COPE"]["branches"]["1"]["coverage_mean"] for rec in sensitivity]
    rel_width = [rec["methods"]["CG-BAN-COPE"]["width_ratio_vs_scalar"] for rec in sensitivity]
    x = np.arange(len(labels))
    ax3r = ax3.twinx()
    ax3.plot(x, b1, color=BLUE, marker="o", ms=4.3, lw=1.25, ls="-", label="$B=1$ cov.", zorder=3)
    ax3r.plot(
        x,
        rel_width,
        color=ORANGE,
        marker="s",
        ms=4.0,
        lw=1.25,
        ls="--",
        label="Width",
        zorder=3,
    )
    ax3.axhline(NOMINAL, color=BLUE, lw=0.8, ls="--", zorder=2)
    ax3r.axhline(1.0, color=ORANGE, lw=0.8, ls="-.", zorder=2)
    ax3.set_xticks(x, labels)
    ax3.set_xlim(-0.35, len(labels) - 0.60)
    ax3.set_ylim(0.87, 0.95)
    ax3.set_yticks([0.88, 0.90, 0.92, 0.94])
    ax3.set_ylabel("$B=1$ coverage", color=BLUE)
    ax3.tick_params(axis="y", colors=BLUE)
    ax3r.set_ylim(0.39, 1.22)
    ax3r.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2])
    ax3r.set_ylabel("Width / Scalar", color=ORANGE)
    ax3r.tick_params(axis="y", colors=ORANGE)
    ax3r.spines["top"].set_visible(False)
    ax3r.spines["right"].set_color(ORANGE)
    ax3.set_xlabel(r"$\alpha_{\mathrm{gate}}$; random $p_1$")
    ax3.set_title("(c) Pendulum ablation", fontsize=8.5, fontweight="bold", y=1.35, pad=0)
    handles1, labels1 = ax3.get_legend_handles_labels()
    handles2, labels2 = ax3r.get_legend_handles_labels()
    ax3.legend(handles1 + handles2, labels1 + labels2, loc="lower left",
               bbox_to_anchor=(0.0, 1.02), ncol=2, **LEGEND_KW)
    tidy(ax3)
    save(fig, "fig8-cg-ban-cope-benchmarks")


def figure9(phase: dict, gym: dict, amm: dict) -> None:
    levels = phase["levels"]
    x = np.array([level["aggregate"]["diagnostics"]["auc_p1_test"] for level in levels])
    cg = [level["aggregate"]["methods"]["CG-BAN-COPE"] for level in levels]
    marginal_b1 = np.array([
        level["aggregate"]["methods"]["Marginal-NCQR"]["branches"]["1"]["coverage_mean"]
        for level in levels
    ])
    cg_b0 = np.array([rec["branches"]["0"]["coverage_mean"] for rec in cg])
    cg_b1 = np.array([rec["branches"]["1"]["coverage_mean"] for rec in cg])
    cg_scalar = np.array([rec["width_ratio_vs_scalar"] for rec in cg])
    cg_bs = np.array([rec["width_ratio_vs_bs_union"] for rec in cg])
    gate_b0 = np.array([
        level["aggregate"]["diagnostics"]["gate_open_rate_by_branch"]["0"]
        for level in levels
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.35))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.19, top=0.67, wspace=0.34)
    ax1.plot(x, cg_scalar, color=BLUE, marker="o", ms=4.2, lw=1.3, ls="-", label="CG / Scalar", zorder=3)
    ax1.plot(x, cg_bs, color=ORANGE, marker="s", ms=3.2, lw=1.3, ls="--", label="CG / BS", zorder=3)
    ax1.plot(x, gate_b0, color=AQUA, marker="^", ms=4.4, lw=1.3, ls=":", label="Gate, $B=0$", zorder=3)
    independent = [
        (
            "Acrobot-v1",
            gym["environments"]["Acrobot-v1"]["main"]["aggregate"],
            "#333333",
            "*",
            (0.555, 1.120),
            "left",
        ),
        (
            "AMM Wide",
            amm["policies"]["Wide_Rebalance_2pct"]["main_tau2"]["aggregate"],
            GOLD,
            "h",
            (0.520, 0.595),
            "left",
        ),
        (
            "Pendulum-v1",
            gym["environments"]["Pendulum-v1"]["main"]["aggregate"],
            CYAN,
            "P",
            (0.855, 0.390),
            "right",
        ),
    ]
    for label, aggregate, color, marker, text_pos, align in independent:
        xi = aggregate["diagnostics"]["auc_p1_test"]
        yi = aggregate["methods"]["CG-BAN-COPE"]["width_ratio_vs_scalar"]
        ax1.scatter(
            [xi],
            [yi],
            # Acrobot-v1 uses a smaller star so its right tip clears the adjacent
            # CG / BS square (v1.3 Scope 3A-1 N-2: 0.02 pt contact).  AMM Wide and
            # Pendulum-v1 keep the v1.3 sizes that the v1.3 review verified.
            s=40 if label == "Acrobot-v1" else 48,
            marker=marker,
            facecolors="none" if label == "AMM Wide" else color,
            edgecolors=color,
            linewidths=1.35 if label == "AMM Wide" else 0.7,
            label=label,
            zorder=6,
        )
        ax1.annotate(
            label,
            (xi, yi),
            xytext=text_pos,
            textcoords="data",
            ha=align,
            va="center",
            fontsize=8,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=3),
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
            zorder=6,
        )
    ax1.set_xlim(0.475, 0.990)
    ax1.set_ylim(0.32, 1.18)
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax1.set_xlabel("Test branch-predictability AUC")
    ax1.set_ylabel("Width ratio or Gate activation")
    panel_title(ax1, "(a) Predictability phase transition")
    handles1, labels1 = ax1.get_legend_handles_labels()
    fig.legend(handles1, labels1, loc="upper left", bbox_to_anchor=(0.105, 0.995), ncol=3, **LEGEND_KW)
    tidy(ax1)

    x_b0 = x.copy()
    x_b1 = x.copy()
    x_b0[-2:] -= 0.008
    x_b1[-2:] += 0.008
    ax2.plot(x, marginal_b1, color=PURPLE, marker="D", ms=4.0, lw=1.3, ls="--", label="Marginal, $B=1$", zorder=3)
    ax2.plot(x_b0, cg_b0, color=BLUE, marker="o", ms=4.4, lw=1.3, ls="-", label="CG, $B=0$",
             markerfacecolor="none", markeredgewidth=1.3, zorder=4)
    ax2.plot(x_b1, cg_b1, color=ORANGE, marker="s", ms=3.0, lw=1.3, ls=":", label="CG, $B=1$", zorder=5)
    ax2.annotate("β=2.5, 4: x-offset ±0.008", xy=(x_b1[-1], cg_b1[-1]), xytext=(0.73, 0.855),
                 fontsize=8, ha="center", va="center", color=INK,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=2, shrinkB=4))
    ax2.axhline(NOMINAL, color=MUTED, lw=0.9, ls="--", zorder=2)
    ax2.set_xlim(0.475, 0.985)
    ax2.set_ylim(0.65, 1.015)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax2.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax2.set_xlabel("Test branch-predictability AUC")
    ax2.set_ylabel("Coverage")
    panel_title(ax2, "(b) Branch coverage")
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(handles2, labels2, loc="upper left", bbox_to_anchor=(0.595, 0.995), ncol=3, **LEGEND_KW)
    tidy(ax2)
    save(fig, "fig9-auc-phase-transition")


def main() -> None:
    amm = load("amm_neural_branch_study.json")
    gym = load("gym_sensor_pomdp_ope.json")
    phase = load("auc_phase_transition_study.json")
    figure8(gym, amm)
    figure9(phase, gym, amm)


if __name__ == "__main__":
    main()
