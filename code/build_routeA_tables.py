#!/usr/bin/env python3
"""Build Route A Markdown tables directly from the three result JSON files."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
INPUTS = {
    "gym": RES / "gym_sensor_pomdp_ope.json",
    "amm": RES / "amm_neural_branch_study.json",
    "phase": RES / "auc_phase_transition_study.json",
}
OUTPUTS = {
    "table16": OUT / "table16-cg-ban-cope-main.md",
    "table17": OUT / "table17-auc-phase-transition.md",
    "table18": OUT / "table18-routeA-sensitivity-loro.md",
}
METHODS = [
    "Marginal-NCQR",
    "Pre-Mondrian-NCQR",
    "CovShift-WCP",
    "Scalar-Branch-Union",
    "BS-NCQR-Union",
    "CG-BAN-COPE",
]


def load_inputs() -> dict[str, dict]:
    return {key: json.loads(path.read_text(encoding="utf-8")) for key, path in INPUTS.items()}


def finite_number(value: float | str) -> bool:
    return not isinstance(value, str) and math.isfinite(value)


def fmt(value: float | str, digits: int) -> str:
    if not finite_number(value):
        return "+inf" if str(value).lower() != "-infinity" else "-inf"
    return f"{float(value):.{digits}f}"


def cov(value: float | str) -> str:
    return fmt(value, 4)


def auc(value: float | str) -> str:
    return fmt(value, 3)


def width(value: float | str) -> str:
    if not finite_number(value):
        return fmt(value, 3)
    return fmt(value, 6 if abs(float(value)) < 0.1 else 3)


def ratio(value: float | str) -> str:
    return fmt(value, 3) + ("×" if finite_number(value) else "")


def wilson(branch: dict) -> str:
    interval = branch["coverage_wilson_ci95_repeated_fit_descriptive"]
    return f"{cov(branch['coverage_mean'])} [{cov(interval[0])}, {cov(interval[1])}]"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def method_cells(methods: dict, method: str) -> list[str]:
    rec = methods[method]
    bs_width = methods["BS-NCQR-Union"]["mean_width"]
    if finite_number(rec["mean_width"]) and finite_number(bs_width):
        vs_bs: float | str = rec["mean_width"] / bs_width
    else:
        vs_bs = "Infinity"
    return [
        cov(rec["coverage_mean"]),
        wilson(rec["branches"]["0"]),
        wilson(rec["branches"]["1"]),
        width(rec["mean_width"]),
        ratio(rec["width_ratio_vs_marginal"]),
        ratio(rec["width_ratio_vs_scalar"]),
        ratio(vs_bs),
    ]


MAIN_HEADERS = [
    "Method",
    "Overall",
    "B0 cov. [95% Wilson]",
    "B1 cov. [95% Wilson]",
    "Width",
    "/Marginal",
    "/Scalar",
    "/BS",
]


def main_table(aggregate: dict, benchmark: str | None = None) -> str:
    headers = (["Benchmark"] if benchmark is not None else []) + MAIN_HEADERS
    rows = []
    for method in METHODS:
        prefix = [benchmark] if benchmark is not None else []
        rows.append(prefix + [method] + method_cells(aggregate["methods"], method))
    return table(headers, rows)


def gym_main(data: dict, env: str) -> dict:
    return data["environments"][env]["main"]["aggregate"]


def amm_main(data: dict, policy: str) -> dict:
    return data["policies"][policy]["main_tau2"]["aggregate"]


def diagnostic_note(records: list[tuple[str, dict]]) -> str:
    return "; ".join(
        f"{label}: AUC={auc(rec['diagnostics']['auc_p1_test'])}, "
        f"Gate={auc(rec['diagnostics']['gate_open_rate'])}"
        for label, rec in records
    )


def build_table16(data: dict[str, dict]) -> str:
    gym, amm = data["gym"], data["amm"]
    pendulum = gym_main(gym, "Pendulum-v1")
    acrobot = gym_main(gym, "Acrobot-v1")
    wide = amm_main(amm, "Wide_Rebalance_2pct")
    narrow = amm_main(amm, "Narrow_Rebalance_1pct")
    alpha = gym["metadata"]["alpha"]
    alpha_gate = gym["metadata"]["alpha_gate_main"]
    n_seeds = len(gym["metadata"]["training_seeds"])
    n_amm = amm["metadata"]["n_per_split"]
    wilson_note = pendulum["wilson_note"]
    return f"""# Table 16 — Branch-aware neural conformal OPE across three benchmarks

## Panel A. Pendulum-v1

{main_table(pendulum)}

## Panel B. AMM Wide Rebalance 2% ($\\tau=2$, {n_amm} independent seeds)

{main_table(wide)}

## Panel C. Low-AUC and negative-result controls: Acrobot-v1 and AMM Narrow Rebalance 1% ($\\tau=2$)

{main_table(acrobot, "Acrobot-v1")}

{main_table(narrow, "AMM Narrow")}

Notes. Nominal coverage is {1-alpha:.2f} ($\\alpha={alpha:.2f}$); the main gate budget is
$\\alpha_{{\\mathrm{{gate}}}}={alpha_gate:.2f}$, with {n_seeds} training seeds. Widths are mean interval widths;
/Marginal, /Scalar, and /BS divide by the unrounded mean widths of Marginal-NCQR,
Scalar-Branch-Union, and BS-NCQR-Union, respectively. All {n_seeds} fits share one fixed
calibration set and one fixed test set. {wilson_note}
Test branch-predictability and overall Gate activation: {diagnostic_note([
    ("Pendulum-v1", pendulum), ("AMM Wide", wide),
    ("Acrobot-v1", acrobot), ("AMM Narrow", narrow),
])}.
"""


def build_table17(data: dict[str, dict]) -> str:
    phase, gym, amm = data["phase"], data["gym"], data["amm"]
    headers = [
        "$\\beta$", "AUC_test", "Gate overall", "Gate B0", "Gate B1",
        "Marginal B1", "Scalar B1", "BS B1", "CG B0", "CG B1", "CG Width",
        "CG/Scalar", "CG/BS",
    ]
    rows = []
    for level in phase["levels"]:
        aggregate = level["aggregate"]
        methods = aggregate["methods"]
        diag = aggregate["diagnostics"]
        cg = methods["CG-BAN-COPE"]
        rows.append([
            fmt(level["beta"], 1),
            auc(diag["auc_p1_test"]),
            auc(diag["gate_open_rate"]),
            auc(diag["gate_open_rate_by_branch"]["0"]),
            auc(diag["gate_open_rate_by_branch"]["1"]),
            cov(methods["Marginal-NCQR"]["branches"]["1"]["coverage_mean"]),
            cov(methods["Scalar-Branch-Union"]["branches"]["1"]["coverage_mean"]),
            cov(methods["BS-NCQR-Union"]["branches"]["1"]["coverage_mean"]),
            cov(cg["branches"]["0"]["coverage_mean"]),
            cov(cg["branches"]["1"]["coverage_mean"]),
            width(cg["mean_width"]),
            ratio(cg["width_ratio_vs_scalar"]),
            ratio(cg["width_ratio_vs_bs_union"]),
        ])
    random_specs = [
        ("Wide AMM", amm["policies"]["Wide_Rebalance_2pct"]),
        ("Narrow AMM", amm["policies"]["Narrow_Rebalance_1pct"]),
        ("Pendulum-v1", gym["environments"]["Pendulum-v1"]["main"]),
        ("Acrobot-v1", gym["environments"]["Acrobot-v1"]["main"]),
    ]
    random_rows = []
    for label, record in random_specs:
        aggregate = record["random_p1_ablation"]["aggregate"]
        cg = aggregate["methods"]["CG-BAN-COPE"]
        random_rows.append([
            label,
            auc(aggregate["diagnostics"]["auc_p1_test"]),
            auc(aggregate["diagnostics"]["gate_open_rate"]),
            cov(cg["branches"]["0"]["coverage_mean"]),
            cov(cg["branches"]["1"]["coverage_mean"]),
            ratio(cg["width_ratio_vs_scalar"]),
        ])
    alpha = phase["metadata"]["alpha"]
    alpha_gate = phase["metadata"]["alpha_gate"]
    n_seeds = len(phase["metadata"]["training_seeds"])
    return f"""# Table 17 — Controlled predictability phase transition and graceful degradation

## Panel A. Controlled synthetic predictability levels

{table(headers, rows)}

## Panel B. Random $\\hat p_1$ degradation ablation

{table(["Benchmark", "Random AUC", "Gate", "CG B0", "CG B1", "CG/Scalar"], random_rows)}

Notes. Panel A uses the six prespecified $\\beta$ levels, {n_seeds} training seeds,
$\\alpha={alpha:.2f}$, and $\\alpha_{{\\mathrm{{gate}}}}={alpha_gate:.2f}$. All fits share one fixed
calibration set and one fixed test set. AUC_test is the mean test AUC over
training-seed runs; Gate columns are activation fractions overall and by branch.
Coverage entries are repeated-fit means; widths and width ratios use unrounded means.
Panel B replaces the learned branch predictor with a random predictor; Random AUC and
Gate are the corresponding test diagnostics. B0/B1 denote the true outcome branches.
"""


def sensitivity_rows(record: dict, label: str, budgets: list[float]) -> list[list[str]]:
    rows = []
    for budget in budgets:
        key = str(budget)
        block = record["gate_sensitivity_frozen_predictors"][key]
        cg = block["methods"]["CG-BAN-COPE"]
        rows.append([
            label,
            fmt(budget, 2),
            cov(cg["branches"]["0"]["coverage_mean"]),
            cov(cg["branches"]["1"]["coverage_mean"]),
            width(cg["mean_width"]),
            ratio(cg["width_ratio_vs_scalar"]),
            auc(block["diagnostics"]["gate_open_rate"]),
        ])
    return rows


def build_table18(data: dict[str, dict]) -> str:
    gym, amm = data["gym"], data["amm"]
    budgets = gym["metadata"]["gate_budgets"]
    sensitivity_specs = [
        ("Pendulum-v1", gym["environments"]["Pendulum-v1"]["main"]),
        ("Acrobot-v1", gym["environments"]["Acrobot-v1"]["main"]),
        ("AMM Wide", amm["policies"]["Wide_Rebalance_2pct"]),
        ("AMM Narrow", amm["policies"]["Narrow_Rebalance_1pct"]),
    ]
    rows = []
    for label, record in sensitivity_specs:
        rows.extend(sensitivity_rows(record, label, budgets))
    loro_headers = ["Environment"] + MAIN_HEADERS
    loro_rows = []
    for env in ["Pendulum-v1", "Acrobot-v1"]:
        aggregate = gym["environments"][env]["loro_outage"]["aggregate"]
        for method in METHODS:
            loro_rows.append([env] + [method] + method_cells(aggregate["methods"], method))
    transfer_headers = ["Policy"] + MAIN_HEADERS
    transfer_rows = []
    for label, policy in [("Wide", "Wide_Rebalance_2pct"), ("Narrow", "Narrow_Rebalance_1pct")]:
        aggregate = amm["policies"][policy]["transfer_tau81_to_tau2"]["aggregate"]
        for method in METHODS:
            transfer_rows.append([label] + [method] + method_cells(aggregate["methods"], method))
    alpha = gym["metadata"]["alpha"]
    n_seeds = len(gym["metadata"]["training_seeds"])
    loro_p = gym["environments"]["Pendulum-v1"]["loro_outage"]["aggregate"]
    loro_a = gym["environments"]["Acrobot-v1"]["loro_outage"]["aggregate"]
    transfer_w = amm["policies"]["Wide_Rebalance_2pct"]["transfer_tau81_to_tau2"]["aggregate"]
    transfer_n = amm["policies"]["Narrow_Rebalance_1pct"]["transfer_tau81_to_tau2"]["aggregate"]
    transfer_counts = {
        label: amm["policies"][policy]["transfer_tau81_to_tau2"]
        for label, policy in [("Wide", "Wide_Rebalance_2pct"), ("Narrow", "Narrow_Rebalance_1pct")]
    }
    cal_w = transfer_counts["Wide"]["train_cal_counts"]["cal"]
    test_w = transfer_counts["Wide"]["test_counts"]
    cal_n = transfer_counts["Narrow"]["train_cal_counts"]["cal"]
    test_n = transfer_counts["Narrow"]["test_counts"]
    return f"""# Table 18 — Gate-budget sensitivity, LORO missing-outage shift, and cross-duration transfer

## Panel A. CG-BAN-COPE with frozen predictors and varied Gate budget

{table(["Benchmark", "$\\alpha_{\\mathrm{gate}}$", "B0", "B1", "Width", "/Scalar", "Gate"], rows)}

## Panel B. LORO with the outage regime missing from training and calibration

{table(loro_headers, loro_rows)}

## Panel C. AMM cross-duration transfer, $\\tau=81 \\rightarrow 2$

{table(transfer_headers, transfer_rows)}

Notes. All panels use nominal coverage {1-alpha:.2f} ($\\alpha={alpha:.2f}$) and {n_seeds} training seeds.
Panel A changes only calibration Gate budgets; predictors remain frozen. All fits in every
panel share one fixed calibration set and one fixed test set. Panel B removes outage
from LORO training/calibration while retaining the fixed outage test set. CovShift-WCP has
+inf width and width ratios for both environments; Pendulum-v1 Pre-Mondrian-NCQR also has
+inf width and ratios on 1,200/2,500 evaluations (B1=0.543). In Acrobot-v1 LORO,
Pre-Mondrian-NCQR falls back to q_marginal on 50% of test points because their pre-group
is absent from calibration. The domain-classifier AUC and density weights are in-sample
fits, so infinite weighted intervals are implementation-dependent. LORO diagnostics:
{diagnostic_note([("Pendulum-v1", loro_p), ("Acrobot-v1", loro_a)])}.
Panel C fits and calibrates on independent $\\tau=81$ splits and evaluates unchanged on the
fixed $\\tau=2$ test split; CovShift-WCP has +inf width and width ratios for both policies.
This is a single confounded (duration, scale, prevalence, and covariate-support) shift:
Wide y_sd contracts {cal_w['y_sd']/test_w['y_sd']:.1f}x (Narrow {cal_n['y_sd']/test_n['y_sd']:.1f}x),
Wide y_mean flips from {cal_w['y_mean']:+.5f} to {test_w['y_mean']:+.5f}, Wide rebalance
prevalence shifts from {cal_w['rebalance_fraction']:.3f} to {test_w['rebalance_fraction']:.3f}
(Narrow {cal_n['rebalance_fraction']:.3f} to {test_n['rebalance_fraction']:.3f}), and the
model input event_duration_over_81 moves from 1.000 to {2/81:.3f}, outside training support.
Transfer diagnostics: {diagnostic_note([("Wide", transfer_w), ("Narrow", transfer_n)])}.
"""


def build_documents(data: dict[str, dict] | None = None) -> dict[str, str]:
    data = load_inputs() if data is None else data
    return {
        "table16": build_table16(data),
        "table17": build_table17(data),
        "table18": build_table18(data),
    }


def main() -> None:
    documents = build_documents()
    for key, text in documents.items():
        path = OUTPUTS[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
