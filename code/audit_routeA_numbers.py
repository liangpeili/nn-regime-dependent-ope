#!/usr/bin/env python3
"""Read-only audit of Route A tables, figures, and input provenance."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import build_routeA_tables as table_builder

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "paper" / "figures" / "nn"
FIGURE_GENERATORS = {
    "fig0-observation-boundary": "make_nn_figures.py",
    "fig3-l0-coverage": "make_nn_figures.py",
    "fig4-l1-boundary": "make_nn_figures.py",
    "fig5-l2-branches": "make_nn_figures.py",
    "fig6-l3-h": "make_nn_figures.py",
    "fig7-general-pomdp": "make_nn_figures.py",
    "fig8-cg-ban-cope-benchmarks": "make_nn_routeA_figures.py",
    "fig9-auc-phase-transition": "make_nn_routeA_figures.py",
}
SELF_TEST_JSON = ROOT / "results" / "neural_conformal_ope_self_test.json"
REQUIRED_SELF_TEST_CHECKS = {
    "finite_sample_coverage",
    "random_p1_graceful_degradation",
    "informative_p1_width_reduction",
    "test_y_leakage_negative_control",
}
NUMBER = re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass
class AuditResult:
    checked: int = 0
    bad: int = 0
    messages: list[str] = field(default_factory=list)

    @property
    def ok(self) -> int:
        return self.checked - self.bad


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_difference(expected: str, actual: str) -> str:
    expected_lines = expected.splitlines()
    actual_lines = actual.splitlines()
    for index, (left, right) in enumerate(zip(expected_lines, actual_lines), start=1):
        if left != right:
            return f"line {index}: expected {left!r}; actual {right!r}"
    if len(expected_lines) != len(actual_lines):
        return f"line count: expected {len(expected_lines)}; actual {len(actual_lines)}"
    return "content mismatch"


def audit_tables(table_texts: dict[str, str] | None = None, verbose: bool = True) -> AuditResult:
    result = AuditResult()
    expected = table_builder.build_documents()
    for key, expected_text in expected.items():
        path = table_builder.OUTPUTS[key]
        actual = table_texts[key] if table_texts is not None and key in table_texts else path.read_text(encoding="utf-8")
        count = len(NUMBER.findall(expected_text))
        result.checked += count
        if actual != expected_text:
            result.bad += 1
            result.messages.append(f"{key}: FAIL: {first_difference(expected_text, actual)}")
        elif verbose:
            result.messages.append(f"{key}: {count} displayed numeric tokens match JSON-derived output")
    return result


def audit_latex_tables(latex_texts: dict[str, str] | None = None, verbose: bool = True) -> AuditResult:
    result = AuditResult()
    markdown = table_builder.build_documents()
    for key, md_text in markdown.items():
        path = ROOT / "paper" / "latex" / "nn" / "tables" / f"{key}.tex"
        actual = latex_texts[key] if latex_texts is not None and key in latex_texts else path.read_text(encoding="utf-8")
        canonical = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]+\}", "", actual)
        canonical = re.sub(r"\\vspace\{[^}]+\}", "", canonical)
        expected_numbers = NUMBER.findall(md_text)
        actual_numbers = NUMBER.findall(canonical)
        result.checked += len(expected_numbers)
        if actual_numbers != expected_numbers:
            result.bad += 1
            result.messages.append(
                f"{key}.tex: FAIL: numeric sequence differs from JSON-derived Markdown; "
                f"expected {len(expected_numbers)} tokens, found {len(actual_numbers)}"
            )
        for required in (r"\scriptsize", r"\setlength{\tabcolsep}{4pt}"):
            result.checked += 1
            if required not in actual:
                result.bad += 1
                result.messages.append(f"{key}.tex: missing required layout declaration {required}")
        if verbose:
            result.messages.append(f"{key}.tex: {len(expected_numbers)} numeric tokens and layout declarations checked")
    return result


def audit_self_test_json(data: dict | None = None, verbose: bool = True) -> AuditResult:
    result = AuditResult()
    payload = data if data is not None else json.loads(SELF_TEST_JSON.read_text(encoding="utf-8"))
    result.checked += 1
    if payload.get("all_pass") is not True:
        result.bad += 1
        result.messages.append("self-test JSON: all_pass is not true")
    checks = payload.get("checks", {})
    result.checked += 1
    if set(checks) != REQUIRED_SELF_TEST_CHECKS:
        result.bad += 1
        result.messages.append(f"self-test JSON: check keys {sorted(checks)} do not match required keys")
    for name in sorted(REQUIRED_SELF_TEST_CHECKS):
        result.checked += 1
        if checks.get(name, {}).get("pass") is not True:
            result.bad += 1
            result.messages.append(f"self-test JSON: {name} did not pass")
    leakage = checks.get("test_y_leakage_negative_control", {})
    expected = {
        "protocol": "end_to_end_fit_calibrate_predict_after_test_y_and_branch_mutation",
        "weights_byte_identical": True,
        "calibration_exactly_unchanged": True,
        "intervals_exactly_unchanged": True,
    }
    for key, value in expected.items():
        result.checked += 1
        if leakage.get(key) != value:
            result.bad += 1
            result.messages.append(f"self-test JSON: end-to-end control field {key} is invalid")
    result.checked += 1
    if leakage.get("model_hash_before") != leakage.get("model_hash_after"):
        result.bad += 1
        result.messages.append("self-test JSON: model hashes differ")
    if verbose:
        result.messages.append("self-test JSON: four checks, exact keys, and end-to-end leakage control verified")
    return result


def audit_figures(verbose: bool = True) -> AuditResult:
    result = AuditResult()
    for stem, generator in FIGURE_GENERATORS.items():
        result.checked += 1
        manifest_path = FIGURES / f"{stem}.json"
        if not manifest_path.is_file():
            result.bad += 1
            result.messages.append(f"{stem}: missing sidecar")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = {
            "pdf": FIGURES / f"{stem}.pdf",
            "png": FIGURES / f"{stem}.png",
            "generator": Path(table_builder.__file__).with_name(generator),
        }
        for kind, path in paths.items():
            result.checked += 1
            if not path.is_file() or path.stat().st_size == 0:
                result.bad += 1
                result.messages.append(f"{stem}: missing or empty {kind}: {path}")
            elif sha256(path) != manifest["sha256"][kind]:
                result.bad += 1
                result.messages.append(f"{stem}: {kind} SHA256 mismatch")
        for relative, expected_hash in manifest["sha256"]["inputs"].items():
            result.checked += 1
            path = ROOT / relative
            if not path.is_file() or sha256(path) != expected_hash:
                result.bad += 1
                result.messages.append(f"{stem}: input SHA256 mismatch: {relative}")
        result.checked += 1
        expected_dimensions = manifest.get("png_dimensions") or [
            round(value * manifest["png_dpi"]) for value in manifest["canvas_in"]
        ]
        png_path = paths["png"]
        if png_path.is_file():
            with png_path.open("rb") as handle:
                header = handle.read(24)
            actual_dimensions = [int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")]
            if actual_dimensions != expected_dimensions:
                result.bad += 1
                result.messages.append(
                    f"{stem}: PNG dimensions {actual_dimensions} != {expected_dimensions}"
                )
        if verbose:
            result.messages.append(f"{stem}: PDF/PNG, dimensions, generator and JSON input hashes checked")
    return result


def run_audit(
    table_texts: dict[str, str] | None = None,
    latex_texts: dict[str, str] | None = None,
    self_test_data: dict | None = None,
    verbose: bool = True,
) -> AuditResult:
    parts = [
        audit_tables(table_texts=table_texts, verbose=verbose),
        audit_latex_tables(latex_texts=latex_texts, verbose=verbose),
        audit_figures(verbose=verbose),
        audit_self_test_json(data=self_test_data, verbose=verbose),
    ]
    return AuditResult(
        checked=sum(part.checked for part in parts),
        bad=sum(part.bad for part in parts),
        messages=[message for part in parts for message in part.messages],
    )


def self_test() -> int:
    negative = run_audit(verbose=False)
    negative_pass = negative.bad == 0
    print(f"[{'PASS' if negative_pass else 'FAIL'}] negative control: unmodified audit has bad=0")

    original = table_builder.OUTPUTS["table16"].read_text(encoding="utf-8")
    if "0.447×" not in original:
        print("[FAIL] positive control setup: target numeric string not found")
        return 1
    tampered = original.replace("0.447×", "0.448×", 1)
    positive = run_audit(table_texts={"table16": tampered}, verbose=False)
    positive_pass = positive.bad > 0
    print(f"[{'PASS' if positive_pass else 'FAIL'}] positive control: Markdown 0.447→0.448 tamper has bad={positive.bad}")

    latex_original = (ROOT / "paper" / "latex" / "nn" / "tables" / "table16.tex").read_text(encoding="utf-8")
    latex_positive = run_audit(latex_texts={"table16": latex_original.replace("0.447", "0.448", 1)}, verbose=False)
    latex_pass = latex_positive.bad > 0
    print(f"[{'PASS' if latex_pass else 'FAIL'}] positive control: LaTeX 0.447→0.448 tamper has bad={latex_positive.bad}")

    payload = json.loads(SELF_TEST_JSON.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(payload)
    mutated["checks"]["test_y_leakage_negative_control"]["intervals_exactly_unchanged"] = False
    json_positive = run_audit(self_test_data=mutated, verbose=False)
    json_pass = json_positive.bad > 0
    print(f"[{'PASS' if json_pass else 'FAIL'}] positive control: self-test interval tamper has bad={json_positive.bad}")
    return 0 if negative_pass and positive_pass and latex_pass and json_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true", help="run in-memory negative/positive controls")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    result = run_audit()
    for message in result.messages:
        print(message)
    print(f"checked {result.checked} ok {result.ok} bad {result.bad}")
    return 1 if result.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
