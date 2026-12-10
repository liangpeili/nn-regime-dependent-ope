from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from neural_conformal_ope import (
    METHODS,
    NeuralConformalOPE,
    Sample,
    aggregate_seed_metrics,
    coverage_metrics,
    json_safe,
    model_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "auc_phase_transition_study.json"
BETAS = (0.0, 0.5, 1.0, 1.5, 2.5, 4.0)
TRAINING_SEEDS = (101, 202, 303, 404, 505)
SPLIT_SIZES = {"train": 1000, "cal": 500, "test": 500}
ALPHA = 0.10
ALPHA_GATE = 0.02
EPOCHS = 100
TARGET_BRANCH_FRACTION = 0.20
RESIDUAL_SCALE_RATIO = 3.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve_intercept(beta: float) -> float:
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    x1 = np.sqrt(2.0) * nodes
    weights = weights / np.sqrt(np.pi)

    def expected_probability(intercept: float) -> float:
        logits = intercept + beta * x1
        return float(np.dot(weights, 1.0 / (1.0 + np.exp(-logits))))

    lower, upper = -20.0, 20.0
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if expected_probability(midpoint) < TARGET_BRANCH_FRACTION:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def split_seed(beta_index: int, split: str) -> int:
    offset = {"train": 0, "cal": 1000, "test": 2000}[split]
    return 210000 + 10000 * beta_index + offset


def generate_sample(beta: float, intercept: float, seed: int, n: int) -> Sample:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    probability = 1.0 / (1.0 + np.exp(-(intercept + beta * x[:, 0])))
    branch = rng.binomial(1, probability).astype(np.int64)
    base_scale = 0.20 * np.exp(0.20 * x[:, 1] - 0.15 * x[:, 2])
    skewed_residual = (rng.gamma(shape=2.0, scale=1.0, size=n) - 2.0) / np.sqrt(2.0)
    mean = 0.35 * x[:, 1] - 0.25 * x[:, 2] + branch * (
        0.8 + 0.55 * x[:, 0] + 0.30 * x[:, 3]
    )
    residual_scale = base_scale * np.where(branch == 1, RESIDUAL_SCALE_RATIO, 1.0)
    y = mean + residual_scale * skewed_residual
    pre_group = np.char.add(
        np.where(x[:, 1] >= 0.0, "X2+", "X2-"),
        np.where(x[:, 2] >= 0.0, "_X3+", "_X3-"),
    )
    return Sample(x, y, branch, pre_group, np.repeat("synthetic", n))


def generate_splits(beta_index: int) -> dict[str, Sample]:
    beta = BETAS[beta_index]
    intercept = solve_intercept(beta)
    return {
        split: generate_sample(beta, intercept, split_seed(beta_index, split), n)
        for split, n in SPLIT_SIZES.items()
    }


def sample_summary(sample: Sample) -> dict:
    output = {
        "n": len(sample.y),
        "branch1_fraction": float(sample.branch.mean()),
        "n_branch0": int((sample.branch == 0).sum()),
        "n_branch1": int(sample.branch.sum()),
    }
    for branch in (0, 1):
        mask = sample.branch == branch
        residual = sample.y[mask] - (
            0.35 * sample.x[mask, 1]
            - 0.25 * sample.x[mask, 2]
            + branch * (0.8 + 0.55 * sample.x[mask, 0] + 0.30 * sample.x[mask, 3])
        )
        output[f"residual_sd_branch{branch}"] = float(residual.std(ddof=1))
        output[f"residual_skew_branch{branch}"] = float(
            np.mean(((residual - residual.mean()) / residual.std(ddof=0)) ** 3)
        )
    return output


def fit_runs(train: Sample, cal: Sample, test: Sample) -> dict:
    runs = []
    calibrations = []
    for training_seed in TRAINING_SEEDS:
        model = NeuralConformalOPE(
            alpha=ALPHA,
            alpha_gate=ALPHA_GATE,
            seed=training_seed,
            epochs=EPOCHS,
        )
        model.fit(train).calibrate(cal, test.x)
        prediction = model.predict(test.x, test.pre_group)
        metrics = coverage_metrics(prediction, test)
        metrics["diagnostics"]["auc_p1_cal"] = float(
            roc_auc_score(cal.branch, model.cal_p1)
        )
        runs.append(metrics)
        calibrations.append(
            {
                "training_seed": training_seed,
                "model_sha256": model_sha256(model),
                "tau1": model.tau1,
                "q_scalar": model.q_scalar,
                "q_branch_union": model.q_branch,
                "q_branch_gate": model.q_branch_gate,
            }
        )
    aggregate = aggregate_seed_metrics(runs)
    bs_width = aggregate["methods"]["BS-NCQR-Union"]["mean_width"]
    for method in METHODS:
        aggregate["methods"][method]["width_ratio_vs_bs_union"] = (
            aggregate["methods"][method]["mean_width"] / bs_width
        )
    return {
        "aggregate": aggregate,
        "auc_p1_cal_mean": float(
            np.mean([run["diagnostics"]["auc_p1_cal"] for run in runs])
        ),
        "seed_runs": runs,
        "calibrations": calibrations,
    }


def self_test() -> dict:
    first = generate_splits(2)
    second = generate_splits(2)
    deterministic_data = all(
        np.array_equal(first[split].x, second[split].x)
        and np.array_equal(first[split].y, second[split].y)
        and np.array_equal(first[split].branch, second[split].branch)
        for split in SPLIT_SIZES
    )
    train, cal, test = (first[split] for split in ("train", "cal", "test"))

    def fit_and_predict() -> tuple[NeuralConformalOPE, dict]:
        model = NeuralConformalOPE(
            alpha=ALPHA, alpha_gate=ALPHA_GATE, seed=991, epochs=30
        )
        model.fit(train).calibrate(cal, test.x)
        return model, model.predict(test.x, test.pre_group)

    model, before = fit_and_predict()
    repeat_model, repeat = fit_and_predict()
    deterministic_fit = model_sha256(model) == model_sha256(repeat_model) and all(
        np.array_equal(before["intervals"][method][side], repeat["intervals"][method][side])
        for method in METHODS
        for side in (0, 1)
    )
    before_hash = model_sha256(model)
    before_fingerprint = model.calibration_fingerprint()
    mutated_test = Sample(
        test.x, test.y + 100000.0, test.branch, test.pre_group, test.regime
    )
    after = model.predict(mutated_test.x, mutated_test.pre_group)
    after_fingerprint = model.calibration_fingerprint()
    calibration_same = all(
        np.array_equal(before_fingerprint[key], after_fingerprint[key])
        if isinstance(before_fingerprint[key], np.ndarray)
        else before_fingerprint[key] == after_fingerprint[key]
        for key in before_fingerprint
    )
    intervals_same = all(
        np.array_equal(before["intervals"][method][side], after["intervals"][method][side])
        for method in METHODS
        for side in (0, 1)
    )
    zero_leakage = bool(
        before_hash == model_sha256(model) and calibration_same and intervals_same
    )
    return {
        "all_pass": bool(deterministic_data and deterministic_fit and zero_leakage),
        "deterministic_data_and_pipeline": {
            "pass": bool(deterministic_data and deterministic_fit),
            "data_exactly_unchanged": deterministic_data,
            "model_and_intervals_exactly_unchanged": deterministic_fit,
        },
        "zero_test_y_leakage": {
            "pass": zero_leakage,
            "model_hash_before": before_hash,
            "model_hash_after": model_sha256(model),
            "calibration_exactly_unchanged": calibration_same,
            "intervals_exactly_unchanged": intervals_same,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.time()
    self_test_result = self_test()
    if not self_test_result["all_pass"]:
        raise RuntimeError("AUC phase-transition self-test failed")
    if args.self_test:
        print(json.dumps(json_safe(self_test_result), indent=2, allow_nan=False))
        return

    levels = []
    for beta_index, beta in enumerate(BETAS):
        print(f"AUC phase transition beta={beta}", flush=True)
        splits = generate_splits(beta_index)
        result = fit_runs(splits["train"], splits["cal"], splits["test"])
        levels.append(
            {
                "beta": beta,
                "beta0": solve_intercept(beta),
                "split_seeds": {
                    split: split_seed(beta_index, split) for split in SPLIT_SIZES
                },
                "sample_summaries": {
                    split: sample_summary(sample) for split, sample in splits.items()
                },
                **result,
            }
        )
    output = {
        "kind": "auc_phase_transition_study",
        "date": "2026-12-08",
        "metadata": {
            "alpha": ALPHA,
            "alpha_gate": ALPHA_GATE,
            "betas": list(BETAS),
            "training_seeds": list(TRAINING_SEEDS),
            "split_sizes": SPLIT_SIZES,
            "epochs": EPOCHS,
            "target_marginal_branch1_fraction": TARGET_BRANCH_FRACTION,
            "dgp": "X~N(0,I4); B~Bernoulli(sigmoid(beta0+beta*X1)); beta0 solves E[P(B=1)]=0.20 by Gauss-Hermite quadrature. Y=0.35*X2-0.25*X3+B*(0.8+0.55*X1+0.30*X4)+scale*(Gamma(2)-2)/sqrt(2); scale=0.20*exp(0.20*X2-0.15*X3)*(1+2.5*B), giving a 3.5x B1/B0 residual-scale ratio.",
            "design_protocol": "Intercepts and all split seeds are fixed before fitting; no test outcomes are used for design, training, calibration, or selection.",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "code_sha256": sha256(Path(__file__)),
            "core_sha256": sha256(ROOT / "code" / "neural_conformal_ope.py"),
        },
        "methods": list(METHODS),
        "self_test": self_test_result,
        "levels": levels,
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(output), indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
