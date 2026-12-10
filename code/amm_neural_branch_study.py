from __future__ import annotations

import copy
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
    conformal_quantile,
    coverage_metrics,
    json_safe,
    model_sha256,
)
from policy_value_check import (
    POLICIES,
    THRESHOLDS,
    extract_freeze_episodes,
    position_before,
    true_episode_value,
)
from synthetic_env import (
    REGIME_EXTENDED,
    REGIME_OPEN,
    simulate_market,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "amm_neural_branch_study.json"
N_PER_SPLIT = 1024
SPLIT_SEEDS = {
    "train": tuple(range(5000, 5000 + N_PER_SPLIT)),
    "cal": tuple(range(7000, 7000 + N_PER_SPLIT)),
    "test": tuple(range(9000, 9000 + N_PER_SPLIT)),
}
TRAINING_SEEDS = (101, 202, 303, 404, 505)
GATE_BUDGETS = (0.01, 0.02, 0.03, 0.05)
TAUS = (2, 81)
FEATURE_NAMES = (
    "log_return_1_x100",
    "log_return_2_x100",
    "log_return_4_x100",
    "log_return_8_x100",
    "log_return_24_x100",
    "realized_sd_6_x100",
    "realized_sd_24_x100",
    "anchor_deviation_x100",
    "absolute_anchor_deviation_x100",
    "in_position",
    "pre_regime_open",
    "pre_regime_extended",
    "event_duration_over_81",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def amm_sample(market, episode: dict, policy_name: str) -> Sample:
    policy = POLICIES[policy_name]
    theta = THRESHOLDS[policy_name]
    pre = episode["pre"]
    post = episode["post"]
    pos_pre = position_before(market, policy, pre)
    pos_post = position_before(market, policy, post)
    log_price = np.log(market.pool_price)

    def lagged_return(lag: int) -> float:
        return 100.0 * float(log_price[pre] - log_price[max(0, pre - lag)])

    changes = np.diff(log_price[: pre + 1])
    sd6 = 100.0 * float(np.std(changes[-6:], ddof=0)) if len(changes) else 0.0
    sd24 = 100.0 * float(np.std(changes[-24:], ddof=0)) if len(changes) else 0.0
    deviation = (
        float(market.pool_price[pre] / pos_pre.anchor - 1.0)
        if pos_pre.in_pos
        else 0.0
    )
    pre_regime = int(market.regime[pre])
    features = np.array(
        [
            lagged_return(1),
            lagged_return(2),
            lagged_return(4),
            lagged_return(8),
            lagged_return(24),
            sd6,
            sd24,
            100.0 * deviation,
            100.0 * abs(deviation),
            float(pos_pre.in_pos),
            float(pre_regime == REGIME_OPEN),
            float(pre_regime == REGIME_EXTENDED),
            episode["tau"] / 81.0,
        ],
        dtype=np.float64,
    )
    y = true_episode_value(market, episode, policy)
    post_regime = int(market.regime[post])
    next_regime = (
        int(market.regime[post + 1]) if post + 1 < len(market.regime) else post_regime
    )
    post_action = policy(
        post,
        post_regime,
        next_regime,
        float(market.pool_price[post]),
        pos_post,
    )
    branch = int(post_action in (1, 2))
    near = "near" if abs(deviation) > 0.5 * theta else "far"
    side = "above" if deviation > 0.0 else "below" if deviation < 0.0 else "flat"
    pre_group = f"{near}_{side}"
    return Sample(
        features[None, :],
        np.array([y]),
        np.array([branch]),
        np.array([pre_group]),
        np.array([str(pre_regime)]),
    )


def combine(samples: list[Sample]) -> Sample:
    return Sample(
        np.vstack([sample.x for sample in samples]),
        np.concatenate([sample.y for sample in samples]),
        np.concatenate([sample.branch for sample in samples]),
        np.concatenate([sample.pre_group for sample in samples]),
        np.concatenate([sample.regime for sample in samples]),
    )


def generate_data() -> dict:
    data = {
        policy: {tau: {} for tau in TAUS}
        for policy in POLICIES
    }
    event_counts = {str(tau): 0 for tau in TAUS}
    started = time.time()
    for split, seeds in SPLIT_SEEDS.items():
        split_samples = {
            policy: {tau: [] for tau in TAUS}
            for policy in POLICIES
        }
        for index, seed in enumerate(seeds):
            market = simulate_market(seed)
            all_episodes = extract_freeze_episodes(market)
            episodes = {
                tau: [episode for episode in all_episodes if episode["tau"] == tau]
                for tau in TAUS
            }
            if any(len(episodes[tau]) != 1 for tau in TAUS):
                raise RuntimeError(
                    f"seed {seed} does not have exactly one event for each tau in {TAUS}"
                )
            for tau in TAUS:
                event_counts[str(tau)] += 1
                for policy in POLICIES:
                    split_samples[policy][tau].append(
                        amm_sample(market, episodes[tau][0], policy)
                    )
            if (index + 1) % 256 == 0:
                print(f"AMM generate {split} {index + 1}/{len(seeds)}", flush=True)
        for policy in POLICIES:
            for tau in TAUS:
                data[policy][tau][split] = combine(split_samples[policy][tau])
    return {
        "data": data,
        "generation_seconds": time.time() - started,
        "event_counts": event_counts,
    }


def random_gate_prediction(model, cal: Sample, test: Sample, seed: int) -> dict:
    random_model = copy.deepcopy(model)
    random_cal = np.random.default_rng(seed).random(len(cal.y))
    random_test = np.random.default_rng(seed + 1).random(len(test.y))
    random_model.cal_p1 = random_cal
    random_model.tau1 = -conformal_quantile(
        -random_cal[cal.branch == 1], random_model.alpha_gate
    )
    return random_model.predict(test.x, test.pre_group, random_p1=random_test)


def counts(data: dict, policy: str, tau: int) -> dict:
    output = {}
    for split in ("train", "cal", "test"):
        sample = data[policy][tau][split]
        output[split] = {
            "n": len(sample.y),
            "n_hold": int((sample.branch == 0).sum()),
            "n_rebalance": int((sample.branch == 1).sum()),
            "rebalance_fraction": float(sample.branch.mean()),
            "y_mean": float(sample.y.mean()),
            "y_sd": float(sample.y.std(ddof=1)),
        }
    return output


def run_study(data: dict, epochs: int = 100) -> dict:
    results = {}
    for policy_index, policy in enumerate(POLICIES):
        started = time.time()
        main_runs = []
        transfer_runs = []
        random_runs = []
        sensitivity_runs = {str(gate): [] for gate in GATE_BUDGETS}
        calibrations = []
        main = data[policy][2]
        transfer = data[policy][81]
        for seed_index, training_seed in enumerate(TRAINING_SEEDS):
            model = NeuralConformalOPE(seed=training_seed, epochs=epochs)
            model.fit(main["train"]).calibrate(main["cal"], main["test"].x)
            prediction = model.predict(main["test"].x, main["test"].pre_group)
            metrics = coverage_metrics(prediction, main["test"])
            metrics["diagnostics"]["auc_p1_cal"] = float(
                roc_auc_score(main["cal"].branch, model.cal_p1)
            )
            main_runs.append(metrics)
            calibrations.append(
                {
                    "training_seed": training_seed,
                    "model_sha256": model_sha256(model),
                    "q_scalar": {str(k): v for k, v in model.q_scalar.items()},
                    "q_branch_union": {str(k): v for k, v in model.q_branch.items()},
                    "q_branch_gate": {str(k): v for k, v in model.q_branch_gate.items()},
                    "tau1": model.tau1,
                    "domain_auc": model.domain_auc,
                }
            )
            random_prediction = random_gate_prediction(
                model,
                main["cal"],
                main["test"],
                410000 + 100 * policy_index + 2 * seed_index,
            )
            random_runs.append(coverage_metrics(random_prediction, main["test"]))
            for gate in GATE_BUDGETS:
                if math.isclose(gate, 0.02):
                    sensitivity_runs[str(gate)].append(metrics)
                    continue
                variant = copy.deepcopy(model)
                variant.alpha_gate = gate
                variant.alpha_cal = variant.alpha - gate
                variant.calibrate(main["cal"], main["test"].x)
                variant_prediction = variant.predict(
                    main["test"].x, main["test"].pre_group
                )
                sensitivity_runs[str(gate)].append(
                    coverage_metrics(variant_prediction, main["test"])
                )

            transfer_model = NeuralConformalOPE(seed=training_seed, epochs=epochs)
            transfer_model.fit(transfer["train"]).calibrate(
                transfer["cal"], main["test"].x
            )
            transfer_prediction = transfer_model.predict(
                main["test"].x, main["test"].pre_group
            )
            transfer_metrics = coverage_metrics(transfer_prediction, main["test"])
            transfer_metrics["diagnostics"]["auc_p1_cal"] = float(
                roc_auc_score(transfer["cal"].branch, transfer_model.cal_p1)
            )
            transfer_runs.append(transfer_metrics)
            print(
                f"AMM {policy} training seed {training_seed} complete",
                flush=True,
            )
        results[policy] = {
            "main_tau2": {
                "counts": counts(data, policy, 2),
                "aggregate": aggregate_seed_metrics(main_runs),
                "auc_p1_cal_mean": float(
                    np.mean([run["diagnostics"]["auc_p1_cal"] for run in main_runs])
                ),
                "seed_runs": main_runs,
                "calibrations": calibrations,
            },
            "transfer_tau81_to_tau2": {
                "train_cal_counts": counts(data, policy, 81),
                "test_counts": counts(data, policy, 2)["test"],
                "aggregate": aggregate_seed_metrics(transfer_runs),
                "auc_p1_cal_mean": float(
                    np.mean([run["diagnostics"]["auc_p1_cal"] for run in transfer_runs])
                ),
                "seed_runs": transfer_runs,
            },
            "gate_sensitivity_frozen_predictors": {
                gate: aggregate_seed_metrics(runs)
                for gate, runs in sensitivity_runs.items()
            },
            "random_p1_ablation": {
                "aggregate": aggregate_seed_metrics(random_runs),
                "seed_runs": random_runs,
            },
            "elapsed_seconds": time.time() - started,
        }
    return results


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.time()
    generated = generate_data()
    data = generated["data"]
    for policy in POLICIES:
        for tau in TAUS:
            for split in ("cal", "test"):
                n_rebalance = int(data[policy][tau][split].branch.sum())
                if n_rebalance < 100:
                    raise RuntimeError(
                        f"sample gate failed: {policy} tau={tau} {split} n_rebalance={n_rebalance}"
                    )
    result = {
        "kind": "amm_neural_branch_study",
        "date": "2026-12-08",
        "metadata": {
            "alpha": 0.10,
            "alpha_gate_main": 0.02,
            "gate_budgets": list(GATE_BUDGETS),
            "n_per_split": N_PER_SPLIT,
            "split_seeds": {
                key: [min(value), max(value)] for key, value in SPLIT_SEEDS.items()
            },
            "training_seeds": list(TRAINING_SEEDS),
            "epochs": 100,
            "hidden_width": 64,
            "torch_threads": 1,
            "one_event_window_per_seed_and_tau": True,
            "event_counts": generated["event_counts"],
            "generation_seconds": generated["generation_seconds"],
            "feature_names": list(FEATURE_NAMES),
            "feature_protocol": "Only observed pool-price history through pre-anchor, observable position, known calendar regime and known event duration are used. Latent prices and post-anchor outcomes never enter features.",
            "transfer_protocol": "Fit and calibrate on independent tau=81 splits; evaluate unchanged on the fixed tau=2 test split.",
            "gate_sensitivity_protocol": "Freeze the default alpha_gate=0.02 training predictors and change calibration budgets only; no test-based selection.",
            "covshift_protocol": "A logistic domain classifier uses calibration and unlabeled test features only; test returns and branches are never used.",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "code_sha256": sha256(Path(__file__)),
            "core_sha256": sha256(ROOT / "code" / "neural_conformal_ope.py"),
        },
        "methods": list(METHODS),
        "policies": run_study(data),
        "elapsed_seconds": time.time() - started,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    print(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
