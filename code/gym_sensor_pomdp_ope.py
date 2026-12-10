from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from neural_conformal_ope import (
    METHODS,
    MLP,
    NeuralConformalOPE,
    Sample,
    _network_prediction,
    _train_network,
    aggregate_seed_metrics,
    conformal_quantile,
    coverage_metrics,
    json_safe,
    model_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "gym_sensor_pomdp_ope.json"
SELF_TEST_JSON = ROOT / "results" / "gym_sensor_pomdp_ope_self_test.json"
ENVIRONMENTS = ("Pendulum-v1", "Acrobot-v1")
SPLIT_SEEDS = {
    "train": tuple(range(120000, 121000)),
    "cal": tuple(range(130000, 130500)),
    "test": tuple(range(140000, 140500)),
}
LORO_SEEDS = {
    "train": tuple(range(150000, 151000)),
    "cal": tuple(range(160000, 160500)),
}
TRAINING_SEEDS = (101, 202, 303, 404, 505)
GATE_BUDGETS = (0.01, 0.02, 0.03, 0.05)
POLICY_SEED = 777
BRANCH_DESIGN_QUANTILE = 0.75
NORMAL_STEPS = set(range(0, 35)) | set(range(75, 100))
DEGRADED_STEPS = set(range(35, 55))
OUTAGE_STEPS = set(range(55, 75))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_env(env_name: str):
    return gym.make(env_name)


def sensor_regime(step: int, include_outage: bool = True) -> str:
    if step in DEGRADED_STEPS:
        return "degraded"
    if include_outage and step in OUTAGE_STEPS:
        return "outage"
    return "normal"


def sensor_parameters(env_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if env_name == "Pendulum-v1":
        return (
            np.array([0.02, 0.02, 0.05]),
            np.array([0.03, 0.03, 0.08]),
            np.array([0.0015, 0.0015, 0.004]),
        )
    return (
        np.array([0.01, 0.01, 0.01, 0.01, 0.04, 0.08]),
        np.array([0.02, 0.02, 0.02, 0.02, 0.08, 0.16]),
        np.array([0.001, 0.001, 0.001, 0.001, 0.004, 0.008]),
    )


def analytic_action(env_name: str, observation: np.ndarray):
    if env_name == "Pendulum-v1":
        cosine, sine, velocity = observation
        return float(np.clip(-2.5 * sine - 0.35 * velocity, -2.0, 2.0))
    cos1, sin1, cos2, sin2, velocity1, velocity2 = observation
    return 2 if velocity2 > 0.0 else 0


class TorchPolicy:
    def __init__(self, env_name: str, network: nn.Module, mean: np.ndarray, scale: np.ndarray):
        self.env_name = env_name
        self.network = network
        self.mean = mean
        self.scale = scale
        self.network.eval()

    def action(self, belief: np.ndarray):
        x = ((belief - self.mean) / self.scale)[None, :]
        output = _network_prediction(self.network, x)[0, 0]
        if self.env_name == "Pendulum-v1":
            return float(2.0 * np.clip(output, -1.0, 1.0))
        return 2 if output > 0.0 else 0


def pretrain_policy(env_name: str, episodes: int = 100, epochs: int = 80) -> tuple[TorchPolicy, dict]:
    torch.manual_seed(POLICY_SEED)
    env = make_env(env_name)
    observations = []
    labels = []
    rng = np.random.default_rng(POLICY_SEED)
    for episode in range(episodes):
        observation, _ = env.reset(seed=POLICY_SEED * 1000 + episode)
        for _ in range(100):
            label = analytic_action(env_name, observation)
            observations.append(observation.copy())
            labels.append(label)
            if env_name == "Pendulum-v1":
                executed = float(np.clip(label + rng.normal(0.0, 0.8), -2.0, 2.0))
                observation, _, _, _, _ = env.step(np.array([executed], dtype=np.float32))
            else:
                executed = (
                    int(rng.integers(0, 3))
                    if rng.random() < 0.30
                    else label
                )
                observation, _, terminated, truncated, _ = env.step(executed)
                if terminated or truncated:
                    observation, _ = env.reset()
    env.close()
    x = np.asarray(observations, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    xs = (x - mean) / scale
    if env_name == "Pendulum-v1":
        y = y / 2.0
        loss_kind = "mse"
    else:
        y = y / 2.0
        loss_kind = "binary"
    network = MLP(x.shape[1], 1)
    network = _train_network(
        network,
        xs,
        y,
        POLICY_SEED,
        epochs,
        0.003,
        1e-4,
        loss_kind,
    )
    prediction = _network_prediction(network, xs)[:, 0]
    if env_name == "Pendulum-v1":
        fit_metric = float(np.mean((prediction - y) ** 2))
        metric_name = "mse_normalized_action"
    else:
        fit_metric = float(np.mean((prediction > 0.0) == y))
        metric_name = "action_accuracy"
    policy = TorchPolicy(env_name, network, mean, scale)
    digest = hashlib.sha256()
    for key, tensor in sorted(network.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().numpy().tobytes())
    return policy, {
        "pretraining_seed": POLICY_SEED,
        "clean_episodes": episodes,
        "epochs": epochs,
        "n_transitions": len(y),
        "metric_name": metric_name,
        "fit_metric": fit_metric,
        "network_sha256": digest.hexdigest(),
    }


def rollout(
    env,
    env_name: str,
    seed: int,
    policy_kind: str,
    policy: TorchPolicy,
    include_outage: bool = True,
) -> dict:
    true_observation, _ = env.reset(seed=seed)
    sensor_rng = np.random.default_rng(seed + 700000)
    behavior_rng = np.random.default_rng(seed + 800000)
    noise_sd, bias_innovation, drift_rate = sensor_parameters(env_name)
    dimension = len(true_observation)
    observations = np.empty((100, dimension), dtype=np.float64)
    true_observations = np.empty((100, dimension), dtype=np.float64)
    actions = np.empty(100, dtype=np.float64)
    rewards = np.empty(100, dtype=np.float64)
    belief = true_observation.copy()
    bias = np.zeros(dimension, dtype=np.float64)
    frozen = None
    regimes = []
    for step in range(100):
        true_observations[step] = true_observation
        regime = sensor_regime(step, include_outage)
        regimes.append(regime)
        noise = sensor_rng.normal(size=dimension) * noise_sd
        if regime == "normal":
            observed = true_observation + noise
            bias = np.zeros(dimension)
        elif regime == "degraded":
            bias = 0.85 * bias + sensor_rng.normal(size=dimension) * bias_innovation
            observed = true_observation + bias + noise
        else:
            if frozen is None:
                frozen = observations[step - 1].copy()
            observed = frozen + (step - 54) * drift_rate + 0.2 * noise
        observations[step] = observed
        belief = 0.65 * belief + 0.35 * observed
        if policy_kind == "target":
            action = policy.action(belief)
        elif env_name == "Pendulum-v1":
            action = float(
                np.clip(
                    0.6 * analytic_action(env_name, belief)
                    + behavior_rng.normal(0.0, 0.7),
                    -2.0,
                    2.0,
                )
            )
        else:
            if behavior_rng.random() < 0.30:
                action = int(behavior_rng.integers(0, 3))
            else:
                action = int(np.clip(round(analytic_action(env_name, belief)), 0, 2))
        actions[step] = action
        if env_name == "Pendulum-v1":
            next_observation, reward, _, _, _ = env.step(
                np.array([action], dtype=np.float32)
            )
        else:
            next_observation, _, _, _, _ = env.step(int(action))
            cos1, sin1, cos2, sin2, _, _ = true_observation
            torque = float(action) - 1.0
            reward = -cos1 - (cos1 * cos2 - sin1 * sin2) - 0.05 * torque**2
        rewards[step] = reward
        true_observation = next_observation
    recovery_actions = actions[75:85]
    if env_name == "Pendulum-v1":
        branch_statistic = float(np.max(np.abs(recovery_actions)))
    else:
        recovery_start = true_observations[75]
        branch_statistic = float(
            max(
                abs(recovery_start[4]) / (4.0 * math.pi),
                abs(recovery_start[5]) / (9.0 * math.pi),
            )
        )
    return {
        "observations": observations,
        "true_observations": true_observations,
        "actions": actions,
        "rewards": rewards,
        "regimes": regimes,
        "y": float(rewards[75:100].mean()),
        "branch_statistic": branch_statistic,
        "seed": int(seed),
        "include_outage": bool(include_outage),
    }


def feature_vector(raw: dict) -> np.ndarray:
    observed = raw["observations"]
    action = raw["actions"].copy()
    if np.isin(action[:75], [0.0, 1.0, 2.0]).all():
        action = action - 1.0
    belief = observed[0].copy()
    for step in range(75):
        belief = 0.65 * belief + 0.35 * observed[step]
    blocks = [
        observed[0],
        observed[34],
        observed[54],
        observed[74],
        belief,
        observed[54] - observed[34],
        observed[74] - observed[54],
        np.std(np.diff(observed[:35], axis=0), axis=0),
        np.std(np.diff(observed[35:55], axis=0), axis=0),
        np.std(np.diff(observed[55:75], axis=0), axis=0),
    ]
    outage_delta = observed[74] - observed[54]
    extra = np.array(
        [
            np.mean(action[65:75]),
            np.std(action[65:75]),
            np.max(np.abs(action[65:75])),
            np.sqrt(np.mean(outage_delta**2)),
        ]
    )
    return np.concatenate(blocks + [extra])


def feature_names(env_name: str) -> list[str]:
    dimension = 3 if env_name == "Pendulum-v1" else 6
    names = []
    for block in (
        "initial_observed",
        "observed_step34",
        "observed_step54",
        "observed_step74",
        "belief_step74",
        "degraded_delta",
        "outage_delta",
        "normal_difference_sd",
        "degraded_difference_sd",
        "outage_difference_sd",
    ):
        names.extend(f"{block}_{index}" for index in range(dimension))
    names.extend(
        [
            "behavior_action_mean_65_74",
            "behavior_action_sd_65_74",
            "behavior_action_max_abs_65_74",
            "outage_rms",
        ]
    )
    return names


def generate_split(
    env_name: str,
    policy: TorchPolicy,
    seeds: tuple[int, ...],
    include_outage: bool,
    label: str,
) -> list[dict]:
    behavior_env = make_env(env_name)
    target_env = make_env(env_name)
    output = []
    for index, seed in enumerate(seeds):
        behavior = rollout(
            behavior_env, env_name, seed, "behavior", policy, include_outage
        )
        target = rollout(
            target_env, env_name, seed, "target", policy, include_outage
        )
        output.append(
            {
                "behavior": behavior,
                "target": target,
                "seed": seed,
                "include_outage": include_outage,
            }
        )
        if (index + 1) % 250 == 0:
            print(
                f"Gym {env_name} {label} {index + 1}/{len(seeds)}",
                flush=True,
            )
    behavior_env.close()
    target_env.close()
    return output


def to_sample(
    raw_episodes: list[dict],
    branch_threshold: float,
    group_location: float,
) -> Sample:
    x = np.vstack([feature_vector(episode["behavior"]) for episode in raw_episodes])
    y = np.array([episode["target"]["y"] for episode in raw_episodes])
    statistic = np.array(
        [episode["target"]["branch_statistic"] for episode in raw_episodes]
    )
    branch = (statistic >= branch_threshold).astype(np.int64)
    outage_rms = x[:, -1]
    dimension = 3 if x.shape[1] == 34 else 6
    angle_index = 2 * dimension + 2
    angle_sign = np.where(x[:, angle_index] >= 0.0, "nonnegative", "negative")
    quality = np.where(outage_rms >= group_location, "high_drift", "low_drift")
    pre_group = np.char.add(np.char.add(quality, "_"), angle_sign)
    regime = np.array(
        ["outage" if episode["include_outage"] else "no_outage" for episode in raw_episodes]
    )
    return Sample(x, y, branch, pre_group, regime)


def generate_environment_data(env_name: str, policy: TorchPolicy) -> dict:
    main_raw = {
        split: generate_split(env_name, policy, seeds, True, split)
        for split, seeds in SPLIT_SEEDS.items()
    }
    train_statistics = np.array(
        [episode["target"]["branch_statistic"] for episode in main_raw["train"]]
    )
    branch_threshold = float(
        np.quantile(train_statistics, BRANCH_DESIGN_QUANTILE)
    )
    train_branch = (train_statistics >= branch_threshold).astype(np.int64)
    train_y = np.array([episode["target"]["y"] for episode in main_raw["train"]])
    train_branch_y_sd = {
        str(branch): float(train_y[train_branch == branch].std(ddof=1))
        for branch in (0, 1)
    }
    if env_name == "Acrobot-v1":
        branch_fraction = float(train_branch.mean())
        if not 0.20 <= branch_fraction <= 0.30:
            raise RuntimeError("Acrobot train branch fraction is outside 20-30%")
        if not train_branch_y_sd["1"] > train_branch_y_sd["0"]:
            raise RuntimeError("Acrobot train branch 1 does not have higher Y variance")
    train_x = np.vstack(
        [feature_vector(episode["behavior"]) for episode in main_raw["train"]]
    )
    group_location = float(np.median(train_x[:, -1]))
    main = {
        split: to_sample(raw, branch_threshold, group_location)
        for split, raw in main_raw.items()
    }
    loro_raw = {
        split: generate_split(env_name, policy, seeds, False, f"LORO-{split}")
        for split, seeds in LORO_SEEDS.items()
    }
    loro = {
        split: to_sample(raw, branch_threshold, group_location)
        for split, raw in loro_raw.items()
    }
    return {
        "main": main,
        "loro": loro,
        "branch_threshold": branch_threshold,
        "branch_design_quantile": BRANCH_DESIGN_QUANTILE,
        "pre_group_location": group_location,
        "branch_statistic": {
            "train_mean": float(train_statistics.mean()),
            "train_sd": float(train_statistics.std(ddof=1)),
            "train_branch1_fraction": float(train_branch.mean()),
            "train_y_sd_by_branch": train_branch_y_sd,
        },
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


def fit_runs(
    train: Sample,
    cal: Sample,
    test: Sample,
    epochs: int,
    include_sensitivity: bool,
    random_seed_base: int,
    allow_branch_fallback: bool = False,
) -> dict:
    runs = []
    random_runs = []
    sensitivity = {str(gate): [] for gate in GATE_BUDGETS}
    calibrations = []
    for seed_index, training_seed in enumerate(TRAINING_SEEDS):
        model = NeuralConformalOPE(
            seed=training_seed,
            epochs=epochs,
            allow_branch_fallback=allow_branch_fallback,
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
                "q_scalar": {str(k): v for k, v in model.q_scalar.items()},
                "q_branch_union": {str(k): v for k, v in model.q_branch.items()},
                "q_branch_gate": {str(k): v for k, v in model.q_branch_gate.items()},
                "tau1": model.tau1,
                "domain_auc": model.domain_auc,
                "branch_model_fallback": {
                    str(k): v for k, v in model.branch_model_fallback.items()
                },
            }
        )
        if include_sensitivity:
            random_prediction = random_gate_prediction(
                model, cal, test, random_seed_base + 2 * seed_index
            )
            random_runs.append(coverage_metrics(random_prediction, test))
            for gate in GATE_BUDGETS:
                if math.isclose(gate, 0.02):
                    sensitivity[str(gate)].append(metrics)
                else:
                    variant = copy.deepcopy(model)
                    variant.alpha_gate = gate
                    variant.alpha_cal = variant.alpha - gate
                    variant.calibrate(cal, test.x)
                    variant_prediction = variant.predict(test.x, test.pre_group)
                    sensitivity[str(gate)].append(
                        coverage_metrics(variant_prediction, test)
                    )
    output = {
        "aggregate": aggregate_seed_metrics(runs),
        "auc_p1_cal_mean": float(
            np.mean([run["diagnostics"]["auc_p1_cal"] for run in runs])
        ),
        "seed_runs": runs,
        "calibrations": calibrations,
    }
    if include_sensitivity:
        output["gate_sensitivity_frozen_predictors"] = {
            gate: aggregate_seed_metrics(seed_runs)
            for gate, seed_runs in sensitivity.items()
        }
        output["random_p1_ablation"] = {
            "aggregate": aggregate_seed_metrics(random_runs),
            "seed_runs": random_runs,
        }
    return output


def sample_counts(sample: Sample) -> dict:
    return {
        "n": len(sample.y),
        "n_branch0": int((sample.branch == 0).sum()),
        "n_branch1": int((sample.branch == 1).sum()),
        "branch1_fraction": float(sample.branch.mean()),
        "y_mean": float(sample.y.mean()),
        "y_sd": float(sample.y.std(ddof=1)),
        "pre_groups": {
            str(group): int((sample.pre_group == group).sum())
            for group in np.unique(sample.pre_group)
        },
    }


def self_test(policies: dict[str, TorchPolicy], datasets: dict) -> dict:
    checks = {}
    for env_name in ENVIRONMENTS:
        env = make_env(env_name)
        first = rollout(env, env_name, 190001, "target", policies[env_name], True)
        second = rollout(env, env_name, 190001, "target", policies[env_name], True)
        env.close()
        deterministic = all(
            np.array_equal(first[key], second[key])
            for key in ("observations", "true_observations", "actions", "rewards")
        )
        baseline = feature_vector(first)
        changed_truth = copy.deepcopy(first)
        changed_truth["true_observations"] += 100000.0
        changed_future = copy.deepcopy(first)
        changed_future["observations"][75:] += 100000.0
        changed_future["actions"][75:] += 100000.0
        changed_future["rewards"][75:] += 100000.0
        names = feature_names(env_name)
        feature_safe = (
            np.array_equal(baseline, feature_vector(changed_truth))
            and np.array_equal(baseline, feature_vector(changed_future))
            and not any(
                forbidden in name
                for name in names
                for forbidden in ("true", "reward", "branch", "future")
            )
        )
        data = datasets[env_name]["main"]
        train = data["train"]
        cal = data["cal"]
        test = data["test"]
        model = NeuralConformalOPE(seed=991, epochs=30)
        model.fit(train).calibrate(cal, test.x)
        before_prediction = model.predict(test.x, test.pre_group)
        before_hash = model_sha256(model)
        before_fingerprint = model.calibration_fingerprint()
        mutated_test = Sample(
            test.x, test.y + 100000.0, test.branch, test.pre_group, test.regime
        )
        after_prediction = model.predict(mutated_test.x, mutated_test.pre_group)
        after_fingerprint = model.calibration_fingerprint()
        calibration_same = all(
            np.array_equal(before_fingerprint[key], after_fingerprint[key])
            if isinstance(before_fingerprint[key], np.ndarray)
            else before_fingerprint[key] == after_fingerprint[key]
            for key in before_fingerprint
        )
        intervals_same = all(
            np.array_equal(
                before_prediction["intervals"][method][side],
                after_prediction["intervals"][method][side],
            )
            for method in METHODS
            for side in (0, 1)
        )
        checks[env_name] = {
            "environment_determinism": {
                "pass": deterministic,
                "seed": 190001,
            },
            "truth_and_future_excluded_from_features": {
                "pass": feature_safe,
                "n_features": len(names),
            },
            "zero_test_y_leakage": {
                "pass": bool(
                    before_hash == model_sha256(model)
                    and calibration_same
                    and intervals_same
                ),
                "model_hash_before": before_hash,
                "model_hash_after": model_sha256(model),
                "calibration_exactly_unchanged": calibration_same,
                "intervals_exactly_unchanged": intervals_same,
            },
        }
    return {
        "kind": "gym_sensor_pomdp_ope_self_test",
        "date": "2026-12-08",
        "all_pass": all(
            check["pass"]
            for environment in checks.values()
            for check in environment.values()
        ),
        "environments": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.time()
    policies = {}
    policy_metadata = {}
    datasets = {}
    for env_name in ENVIRONMENTS:
        policies[env_name], policy_metadata[env_name] = pretrain_policy(env_name)
        datasets[env_name] = generate_environment_data(env_name, policies[env_name])
    self_test_result = self_test(policies, datasets)
    SELF_TEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    SELF_TEST_JSON.write_text(
        json.dumps(json_safe(self_test_result), indent=2, allow_nan=False) + "\n"
    )
    if not self_test_result["all_pass"]:
        raise RuntimeError("Gym self-test failed; main experiment was not run")
    if args.self_test:
        print(json.dumps(json_safe(self_test_result), indent=2, allow_nan=False))
        return
    results = {}
    for env_index, env_name in enumerate(ENVIRONMENTS):
        data = datasets[env_name]
        main = data["main"]
        for split in ("cal", "test"):
            if main[split].branch.sum() < 100:
                raise RuntimeError(
                    f"{env_name} {split} has fewer than 100 branch-1 episodes"
                )
        print(f"Gym {env_name} main neural fits", flush=True)
        main_result = fit_runs(
            main["train"], main["cal"], main["test"], 100, True, 510000 + env_index * 100
        )
        print(f"Gym {env_name} LORO neural fits", flush=True)
        loro_result = fit_runs(
            data["loro"]["train"],
            data["loro"]["cal"],
            main["test"],
            100,
            False,
            520000 + env_index * 100,
            allow_branch_fallback=True,
        )
        results[env_name] = {
            "branch_threshold": data["branch_threshold"],
            "branch_design_quantile": data["branch_design_quantile"],
            "pre_group_location": data["pre_group_location"],
            "branch_statistic": data["branch_statistic"],
            "main": {
                "counts": {
                    split: sample_counts(sample) for split, sample in main.items()
                },
                **main_result,
            },
            "loro_outage": {
                "counts": {
                    "train": sample_counts(data["loro"]["train"]),
                    "cal": sample_counts(data["loro"]["cal"]),
                    "test": sample_counts(main["test"]),
                },
                **loro_result,
            },
        }
    result = {
        "kind": "gym_sensor_pomdp_ope",
        "date": "2026-12-08",
        "metadata": {
            "alpha": 0.10,
            "alpha_gate_main": 0.02,
            "gate_budgets": list(GATE_BUDGETS),
            "split_seeds": {
                key: [min(value), max(value)] for key, value in SPLIT_SEEDS.items()
            },
            "loro_seeds": {
                key: [min(value), max(value)] for key, value in LORO_SEEDS.items()
            },
            "training_seeds": list(TRAINING_SEEDS),
            "policy_seed": POLICY_SEED,
            "epochs": 100,
            "horizon": 100,
            "sensor_protocol": {
                "normal": "steps 0-34 and 75-99; additive Gaussian noise",
                "degraded": "steps 35-54; AR(1) bias with phi=0.85 plus Gaussian noise",
                "outage": "steps 55-74; step-54 observed value frozen with slow additive drift",
                "loro": "outage is replaced by normal observations in independent LORO train/cal episodes only; test remains the fixed outage test set",
            },
            "branch_protocol": {
                "Pendulum-v1": "maximum absolute target torque in steps 75-84; threshold is the 75th percentile of train statistics",
                "Acrobot-v1": "maximum normalized absolute joint angular velocity at recovery onset (step 75), with joint limits 4*pi and 9*pi; threshold is the 75th percentile of train statistics",
            },
            "outcome_protocol": "Paired same-seed behavior and target rollouts. Features use behavior observations/actions through step 74 only. Y is mean target return in steps 75-99. Acrobot uses the bounded smooth reward -cos(theta1)-cos(theta1+theta2)-0.05*u^2 with u in {-1,0,+1}.",
            "gate_sensitivity_protocol": "Freeze default training predictors and change calibration budgets only; no test-based selection.",
            "loro_missing_branch_protocol": "Only LORO permits an explicit fallback to the marginal CQR predictor when a training branch has fewer than 8 episodes. Missing calibration branches retain the conformal +infinity quantile; fallbacks and infinite widths are reported, not imputed.",
            "feature_names": {
                env_name: feature_names(env_name) for env_name in ENVIRONMENTS
            },
            "policies": policy_metadata,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "code_sha256": sha256(Path(__file__)),
            "core_sha256": sha256(ROOT / "code" / "neural_conformal_ope.py"),
        },
        "methods": list(METHODS),
        "self_test": self_test_result,
        "environments": results,
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
