from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn


METHODS = (
    "Marginal-NCQR",
    "Pre-Mondrian-NCQR",
    "CovShift-WCP",
    "Scalar-Branch-Union",
    "BS-NCQR-Union",
    "CG-BAN-COPE",
)
ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Sample:
    x: np.ndarray
    y: np.ndarray
    branch: np.ndarray
    pre_group: np.ndarray | None = None
    regime: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64).reshape(-1)
        self.branch = np.asarray(self.branch, dtype=np.int64).reshape(-1)
        n = len(self.y)
        if self.x.shape[0] != n or self.branch.shape[0] != n:
            raise ValueError("sample arrays have inconsistent lengths")
        if not np.isin(self.branch, [0, 1]).all():
            raise ValueError("branch labels must be binary")
        if self.pre_group is None:
            self.pre_group = np.repeat("all", n).astype(str)
        else:
            self.pre_group = np.asarray(self.pre_group).astype(str).reshape(-1)
        if self.regime is not None:
            self.regime = np.asarray(self.regime).astype(str).reshape(-1)

    def subset(self, mask: np.ndarray) -> "Sample":
        return Sample(
            self.x[mask],
            self.y[mask],
            self.branch[mask],
            self.pre_group[mask],
            self.regime[mask] if self.regime is not None else None,
        )


class MLP(nn.Module):
    def __init__(self, n_features: int, n_outputs: int, hidden: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def weighted_conformal_quantile(
    scores: np.ndarray, weights: np.ndarray, test_weight: float, alpha: float
) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(scores)
    sorted_weights = weights[order]
    denominator = float(sorted_weights.sum() + test_weight)
    if denominator <= 0.0:
        return math.inf
    cumulative = np.cumsum(sorted_weights) / denominator
    k = int(np.searchsorted(cumulative, 1.0 - alpha, side="left"))
    if k >= len(scores):
        return math.inf
    return float(scores[order[k]])


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return "NaN"
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def wilson_interval(n_success: int, n_total: int, z: float = 1.959963984540054) -> list[float]:
    if n_total <= 0:
        return [math.nan, math.nan]
    p = n_success / n_total
    denominator = 1.0 + z * z / n_total
    center = (p + z * z / (2.0 * n_total)) / denominator
    radius = z * math.sqrt(
        p * (1.0 - p) / n_total + z * z / (4.0 * n_total * n_total)
    ) / denominator
    return [float(max(0.0, center - radius)), float(min(1.0, center + radius))]


def _pinball_loss(prediction: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor):
    error = target[:, None] - prediction
    return torch.maximum(quantiles * error, (quantiles - 1.0) * error).mean()


def _train_network(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    loss_kind: str,
    quantiles: tuple[float, float] | None = None,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    q = (
        torch.as_tensor(quantiles, dtype=torch.float32)
        if quantiles is not None
        else None
    )
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        output = model(xt)
        if loss_kind == "quantile":
            loss = _pinball_loss(output, yt, q)
        elif loss_kind == "binary":
            loss = nn.functional.binary_cross_entropy_with_logits(output[:, 0], yt)
        else:
            loss = nn.functional.mse_loss(output[:, 0], yt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    model.eval()
    return model


def _network_prediction(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        output = model(torch.as_tensor(x, dtype=torch.float32)).numpy()
    return np.asarray(output, dtype=np.float64)


def model_sha256(model: "NeuralConformalOPE") -> str:
    digest = hashlib.sha256()
    for name, network in sorted(model.networks.items()):
        for key, tensor in sorted(network.state_dict().items()):
            digest.update(f"{name}:{key}:".encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class NeuralConformalOPE:
    def __init__(
        self,
        alpha: float = 0.10,
        alpha_gate: float = 0.02,
        seed: int = 0,
        epochs: int = 100,
        learning_rate: float = 0.003,
        weight_decay: float = 1e-4,
        allow_branch_fallback: bool = False,
    ):
        if not 0.0 < alpha_gate < alpha < 1.0:
            raise ValueError("require 0 < alpha_gate < alpha < 1")
        self.alpha = float(alpha)
        self.alpha_gate = float(alpha_gate)
        self.alpha_cal = self.alpha - self.alpha_gate
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.allow_branch_fallback = bool(allow_branch_fallback)
        self.branch_model_fallback: dict[int, bool] = {0: False, 1: False}
        self.networks: dict[str, nn.Module] = {}
        self.fitted = False
        self.calibrated = False

    def _scaled_x(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_scale

    def _fit_one(
        self,
        name: str,
        x: np.ndarray,
        y: np.ndarray,
        loss_kind: str,
        n_outputs: int = 1,
        quantiles: tuple[float, float] | None = None,
        seed_offset: int = 0,
    ) -> None:
        torch.manual_seed(self.seed + seed_offset)
        network = MLP(self.x_mean.size, n_outputs)
        self.networks[name] = _train_network(
            network,
            x,
            y,
            self.seed + seed_offset,
            self.epochs,
            self.learning_rate,
            self.weight_decay,
            loss_kind,
            quantiles,
        )

    def fit(self, train: Sample) -> "NeuralConformalOPE":
        self.x_mean = train.x.mean(axis=0)
        self.x_scale = train.x.std(axis=0, ddof=0)
        self.x_scale[self.x_scale < 1e-8] = 1.0
        self.y_mean = float(train.y.mean())
        self.y_scale = float(train.y.std(ddof=0))
        if self.y_scale < 1e-10:
            self.y_scale = 1.0
        x = self._scaled_x(train.x)
        y = (train.y - self.y_mean) / self.y_scale
        self._fit_one("point", x, y, "mse", seed_offset=11)
        point = _network_prediction(self.networks["point"], x)[:, 0]
        log_residual = np.log(np.abs(y - point) + 1e-3)
        self._fit_one("residual_scale", x, log_residual, "mse", seed_offset=17)
        quantiles = (self.alpha / 2.0, 1.0 - self.alpha / 2.0)
        self._fit_one(
            "marginal_cqr", x, y, "quantile", 2, quantiles, seed_offset=23
        )
        for branch, offset in ((0, 31), (1, 37)):
            mask = train.branch == branch
            if mask.sum() < 8:
                if not self.allow_branch_fallback:
                    raise ValueError(
                        f"insufficient training examples for branch {branch}"
                    )
                self.networks[f"branch{branch}_cqr"] = copy.deepcopy(
                    self.networks["marginal_cqr"]
                )
                self.branch_model_fallback[branch] = True
                continue
            branch_quantiles = (
                quantiles
                if branch == 0
                else (self.alpha_cal / 2.0, 1.0 - self.alpha_cal / 2.0)
            )
            self._fit_one(
                f"branch{branch}_cqr",
                x[mask],
                y[mask],
                "quantile",
                2,
                branch_quantiles,
                seed_offset=offset,
            )
        self._fit_one(
            "branch_classifier",
            x,
            train.branch.astype(np.float64),
            "binary",
            seed_offset=43,
        )
        self.fitted = True
        return self

    def _point_raw(self, x: np.ndarray) -> np.ndarray:
        return self.y_mean + self.y_scale * _network_prediction(
            self.networks["point"], self._scaled_x(x)
        )[:, 0]

    def _cqr_raw(self, name: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prediction = _network_prediction(
            self.networks[name], self._scaled_x(x)
        )
        prediction = self.y_mean + self.y_scale * prediction
        return np.minimum(prediction[:, 0], prediction[:, 1]), np.maximum(
            prediction[:, 0], prediction[:, 1]
        )

    def _p1(self, x: np.ndarray) -> np.ndarray:
        logits = _network_prediction(
            self.networks["branch_classifier"], self._scaled_x(x)
        )[:, 0]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    @staticmethod
    def _scores(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        return np.maximum(lower - y, y - upper)

    def calibrate(self, cal: Sample, test_x: np.ndarray) -> "NeuralConformalOPE":
        if not self.fitted:
            raise RuntimeError("fit must precede calibrate")
        self.cal_marginal = self._cqr_raw("marginal_cqr", cal.x)
        self.cal_scores_marginal = self._scores(cal.y, *self.cal_marginal)
        self.q_marginal = conformal_quantile(self.cal_scores_marginal, self.alpha)
        self.q_pre: dict[str, float] = {}
        for group in np.unique(cal.pre_group):
            mask = cal.pre_group == group
            self.q_pre[str(group)] = conformal_quantile(
                self.cal_scores_marginal[mask], self.alpha
            )
        self.cal_point = self._point_raw(cal.x)
        residual = np.abs(cal.y - self.cal_point)
        self.q_scalar: dict[int, float] = {}
        self.q_branch: dict[int, float] = {}
        self.q_branch_gate: dict[int, float] = {}
        self.cal_branch_intervals: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for branch in (0, 1):
            mask = cal.branch == branch
            self.q_scalar[branch] = conformal_quantile(residual[mask], self.alpha)
            self.cal_branch_intervals[branch] = self._cqr_raw(
                f"branch{branch}_cqr", cal.x
            )
            scores = self._scores(cal.y, *self.cal_branch_intervals[branch])
            self.q_branch[branch] = conformal_quantile(scores[mask], self.alpha)
            gate_budget = self.alpha if branch == 0 else self.alpha_cal
            self.q_branch_gate[branch] = conformal_quantile(
                scores[mask], gate_budget
            )
        self.cal_p1 = self._p1(cal.x)
        gate_scores = -self.cal_p1[cal.branch == 1]
        self.tau1 = -conformal_quantile(gate_scores, self.alpha_gate)
        self.n_cal_branch = {
            str(branch): int((cal.branch == branch).sum()) for branch in (0, 1)
        }

        test_x = np.asarray(test_x, dtype=np.float64)
        domain_x = np.vstack([self._scaled_x(cal.x), self._scaled_x(test_x)])
        domain_y = np.r_[np.zeros(len(cal.y)), np.zeros(len(test_x)) + 1.0]
        self.domain_classifier = LogisticRegression(
            C=1.0, max_iter=300, solver="lbfgs", random_state=self.seed + 59
        )
        self.domain_classifier.fit(domain_x, domain_y)
        domain_cal = self.domain_classifier.predict_proba(domain_x[: len(cal.y)])[:, 1]
        odds = domain_cal / np.maximum(1.0 - domain_cal, 1e-12)
        self.cal_density_weights = np.clip(
            odds * len(cal.y) / max(len(test_x), 1), 1e-8, 1e8
        )
        self.domain_auc = float(roc_auc_score(domain_y, self.domain_classifier.predict_proba(domain_x)[:, 1]))
        self.calibrated = True
        return self

    def _branch_interval(
        self, branch: int, x: np.ndarray, q: float
    ) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = self._cqr_raw(f"branch{branch}_cqr", x)
        return lower - q, upper + q

    def predict(
        self,
        x: np.ndarray,
        pre_group: np.ndarray | None = None,
        random_p1: np.ndarray | None = None,
    ) -> dict:
        if not self.calibrated:
            raise RuntimeError("calibrate must precede predict")
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        if pre_group is None:
            pre_group = np.repeat("all", n).astype(str)
        else:
            pre_group = np.asarray(pre_group).astype(str)
        marginal_lower, marginal_upper = self._cqr_raw("marginal_cqr", x)
        intervals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        intervals["Marginal-NCQR"] = (
            marginal_lower - self.q_marginal,
            marginal_upper + self.q_marginal,
        )
        q_pre = np.array(
            [self.q_pre.get(str(group), self.q_marginal) for group in pre_group]
        )
        intervals["Pre-Mondrian-NCQR"] = (
            marginal_lower - q_pre,
            marginal_upper + q_pre,
        )
        domain_probability = self.domain_classifier.predict_proba(self._scaled_x(x))[:, 1]
        test_weights = np.clip(
            domain_probability / np.maximum(1.0 - domain_probability, 1e-12),
            1e-8,
            1e8,
        )
        q_weighted = np.array(
            [
                weighted_conformal_quantile(
                    self.cal_scores_marginal,
                    self.cal_density_weights,
                    float(weight),
                    self.alpha,
                )
                for weight in test_weights
            ]
        )
        intervals["CovShift-WCP"] = (
            marginal_lower - q_weighted,
            marginal_upper + q_weighted,
        )
        point = self._point_raw(x)
        q_scalar = max(self.q_scalar.values())
        intervals["Scalar-Branch-Union"] = (point - q_scalar, point + q_scalar)
        branch0 = self._branch_interval(0, x, self.q_branch[0])
        branch1_union = self._branch_interval(1, x, self.q_branch[1])
        intervals["BS-NCQR-Union"] = (
            np.minimum(branch0[0], branch1_union[0]),
            np.maximum(branch0[1], branch1_union[1]),
        )
        branch1_gate = self._branch_interval(1, x, self.q_branch_gate[1])
        p1 = self._p1(x) if random_p1 is None else np.asarray(random_p1, dtype=np.float64)
        if p1.shape != (n,):
            raise ValueError("random_p1 has incorrect shape")
        gate = p1 >= self.tau1
        lower = np.where(
            gate,
            np.minimum(branch0[0], branch1_gate[0]),
            branch0[0],
        )
        upper = np.where(
            gate,
            np.maximum(branch0[1], branch1_gate[1]),
            branch0[1],
        )
        intervals["CG-BAN-COPE"] = (lower, upper)
        return {
            "intervals": intervals,
            "p1": p1,
            "gate": gate,
            "tau1": float(self.tau1),
            "pre_fallback": np.array(
                [str(group) not in self.q_pre for group in pre_group], dtype=bool
            ),
            "test_density_weight": test_weights,
            "q_weighted": q_weighted,
        }

    def calibration_fingerprint(self) -> dict:
        return {
            "q_marginal": self.q_marginal,
            "q_pre": copy.deepcopy(self.q_pre),
            "q_scalar": copy.deepcopy(self.q_scalar),
            "q_branch": copy.deepcopy(self.q_branch),
            "q_branch_gate": copy.deepcopy(self.q_branch_gate),
            "tau1": self.tau1,
            "weights": self.cal_density_weights.copy(),
        }


def coverage_metrics(
    prediction: dict,
    test: Sample,
) -> dict:
    output: dict[str, dict] = {}
    widths_by_method = {
        method: np.asarray(prediction["intervals"][method][1])
        - np.asarray(prediction["intervals"][method][0])
        for method in METHODS
    }
    for method in METHODS:
        lower, upper = prediction["intervals"][method]
        covered = (test.y >= lower) & (test.y <= upper)
        width = widths_by_method[method]
        entry: dict = {
            "n_test": int(len(test.y)),
            "coverage": float(covered.mean()),
            "coverage_wilson_ci95": wilson_interval(int(covered.sum()), len(covered)),
            "mean_width": float(np.mean(width)),
            "median_width": float(np.median(width)),
            "n_infinite_width": int((~np.isfinite(width)).sum()),
            "branches": {},
        }
        for branch in (0, 1):
            mask = test.branch == branch
            n = int(mask.sum())
            if n == 0:
                continue
            entry["branches"][str(branch)] = {
                "n": n,
                "coverage": float(covered[mask].mean()),
                "coverage_wilson_ci95": wilson_interval(
                    int(covered[mask].sum()), n
                ),
                "mean_width": float(width[mask].mean()),
                "median_width": float(np.median(width[mask])),
            }
        entry["width_ratio_vs_marginal"] = float(
            np.mean(width) / np.mean(widths_by_method["Marginal-NCQR"])
        )
        entry["width_ratio_vs_scalar"] = float(
            np.mean(width) / np.mean(widths_by_method["Scalar-Branch-Union"])
        )
        output[method] = entry
    auc = float(roc_auc_score(test.branch, prediction["p1"]))
    gate = prediction["gate"]
    diagnostics = {
        "auc_p1_test": auc,
        "gate_open_rate": float(gate.mean()),
        "gate_open_rate_by_branch": {
            str(branch): float(gate[test.branch == branch].mean())
            for branch in (0, 1)
            if (test.branch == branch).any()
        },
        "tau1": float(prediction["tau1"]),
        "pre_fallback_rate": float(prediction["pre_fallback"].mean()),
        "density_weight_ess": float(
            prediction["test_density_weight"].sum() ** 2
            / np.square(prediction["test_density_weight"]).sum()
        ),
    }
    return {"methods": output, "diagnostics": diagnostics}


def aggregate_seed_metrics(runs: list[dict]) -> dict:
    if not runs:
        raise ValueError("at least one seed run is required")
    methods: dict[str, dict] = {}
    for method in METHODS:
        entries = [run["methods"][method] for run in runs]
        mean_width = float(np.mean([entry["mean_width"] for entry in entries]))
        marginal_width = float(
            np.mean([run["methods"]["Marginal-NCQR"]["mean_width"] for run in runs])
        )
        scalar_width = float(
            np.mean([run["methods"]["Scalar-Branch-Union"]["mean_width"] for run in runs])
        )
        aggregate: dict = {
            "n_training_seeds": len(runs),
            "coverage_mean": float(np.mean([entry["coverage"] for entry in entries])),
            "coverage_sd_across_seeds": float(
                np.std([entry["coverage"] for entry in entries], ddof=1)
            ) if len(entries) > 1 else 0.0,
            "mean_width": mean_width,
            "width_sd_across_seeds": float(
                np.std([entry["mean_width"] for entry in entries], ddof=1)
            ) if len(entries) > 1 and all(
                math.isfinite(entry["mean_width"]) for entry in entries
            ) else None,
            "n_infinite_width_total": int(
                sum(entry["n_infinite_width"] for entry in entries)
            ),
            "n_seed_runs_with_infinite_width": int(
                sum(entry["n_infinite_width"] > 0 for entry in entries)
            ),
            "width_ratio_vs_marginal": mean_width / marginal_width,
            "width_ratio_vs_scalar": mean_width / scalar_width,
            "branches": {},
        }
        for branch in ("0", "1"):
            branch_entries = [entry["branches"][branch] for entry in entries]
            successes = sum(
                int(round(item["coverage"] * item["n"])) for item in branch_entries
            )
            total = sum(item["n"] for item in branch_entries)
            aggregate["branches"][branch] = {
                "n_test_per_seed": branch_entries[0]["n"],
                "coverage_mean": float(
                    np.mean([item["coverage"] for item in branch_entries])
                ),
                "coverage_sd_across_seeds": float(
                    np.std([item["coverage"] for item in branch_entries], ddof=1)
                ) if len(entries) > 1 else 0.0,
                "coverage_wilson_ci95_repeated_fit_descriptive": wilson_interval(
                    successes, total
                ),
                "mean_width": float(
                    np.mean([item["mean_width"] for item in branch_entries])
                ),
            }
        aggregate["coverage_wilson_ci95_repeated_fit_descriptive"] = wilson_interval(
            sum(int(round(entry["coverage"] * entry["n_test"])) for entry in entries),
            sum(entry["n_test"] for entry in entries),
        )
        methods[method] = aggregate
    diagnostics = {
        key: float(np.mean([run["diagnostics"][key] for run in runs]))
        for key in ("auc_p1_test", "gate_open_rate", "tau1", "pre_fallback_rate")
    }
    diagnostics["gate_open_rate_by_branch"] = {
        branch: float(
            np.mean(
                [run["diagnostics"]["gate_open_rate_by_branch"][branch] for run in runs]
            )
        )
        for branch in ("0", "1")
    }
    return {
        "methods": methods,
        "diagnostics": diagnostics,
        "wilson_note": "Repeated-fit Wilson intervals pool five model fits on the same test outcomes; they are descriptive and are not independent-replication confidence intervals.",
    }


def _synthetic_sample(rng: np.random.Generator, n: int) -> Sample:
    x = rng.normal(size=(n, 6))
    logit = 1.75 * x[:, 0] - 1.45 * x[:, 1] + 0.35 * x[:, 2] - 2.15
    probability = 1.0 / (1.0 + np.exp(-logit))
    branch = rng.binomial(1, probability)
    mean = 0.55 * x[:, 0] + 0.35 * np.sin(x[:, 1]) + 0.65 * branch * x[:, 2]
    noise_sd = 0.35 * (1.0 + branch)
    y = mean + noise_sd * rng.normal(size=n)
    pre_group = np.where(x[:, 3] > 0.0, "positive", "nonpositive")
    return Sample(x, y, branch, pre_group)


def self_test(n_repeats: int = 200, epochs: int = 45) -> dict:
    started = time.time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records: list[dict] = []
    leakage = None
    for repetition in range(n_repeats):
        rng = np.random.default_rng(910000 + repetition)
        train = _synthetic_sample(rng, 360)
        cal = _synthetic_sample(rng, 300)
        test = _synthetic_sample(rng, 400)
        model = NeuralConformalOPE(seed=12000 + repetition, epochs=epochs)
        model.fit(train).calibrate(cal, test.x)
        prediction = model.predict(test.x, test.pre_group)
        metrics = coverage_metrics(prediction, test)
        random_cal = np.random.default_rng(920000 + repetition).random(len(cal.y))
        random_test = np.random.default_rng(930000 + repetition).random(len(test.y))
        random_model = copy.deepcopy(model)
        random_model.cal_p1 = random_cal
        random_model.tau1 = -conformal_quantile(
            -random_cal[cal.branch == 1], random_model.alpha_gate
        )
        random_prediction = random_model.predict(
            test.x, test.pre_group, random_p1=random_test
        )
        random_metrics = coverage_metrics(random_prediction, test)
        record = {
            "auc": metrics["diagnostics"]["auc_p1_test"],
            "random_auc": random_metrics["diagnostics"]["auc_p1_test"],
            "random_gate_rate": random_metrics["diagnostics"]["gate_open_rate"],
            "coverage": {},
            "random_b1_coverage": random_metrics["methods"]["CG-BAN-COPE"][
                "branches"
            ]["1"]["coverage"],
            "width": {},
        }
        for method in ("Scalar-Branch-Union", "BS-NCQR-Union", "CG-BAN-COPE"):
            record["coverage"][method] = {
                branch: metrics["methods"][method]["branches"][branch]["coverage"]
                for branch in ("0", "1")
            }
            record["width"][method] = metrics["methods"][method]["mean_width"]
        records.append(record)
        if repetition == n_repeats - 1:
            before_hash = model_sha256(model)
            before_calibration = model.calibration_fingerprint()
            before_intervals = copy.deepcopy(prediction["intervals"])
            mutated = Sample(test.x, test.y + 100000.0, 1 - test.branch, test.pre_group)
            mutated_model = NeuralConformalOPE(seed=12000 + repetition, epochs=epochs)
            mutated_model.fit(train).calibrate(cal, mutated.x)
            after_prediction = mutated_model.predict(mutated.x, mutated.pre_group)
            after_hash = model_sha256(mutated_model)
            after_calibration = mutated_model.calibration_fingerprint()
            same_calibration = (
                before_calibration["q_marginal"] == after_calibration["q_marginal"]
                and before_calibration["q_pre"] == after_calibration["q_pre"]
                and before_calibration["q_scalar"] == after_calibration["q_scalar"]
                and before_calibration["q_branch"] == after_calibration["q_branch"]
                and before_calibration["q_branch_gate"] == after_calibration["q_branch_gate"]
                and before_calibration["tau1"] == after_calibration["tau1"]
                and np.array_equal(
                    before_calibration["weights"], after_calibration["weights"]
                )
            )
            same_intervals = all(
                np.array_equal(before_intervals[name][side], after_prediction["intervals"][name][side])
                for name in METHODS
                for side in (0, 1)
            )
            leakage = {
                "protocol": "end_to_end_fit_calibrate_predict_after_test_y_and_branch_mutation",
                "mutated_test_y": float(mutated.y[0]),
                "mutated_test_branch": int(mutated.branch[0]),
                "model_hash_before": before_hash,
                "model_hash_after": after_hash,
                "weights_byte_identical": before_hash == after_hash,
                "calibration_exactly_unchanged": same_calibration,
                "intervals_exactly_unchanged": same_intervals,
            }
        if (repetition + 1) % 25 == 0:
            print(f"self-test {repetition + 1}/{n_repeats}", flush=True)

    coverage_mean = {
        method: {
            branch: float(
                np.mean([r["coverage"][method][branch] for r in records])
            )
            for branch in ("0", "1")
        }
        for method in ("Scalar-Branch-Union", "BS-NCQR-Union", "CG-BAN-COPE")
    }
    width_ratio = {}
    for reference in ("Scalar-Branch-Union", "BS-NCQR-Union"):
        ratios = np.array(
            [r["width"]["CG-BAN-COPE"] / r["width"][reference] for r in records]
        )
        width_ratio[reference] = {
            "mean": float(ratios.mean()),
            "mc_se": float(ratios.std(ddof=1) / math.sqrt(len(ratios))),
            "ci95_upper": float(ratios.mean() + 1.96 * ratios.std(ddof=1) / math.sqrt(len(ratios))),
        }
    mean_auc = float(np.mean([r["auc"] for r in records]))
    random_b1 = float(np.mean([r["random_b1_coverage"] for r in records]))
    checks = {
        "finite_sample_coverage": {
            "pass": all(
                value >= 0.90
                for method in ("BS-NCQR-Union", "CG-BAN-COPE")
                for value in coverage_mean[method].values()
            ),
            "coverage_mean": coverage_mean,
        },
        "random_p1_graceful_degradation": {
            "pass": random_b1 >= 0.90,
            "cg_b1_coverage_mean": random_b1,
            "random_auc_mean": float(np.mean([r["random_auc"] for r in records])),
            "random_gate_rate_mean": float(
                np.mean([r["random_gate_rate"] for r in records])
            ),
        },
        "informative_p1_width_reduction": {
            "pass": bool(
                mean_auc >= 0.75
                and coverage_mean["CG-BAN-COPE"]["0"] >= 0.90
                and coverage_mean["CG-BAN-COPE"]["1"] >= 0.90
                and all(item["ci95_upper"] < 1.0 for item in width_ratio.values())
            ),
            "auc_mean": mean_auc,
            "cg_width_ratio": width_ratio,
        },
        "test_y_leakage_negative_control": {
            "pass": bool(
                leakage["weights_byte_identical"]
                and leakage["calibration_exactly_unchanged"]
                and leakage["intervals_exactly_unchanged"]
            ),
            **leakage,
        },
    }
    return {
        "kind": "neural_conformal_ope_self_test",
        "date": "2026-12-09",
        "config": {
            "architecture": {
                "hidden_layers": 2,
                "hidden_width": 64,
                "normalization": "LayerNorm",
                "activation": "ReLU",
                "optimizer": "AdamW",
                "learning_rate": 0.003,
                "weight_decay": 0.0001,
                "batch": "full",
                "gradient_norm_clipping": 5.0,
            },
            "n_repeats": n_repeats,
            "train_n": 360,
            "cal_n": 300,
            "test_n": 400,
            "epochs": epochs,
            "alpha": 0.10,
            "alpha_gate": 0.02,
            "seed_ranges": {
                "data": "910000..910000+n_repeats-1",
                "training": "12000..12000+n_repeats-1",
                "random_p1_cal": "920000..920000+n_repeats-1",
                "random_p1_test": "930000..930000+n_repeats-1",
            },
        },
        "all_pass": all(item["pass"] for item in checks.values()),
        "checks": checks,
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "neural_conformal_ope_self_test.json")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("only --self-test is available in this module")
    result = self_test(args.repeats, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    print(json.dumps(json_safe(result), indent=2, allow_nan=False))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
