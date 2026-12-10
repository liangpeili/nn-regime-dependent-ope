# Regime-Dependent Off-Policy Evaluation: Identifiability, Coverage Boundaries, and Conformal-Gated Neural Calibration

> **Neural Networks draft status**: v1.4 candidate (2026-12-10). **当前为候选版，未完成独立复核，不得视为合格/可提交/submission-ready。** Author-side remediation of the v1.3 OpenCode independent review (`drafts/review-2026-12-09-nn-v13-opencode-scope{12,3a1,3a2,3b1,3b2,3c1,3c2}-report.md`) plus user-approved title and abstract alignment to the Route A neural conformal calibration scope: supplement typography and panel-heading spacing, figure marker clearances, appendix cross-reference and remark numbering, bibliography duplication, provenance labels, and build gates. Historical TNNLS and SCIS sources/PDFs are untouched. This author-side revision does not produce a PASS.

---

## Abstract

Off-policy evaluation (OPE) with neural predictors depends on the measurement channel linking latent states to logged observations. Regime-dependent changes can invalidate identification and conformal calibration regardless of predictor flexibility. We formulate a partially observed Markov decision process (POMDP) with regime-indexed observation kernels and derive its identification and coverage boundaries. We identify policy value under explicit observation-kernel and dynamics assumptions and prove within-class non-identification for non-Markov freeze rewards without cross-event variation. Branch-blind marginal coverage does not identify post-decision branch coverage; we derive fixed-rule and restricted-class minimax bounds. With calibration-side labels, within-branch exchangeability restores finite-sample branch coverage at a width cost. We introduce Conformal-Gated Branch-Aware Neural Conformal OPE (`CG-BAN-COPE`), pairing branch-specific neural conformalized quantile regression with a calibration-side conformal gate over a pre-decision branch classifier. Under this exchangeability, we prove finite-sample coverage of at least $1-\alpha$ on both branches regardless of classifier accuracy or calibration, degrading gracefully to a conservative branch-union without pre-decision predictability. Experiments span a tokenized-equity automated market maker, a linear-Gaussian sensor-POMDP, nonlinear Gymnasium benchmarks, and a six-level predictability sweep. At nominal 0.90 on `Pendulum-v1` (test area under the receiver operating characteristic curve 0.959), `CG-BAN-COPE` attains five-seed mean coverage 0.904 (target branch) and 0.888 (non-target branch), reducing width by 55.3% versus scalar and 61.1% versus ungated neural unions. Low predictability or missing-regime shift instead enforces conservative unions or finite-interval failure. Our audit and real-path case support a transferable rule: identify the observation channel, calibrate within branch and regime, and report gate selectivity with branch coverage and width.

**Keywords:** off-policy evaluation, conformal prediction, partial observability, regime switching, identifiability

---

## 1 Introduction

Off-policy evaluation (OPE) lets a sequential learning system assess a target policy when online trials are costly or unavailable. Modern offline evaluation and uncertainty-quantification pipelines pair learned or neural reward and value predictors with distribution-free calibration wrappers such as split conformal prediction or conformalized quantile regression (CQR). Their reliability depends not only on the logging and evaluation distributions, but also on the measurement channel connecting the latent state to the observed state. When that channel changes across operating regimes, the same latent state generates observations with different conditional laws. This is distinct from covariate, label, or transition-kernel shift: the observation map itself changes even when the latent dynamics remain fixed. Because the resulting limitations are information-theoretic rather than architectural, they persist regardless of how expressive the underlying predictor or neural function approximator is. Reliable evaluation therefore requires joint reasoning about partial observability, calibration support, and the information available at decision time.

Figure~1 summarizes the setting and our boundary map. A regime-dependent observation kernel $h_r$ links the latent trajectory to the logged trajectory. The evaluator must determine which objects are identified from these logs, when calibration can recover coverage, how pre-decision predictability governs interval efficiency, and which targets require information beyond the pre-decision log.

[Figure 0 about here: `paper/figures/nn/fig0-observation-boundary.pdf`. Caption: Regime-dependent observation and the resulting identification and coverage boundary map. The evaluator reads the logged observations through the observation model, separating recoverable calibration from missing information.]

A sensor that is accurate during normal operation, biased in a degraded mode, and frozen during an outage provides one example. Tokenized-equity automated market makers (AMMs) provide another: in our testbed, the reference market closes at night, on weekends, and on holidays while the pool remains open, so the observed pool price can be noisy during open hours, persistently biased during extended hours, stale during a freeze, and fixed during a halt. A policy evaluated on logged pool prices is therefore evaluated through a moving observation map. The AMM environment serves as a controlled testbed rather than the source of the methodological claim.

Two standard assumptions fail together. Calibration rows from different regimes are not exchangeable, and treating the observed price as the latent state misspecifies the model. The reward compounds the problem when it contains an unobserved path functional: importance-sampling and doubly robust (IPS/DR) estimators can reweight observed rewards but cannot reconstruct that term. Accordingly, we pursue a partially observed Markov decision process (POMDP), model-based evaluation route (see Section~3.4 for bridge and proxy alternatives).

Four lines of work frame this distinction: POMDP OPE (Shi et al., 2022; Uehara et al., 2023; Zhang and Jiang, 2024, 2025; Luo et al., 2026), non-exchangeable and weighted conformal analysis (Tibshirani et al., 2019; Barber et al., 2023), pre-decision Mondrian calibration (Vovk et al., 2005; Lei et al., 2018), and conditional or selection-conditional coverage (Barber et al., 2021; Jin and Ren, 2024; Lakkaraju et al., 2017). Within these four lines of work, our setting combines three features rarely treated jointly: a regime-varying measurement kernel, an unobserved path-functional reward, and a branch label revealed only after the interval-forming decision.

We ask three questions. **Q1**: what is identifiable from logged observations under a regime-dependent observation model? **Q2**: when do standard OPE and conformal intervals fail, when does calibration recover coverage, and when can neural conformal gating reduce the width cost of recovery? **Q3**: which coverage targets and policy values remain information-theoretically impossible or unidentifiable, even with unlimited data and a correctly specified model class?

We make three contributions.

1. **Post-decision coverage limits and conformal-gated neural recovery.** Theorem~3 proves that marginal coverage does not identify post-decision branch-conditional coverage for branch-blind, nondegenerate score rules, characterizes a sharp lower bound for any fixed branch-blind score rule, and gives the exact minimax value within a restricted class. Proposition~2 shows that under within-branch exchangeability, calibration-side branch labels restore finite-sample branch coverage at a width price. To mitigate that width price without losing distribution-free validity, we propose Conformal-Gated Branch-Aware Neural Conformal OPE (`CG-BAN-COPE`; Algorithm~1), combining branch-specific neural CQR predictors with a calibration-side conformal gate over a pre-decision branch classifier. Proposition~3 proves finite-sample coverage of at least $1-\alpha$ on both branches regardless of classifier calibration or accuracy and graceful degradation to an $\alpha_{\mathrm{cal}}$-conservative full branch-union under uninformative classifiers, while Appendix~A.7 characterizes the lower-tail separation condition governing selective width reduction on $B=0$. Theorem~2 supplies the supporting drift-aware marginal bound as a sup-cumulative distribution function (sup-CDF) specialization of Barber et al. (2023).
2. **Observation-channel identification and its limits.** We formalize regime-dependent observation as a POMDP with an unobserved path-functional reward. Theorem~1 identifies the observation kernels, short-range dynamics, belief, and value $V^\pi$ under explicit assumptions and yields a consistent model-based plug-in. Theorem~4 proves within-class non-identification for a non-Markov freeze bridge without cross-event variation when endpoints do not determine the bridge reward.
3. **Multi-environment neural evaluation and a reusable audit.** Protocol~1 turns this boundary map into a four-step report of support, observation-map uncertainty, coverage and width, and identification status. Controlled experiments evaluate the audit across row, trajectory, branch, and identification levels on the AMM testbed (including a 1,024-seed scaled neural branch study), a synthetic linear-Gaussian sensor-POMDP, two nonlinear Gymnasium sensor-corruption control environments (`Pendulum-v1` and `Acrobot-v1`), and a six-level controlled synthetic predictability sweep. Stress, misspecification, out-of-distribution (OOD), and uninformative random-classifier suites separate recoverable calibration from missing information, and a post-hoc real-path replay on 33 events over 16 freeze episodes illustrates the audit as a calibration-window diagnostic.

Table~1 isolates the methodological gap. Each entry is a boundary of the corresponding literature for our setting, not a claim that prior work lacks its own guarantees.

**Table 1 Methodological positioning under regime-dependent observation**

| Line of work | Feature absent in cited works for our setting | Limitation under regime-dependent observation | Our addition |
| --- | --- | --- | --- |
| POMDP OPE (Shi 2022; Uehara 2023; Zhang--Jiang 2024/25) | Regime-indexed kernels and latent path rewards | Bridge/revealing conditions do not characterize branch coverage | Parametric identification and a within-class boundary; model-based estimation is not unique in principle |
| Non-exchangeable and weighted conformal analysis (Tibshirani et al., 2019; Barber et al., 2023) | Observation-kernel shift and information available only after a decision | Calibration shift alone does not characterize post-decision branch coverage | A sharp branch-conditional impossibility bound, a drift-aware supporting bound, and `CG-BAN-COPE` |
| Group or Mondrian calibration (Vovk et al., 2005; Lei et al., 2018) | Labels unavailable before the prediction or decision | Pre-decision strata cannot isolate the post-decision branch | Calibration-side branch labels plus conformal gating recover coverage with predictability-adaptive width |
| Conditional/selection-conditional coverage and selective labels (Barber et al., 2021; Jin and Ren, 2024; Lakkaraju et al., 2017) | Regime-dependent OPE with latent path rewards | Selection/reference-set conditions differ from post-decision timing | Multi-environment neural benchmarks, phase-transition mapping, and Protocol~1 |

The central distinction is between calibration support, pre-decision predictability, and missing information. Evaluation-regime calibration restores full-window marginal coverage, whereas LORO calibration leaves EXTENDED below nominal across the tested score rules. Calibration-side branch labels recover post-decision branch coverage at a width cost, while pre-decision Mondrian calibration cannot isolate a label outside its $\sigma$-field; a second synthetic sensor-POMDP reproduces this boundary. Gating efficiency is likewise regime-dependent. On `Pendulum-v1` (test area under the receiver operating characteristic curve [AUC] 0.959), `CG-BAN-COPE` attains 0.904 target-branch and 0.888 non-target-branch coverage with 55.3% and 61.1% width reductions relative to scalar and ungated neural unions. Low-predictability benchmarks instead retain conservative union behavior; separately, the random-$\hat p_1$ ablation opens the gate on 97.7%--98.7% of inputs without coverage collapse.

The controlled environments hold selected latent laws fixed and use heuristic or pre-trained neural policies; the real-path case evaluates Protocol~1 on observed paths through a post-hoc, regime-conditional usage check. The evidence therefore separates structural identification and coverage claims from live-market magnitudes.

---

## 2 General setting and estimand

We consider a POMDP whose observation kernel is indexed by an exogenous regime. The latent state evolves under a controlled transition law, while the log contains only regime-dependent observations, actions, and measured costs. The target is the value of a fixed target policy under this observation channel. The tokenized-equity AMM below is one instantiation of the general model; the linear-Gaussian and nonlinear Gymnasium sensor-POMDP environments in Section~6 provide additional instantiations.

### 2.1 Latent state and exogenous regimes

In the AMM instantiation, the latent reference price is observed through a calendar-regime kernel: the pool price can be a noisy, biased, stale, or frozen transformation of that reference price. Time is discrete, $t=0,\dots,H-1$ ($H=336$ hourly steps per 14-day window in the environment). The latent state is
$X_t=(S_t,Z_t)$, with $S_t>0$ the latent reference price and $Z_t$ the bias state, stale anchor, position, and
cash. The latent price follows
$$
\log S_{t+1}=\log S_t+\kappa(\mu_{\log}-\log S_t)+\sigma\xi_t+J_t,
\qquad
J_t\sim N(0,(3\sigma)^2)\ \text{w.p. }0.005,\ \text{else }0,
$$
with one $\sigma$ per path. Regimes do not change the law of $S$ (I1′).

The calendar regime
$r_t\in\mathcal R=\{\mathrm{OPEN},\mathrm{EXTENDED},\mathrm{WEEKEND},\mathrm{HOLIDAY},\mathrm{HALT}\}$ is
known at $t$ and exogenous (A5): it is determined by the calendar, not by $S_t$ or the action. Transitions
and observations are $X_{t+1}\sim T_{r_t}(\cdot\mid X_t,a_t)$ and $P_t\sim h_{r_t}(\cdot\mid X_t)$.

### 2.2 Regime-dependent observation kernels

Only OPEN anchors the current latent price; frozen regimes carry no current-$S$ information (Table~2).

**Table 2 Regime-dependent observation kernels and current-state information**

| Regime | $h_r$ | Information about $S_t$ |
| --- | --- | --- |
| OPEN | $P_t=S_t e^{\varepsilon_t}$, $\varepsilon_t\sim N(0,\sigma_o^2)$ i.i.d. | noisy direct |
| EXTENDED | $P_t=S_t e^{\eta_t}$, $\eta_u=\phi_{\mathrm{ext}}\eta_{u-1}+N(0,\sigma_{\mathrm{ext}}^2)$, reset at OPEN | informative, block AR(1) bias |
| WEEKEND / HOLIDAY | $P_t=S_{\mathrm{last\,open},t}e^{\eta_t}$, $\eta_u=\phi_{\mathrm{stale}}\eta_{u-1}+N(0,\sigma_{\mathrm{stale}}^2)$ | stale anchor; no current $S$ |
| HALT | $P_t=P_{t-1}$ | none |

The bias is not stationary inside a window: it is reset at every OPEN step and recurs only inside a
non-OPEN block. Treating a frozen $P_t$ as a noisy proxy for $S_t$ is therefore misspecified.

### 2.3 Actions, rewards, and value

The liquidity provider (LP) chooses hold, rebalance, exit, or enter. The reward is
$$
R_t=\rho(X_t,a_t,X_{t+1})=\frac{\mathrm{fees}_t+\Delta\mathrm{IL}^{\mathrm{true}}_t-\mathrm{cost}_t}{V_0},
$$
where $\Delta\mathrm{IL}^{\mathrm{true}}_t$ is the impermanent-loss (IL) increment computed from the latent price path and the position and is not
observed in logged data. This is why a purely importance-weighted estimator is unavailable: IPS/DR can
reweight only observed rewards, and the target reward contains an unobserved path functional (Section~3.4).

The target policy $\pi(a_t\mid H_t^o)$ is known, with
$H_t^o=(P_{0:t},r_{0:t},a_{0:t-1},\text{position/cash})$; the logging policy $\mu$ is known or estimable. For
$R_{\mathrm{eval}}\subseteq\mathcal R$ fixed by the calendar,
$$
V^\pi(R_{\mathrm{eval}})=\mathbb E_{\theta,\pi}\Bigl[\sum_{t:r_t\in R_{\mathrm{eval}}}\gamma^t\rho(X_t,A_t,X_{t+1})\Bigr],
\qquad \theta=(T,h,\nu,\rho),
$$
with $\gamma\in(0,1]$; the full-window value takes $R_{\mathrm{eval}}=\mathcal R$. We write $G$ for the
trajectory return and $G_r$ for its per-regime segment.

### 2.4 Data and estimand

The offline data are trajectories generated by $\mu$, with pool prices, regimes, actions, positions, cash,
fees, and costs. The target is $V^\pi(R_{\mathrm{eval}})$; the conformal object in Section~4 is the trajectory
return $G$ (or $G_r$), not a per-row reward. In the synthetic environment, the latent path $S_t$ is available for ground-truth validation and for the baseline G0 true-$S$ diagnostic observation-map parameters used in the primary L1/L2 coverage tables (Appendix Tables~B5 and B12); Section~7.6 (Appendix Table~B13) compares the true-$S$ G0 diagnostic baseline against four observable-only $h$ specifications (the latter four do not use $S_t$).

Regimes are observed calendar labels rather than latent states; the identification
analysis below does not estimate the kernels from real data.

## 3 Identification

Under I1′, I2, I3, and the auxiliary conditions, the calendar-regime POMDP is identified from logged
pool prices, and $V^\pi$ is a continuous functional of the identified components; cross-event variation
(I5/I5′) is needed only when the freeze-period bridge is non-Markov.

### 3.1 Assumptions

Full assumptions, including T1--T4, are in Appendix~A.1 of the Supplementary Material; we state only those that carry the argument.

- **I1′ (shared dynamics and cost).** Across regimes the $S$-component of $T_r$ and $\rho$ are shared (or share
  parameters in a known family); regimes change only $h_r$, the bias state, and OPEN anchoring, not volatility,
  jumps, or mean reversion.
- **I2 (OPEN anchoring).** On OPEN, $P_t=S_t\exp(\varepsilon_t)$ with
  $\varepsilon_t\sim N(0,\sigma_o^2)$ i.i.d. and independent of $S$, actions, and bias; scale is normalized to
  one. What is identified is $\mathcal L(S_t\mid H_t^o)$, not $S_t$ pointwise.
- **I3 (parametric observation family).** $h_r=h_{\theta_r}$ with finite-dimensional $\theta_r$;
  $\theta_r\mapsto\mathcal L(P\mid X,r)$ is injective; the bias is AR(1) with $|\phi_r|<1$, reset at OPEN and
  carried within non-OPEN blocks; innovations are independent across blocks and independent of $S$, actions,
  and OPEN noise.
- **I5 (cross-event variation; non-Markov branch only).** Freeze event $e$ has endpoints $t_e^-,t_e^+$,
  duration $\tau_e$, and pre-freeze volatility $\sigma_e$. $Q^{\mathrm{end}}_{\tau,\sigma}$ is common across
  events, and the support of $(\tau,\sigma)$ contains a neighborhood of the target (or the target in its
  discrete support). Given $S_{t_e^-}=s^-$, event selection is conditionally independent of freeze
  innovations (A5).
- **I5′ (bridge condition; non-Markov branch only).** If $T$ is not Markov on the freeze span, $Q^{\mathrm{path}}$
  is identified only if (a) a parametric bridge family is pinned down by endpoints and event data, or (b)
  direct path identification is assumed; endpoints alone do not identify a path-dependent reward.

The auxiliary conditions comprise A1 (bounded reward), A2 (known target policy), A4 (total-variation [TV] kernel continuity), A5 (exogenous calendar), A6 (initial distribution), A7 (no market impact), T1 (anchor-parameter identifiability), and T4 (reward observability), together with A3′ (model-based support) whenever $T$ depends on actions and $\pi$ selects actions with no logging support. Standard OPE overlap A3 is **not** used because there is no importance-weight representation of the target reward.

Assumptions I5 and I5′ appear only in Theorem~1(c)(ii); the experimental environment is the Markov branch, where they are redundant. Condition T1 is an identification assumption rather than a conclusion: the theorem is parametric.

### 3.2 Theorem 1 (identification)

**Theorem 1 (Identification under regime-dependent observation).** Assume I1′, I2, I3, A1, A2, A4--A7, T1,
T4, and A3′ whenever $T$ depends on actions and $\pi$ selects actions with no logging support. In part
(c)(ii), additionally assume I5, I5′, T2, and T3. Then:

**(a) Anchor observation.** $h_{\mathrm{OPEN}}$ is identified: $\sigma_o$ and
$\mathcal L(S_t\mid H_t^o)$ on OPEN histories are identified; $P_t$ is a noisy
measurement of $S_t$, and $S_t$ is not pointwise identified.

**(b) Short-range dynamics.** The $S$-component and EXTENDED bias component of $T$ are identified from
calendar-adjacent OPEN and EXTENDED observations. Other bias components are completed in (d); the joint kernel
is not claimed before (d).

**(c) Freeze-period bridge.** Two branches:

(i) **Markov branch (the experimental environment).** If $T$ is Markov on the freeze horizon and its
$S$-component is identified as in (b), then for every $\tau$ the path law
$Q^{\mathrm{path}}_{\tau,\sigma}(\cdot\mid s^-)$ is the $\tau$-step composition of that component started at
$s^-$; no I5/I5′, T2, T3, or support restriction is needed.

(ii) **Non-Markov branch.** If $T$ is not Markov, then under I5, T2, and T3 the endpoint law
$Q^{\mathrm{end}}_{\tau,\sigma}(\cdot\mid s^-)$ is identified for $\Pi$-a.e. $s^-$ via errors-in-variables
deconvolution under regime-specific endpoint noise $h_{r(t_e^-)}$ and $h_{r(t_e^+)}$. Identifying
$Q^{\mathrm{path}}$ requires the additional condition I5′; endpoints alone do not identify path-dependent rewards.

**(d) POMDP components.** The remaining regime-specific bias components of $T$, all kernels $h_r$, $\nu$,
and $\rho$ (using T4 and A7) are identified; hence the belief
$b_t(\cdot)=\mathbb P(X_t\in\cdot\mid H_t^o)$ is identified for every observable history.

**(e) Value and plug-in.** For any known target policy $\pi$ satisfying A2 and A3′, $V^\pi(R_{\mathrm{eval}})$
is identified. If $\hat\theta\to\theta$ in the TV-kernel topology of A4, the plug-in
$\hat V^\pi=V^\pi(\hat\theta)$ is consistent: $\hat V^\pi\to V^\pi(\theta)$ in probability (or almost surely, according
to the mode of $\hat\theta\to\theta$).

The proof chain has four lemmas: Lemma~1 gives (a)--(b) for the OPEN and
EXTENDED components; Lemma~2 gives (c)(ii), while in branch (i) part (c) follows
from Lemma~1 plus Markov composition; Lemma~3 gives (d) and the cross-regime
belief; and Lemma~4 gives (e). Appendix~A.1 gives the derivations under their
stated conditions (the known-start linear-Gaussian no-jump case; T1 is
assumed for the jump family), and the complete history-conditional belief
across regimes is obtained after Lemma~3, not from OPEN data alone.

### 3.3 Proof chain

The proof has four moves. Repeated OPEN observations identify $\sigma_o$ and
$\mathcal L(S_t\mid H_t^o)$ as a noisy measurement, not $S_t$ pointwise.
Calendar-adjacent OPEN and OPEN--EXTENDED pairs then identify the $S$-component
and EXTENDED bias using within-block $u$-profiles $(1-\phi_r^{2u})$, without
crossing a closed regime. The freeze path is the $\tau$-step composition in the
Markov branch; in the non-Markov branch, the endpoint law requires
errors-in-variables deconvolution under I5, T2, and T3, and the path law requires I5′, so
endpoint identification is not upgraded to path identification. The remaining
kernels, initial distribution, and reward complete the POMDP; because $V^\pi$ is a
continuous functional of the POMDP in the TV topology, the plug-in inherits
consistency. No finite-sample rate is claimed: TV continuity is a population
statement, and the nonparametric deconvolution problem we do not claim is ill-posed.

### 3.4 Why model-based, and what replaces a uniform value-error bound

**Why not standard observed-reward IPS/DR.** The reward contains $\Delta\mathrm{IL}^{\mathrm{true}}$, a function of the latent path and position. Logs observe fees and costs but not this functional, which standard IPS/DR cannot manufacture. Overlap A3 belongs to the variant with a known observable reward, not to this estimand. Bridge-function and future-dependent value methods are alternatives under their own existence, completeness/revealing, proxy, and overlap conditions; model-based estimation is not unique in principle. Theorem~4 nevertheless gives observationally equivalent models whose bridge rewards no future or history proxy measurable from the logged observable trajectories can distinguish. We therefore use a parametric model-based route.

**Proposition 1 (No single uniform value-error bound).** A single $W_1$ or Le Cam bound does not give a
uniform value-error bound for a fixed policy. We therefore report a **decomposition**, not a theorem: (a) a
$W_1$ estimation term, (b) a predictive-distribution TV information term, and (c) a policy
boundary/action-flip diagnostic. Under the regularity conditions of Appendix~A.2 (finite policy-variation
constant and controlled $W_1$), (a)--(b) have a provable mixed bound; (c) is a diagnostic refinement for
observable policies. Under one-sided drift the state-level TV bound can be empty: OPEN and WEEKEND kernels can
have TV near one when $S_t$ is far from the stale anchor. We report the three terms separately in
Appendix Table~B1 (summarized in Section~7.10) and do not compress them into a single $\kappa_{\mathrm{obs}}$.

The state-level TV sensitivity (Proposition~A2.1 in Appendix~A.2) is only a
worst-case sensitivity; the formal guarantees are Theorems~1 and 2, not a
uniform value-error bound.

### 3.5 What identification does not give

Theorem~1 does **not** give pointwise identification of $S_t$, nonparametric
identification, the full freeze path without I5′, a finite-sample rate, or a
general necessity claim for I5 (Theorem~4 is a within-class existence result). Its empirical check is synthetic and regimes are
calendar-exogenous; a price-triggered halt violates A5.

---

## 4 Estimation and coverage

A model-based plug-in estimator, combined with split conformal on trajectory-level scores and a
drift-aware finite-sample correction (under i.i.d. scores with known drift), gives valid **marginal** coverage when calibration data exist in the
evaluation regime; the correction does not upgrade to branch-conditional coverage.

### 4.1 The G0 pipeline

In a standalone baseline (G0) validation run of the controlled environment, the pipeline estimates an errors-in-variables-corrected OPEN anchor; $\kappa$, $\mu$, and the jump parameters; the kernels
$h_r$; and a per-path $\sigma$. In that validation run it recovers
$\sigma_o=0.000496$ (target $0.0005$), $\kappa_{\mathrm{mr}}=0.00285$ (standard error [SE] $0.00074$), and freeze-condition
slopes $0.977$ at $\tau=2$ and $0.741$ at $\tau=81$ (targets $0.991$ and $0.782$); these validate the
synthetic environment, not real data. In the primary trajectory-coverage and misspecification experiments (Sections~7.2, 7.6, and 7.7), $\kappa$, $\mu$, and the jump law are held fixed at their G0 values and per-path $\sigma$ is known (except in the OPEN-$\sigma$ sensitivity row of Section~7.6), isolating observation-map effects; joint estimation of dynamics and observation parameters inside coverage evaluation is not tested (Section~8.2).

### 4.2 Trajectory-level split conformal

The conformal object is $G$ or $G_r$, not a per-row reward. We use **leave-fold-out split conformal** rather than
cross-validation plus: for each fold $f$, $\hat q$ is the $k$-th order statistic of the other four folds' scores, and coverage
is declared when the held-out score is at most $\hat q$. For the 128-path L2 and
Theorem~2 illustration, folds have sizes $28/28/24/24/24$, so
$n_{\mathrm{cal}}\in\{100,104\}$ and $k\in\{91,95\}$ at $\alpha=0.10$. The larger L1
calibration and evaluation sets and the 1,024-seed neural branch study are described separately in Section~6.2. This is one split per test point;
Theorem~2A applies per fold if scores within a $\tau$ are i.i.d. Because all four windows of a given seed share a fold, calibration and test use disjoint seeds, but within-seed cross-window correlation means the nominal count $n=m=128$ (32 seeds $\times$ 4 windows) overstates the effective independent sample size. We report raw, studentized, and CQR scores, with within-regime
calibration when available and LORO otherwise.

### 4.3 Drift-aware finite-sample coverage (Theorem 2)

The finite-sample bound specializes the non-exchangeability framework of
Barber et al. (2023) to a sup-CDF drift; our technical development here focuses on the estimated-$\kappa$ probably approximately correct (PAC) form---via the Dvoretzky--Kiefer--Wolfowitz--Massart inequality (Massart, 1990; Wei and Dudley, 2012)---and
the four-object separation below.

Let $E_1,\dots,E_n$ be i.i.d. $F_{\mathrm{cal}}$, set
$k=\lceil(n+1)(1-\alpha)\rceil$, let $\hat q=E_{(k)}$ ($\hat q=\infty$ if $k>n$), and define
$$
\kappa=\sup_x|F_{\mathrm{cal}}(x)-F_{\mathrm{test}}(x)|,
\qquad
\hat\kappa=\sup_x|\hat F_{\mathrm{cal}}(x)-\hat F_{\mathrm{test}}(x)|.
$$

**Theorem 2A.** If a test score $E\sim F_{\mathrm{test}}$ is independent of the calibration sample, then for
$k\le n$,
$$
\Pr\{E\le\hat q\}\ge\max\Bigl(0,\frac{k}{n+1}-\kappa\Bigr)\ge\max(0,1-\alpha-\kappa),
$$
with an exact finite-sample marginal lower bound for known $\kappa$; if $k>n$, $\hat q=\infty$ and coverage is $1$.

**Theorem 2B.** If, in addition, $E'_1,\dots,E'_m$ are i.i.d. $F_{\mathrm{test}}$, independent of the
calibration sample and of $E$, then with probability at least $1-\delta_{\mathrm{cal}}-\delta_\kappa$,
$$
F_{\mathrm{test}}(\hat q)\ge\max\Bigl(0,\frac{k}{n}-\varepsilon_{\mathrm{cal}}-\hat\kappa-\varepsilon_\kappa\Bigr),
\quad
\varepsilon_{\mathrm{cal}}=\sqrt{\frac{\ln(2/\delta_{\mathrm{cal}})}{2n}},
\quad
\varepsilon_\kappa=\sqrt{\frac{\ln(4/\delta_\kappa)}{2n}}+\sqrt{\frac{\ln(4/\delta_\kappa)}{2m}},
$$
a PAC conditional-coverage bound given the data.

**Corollary 2.2.** Let $\gamma=\Pr\{E\le\hat q\}$, a constant given the distributions and $n,k$. With
$\hat\kappa$ and $\varepsilon_\kappa$ as above, with probability at least $1-\delta_\kappa$,
$$
\gamma\ge\max\Bigl(0,\frac{k}{n+1}-\hat\kappa-\varepsilon_\kappa\Bigr).
$$
This bounds the marginal coverage rate, not the realized interval.

The plug-in $\max(0,1-\alpha-\hat\kappa)$ is a point estimate, not a guarantee: Theorem~2A, Theorem~2B, Corollary~2.2, and
the expectation bound in Remark~2.3 (Appendix~A.3) are four distinct objects; Theorem~2B does not imply a marginal bound of the same
value, and Corollary~2.2 does not give conditional coverage.

At nominal $n=m=128$ and $\alpha=0.10$, the 95%-confidence bounds are summarized in Table~3.

**Table 3 Finite-sample coverage bounds at $n=m=128$ and $\alpha=0.10$**

| Score | $\hat\kappa$ (Wide / Narrow) | plug-in (Wide / Narrow) | 2B (Wide / Narrow) | Cor.~2.2 (Wide / Narrow) |
| --- | ---: | ---: | ---: | ---: |
| raw | 0.8594 / 0.8750 | 0.0406 / 0.0250 | 0 / 0 (empty) | 0 / 0 (empty) |
| studentized | 0.1172 / 0.2344 | 0.7828 / 0.6656 | 0.3844 / 0.2673 | 0.5281 / 0.4109 |
| CQR | 0.5781 / 0.6172 | 0.3219 / 0.2828 | 0 / 0 (empty) | 0.0672 / 0.0281 |

Here 95% denotes the bound's confidence level; $\alpha=0.10$ is nominal miscoverage. The table evaluates the formulas at nominal $n=m=128$ (32 seeds $\times$ 4 windows per seed), so within-seed cross-window correlation makes these values illustrative rather than strict i.i.d. guarantees. Per-fold 2A with plugged-in
$\hat\kappa$ is $0.784$--$0.788$ (a point estimate). With a strict per-fold $\hat\kappa$ ($m=24$--$28$), the
bounds weaken sharply: 2A is $0.552$--$0.783$, 2B is $0.000$--$0.165$ (empty in one of five folds, where
$\hat\kappa=0.353$), and Corollary~2.2 is $0.105$--$0.336$. Replacing only $m$ while keeping the pooled
$\hat\kappa$ gives $0.170$--$0.184$, a mixed plug-in that is not a strict per-fold calculation. The
per-fold values are reported in Appendix~A.3, Table~A2. Both variants estimate $\hat\kappa$ from
the evaluated test fold, so they are in-sample diagnostics, not independent checks of the 95% PAC
frequency; five correlated folds from one dataset cannot validate it either.

**Independent three-sample check.** In 100 replicates (one path per seed, eliminating within-seed clustering), calibration and drift estimation never touch the final test. Studentized coverage is 0.906--0.910; raw gives 0.105 forward and 1.000 reverse at $18.7\times$ width, and CQR has nearly empty bounds (Appendix Table~A3).

### 4.4 Observable-$h$ estimation

A state-space Gaussian-sum filter with trimmed maximum-likelihood estimation (MLE) and a $|z|>3$ mask
estimates $h$ without the latent $S$ path; Section~7.6 reports the parameter estimates
and coverage sensitivity across five specifications. Theorem~1(e) assumes
sup-TV convergence of every component of $h$. The observable-only pipeline does
not satisfy that premise for $\sigma_o$ and $\phi_{\mathrm{ext}}$, which are weakly identified
in this design rather than non-identifiable in population. Its coverage stability
is therefore an empirical robustness result, not a corollary of Theorem~1(e).

### 4.5 Reproduction

Table and figure inputs, generation scripts, seeds, folds, and derived-value
checks are listed in Appendix~C. These checks support the marginal and trajectory-level statements above; they do
not turn Theorem~2B into conditional coverage, the plug-in into a calibrated
interval, or one dataset into a PAC-frequency validation, and they do not supply
branch-conditional coverage.

## 5 Impossibility boundaries and conformal-gated neural recovery

Regime shift, post-decision branch conditioning, and weak identification of the observation kernel
are independent axes of failure; none repairs another. Within the non-Markov freeze class and with a bridge
reward not determined by endpoints, there exist observationally equivalent models with different values
(Theorem~4). No calibration trick substitutes for missing information; however, when calibration-side branch labels exist and within-branch exchangeability holds across independent splits, neural quantile predictors paired with a conformal gate can satisfy finite-sample branch coverage of at least $1-\alpha$ while adapting interval width to lower-tail pre-decision branch predictability.

### 5.1 Marginal coverage does not identify branch coverage (Theorem 3)

Let $X$ be the pre-decision covariate, $Y$ the return, and $B\in\{0,1\}$ a **post-decision branch** (e.g.,
rebalance versus hold), observed at evaluation but unavailable when the interval is formed. Set
$q_b(x)=\Pr(B=b\mid X=x)$, $q_b=\Pr(B=b)$, $\alpha(x)=\Pr(Y\notin C(x)\mid X=x)$,
$\alpha=\mathbb E[\alpha(X)]$, and $\mathrm{cov}_b(C)=1-\mathbb E[f_b(X)]/q_b$, where
$f_b(x)=\Pr(Y\notin C(x),B=b\mid X=x)$.

**Theorem~3 (Branch impossibility; finite-sample form in Appendix~A.4).**

**(a) Trivial bound.** For any $C$ with marginal miscoverage $\alpha$ and $q_b>0$,
$$
\mathrm{cov}_b(C)\ge1-\frac{\alpha}{q_b}.
$$
If $C$ is branch-blind, the stronger bound is
$$
\mathrm{cov}_b(C)\ge1-\frac{\mathbb E[\min(\alpha(X),q_b(X))]}{q_b}\ge1-\frac{\alpha}{q_b}.
$$

**(b) Non-identification.** Fix the law of $(X,Y)$ and $q_b(x)\in(0,1)$. Let $C_n$ be any branch-blind score rule with a possibly data-dependent threshold, and suppose
$$
\Pr_{D_n}\Bigl(\Pr_X\bigl(0<\alpha_{D_n}(X)<1\bigr)>0\Bigr)>0,
$$
where $\alpha_{D_n}(x)=\Pr(Y\notin C_n(x)\mid X=x,D_n)$. Then two joint laws of $(X,Y,B)$ share $(X,Y)$ and $q_b(x)$ but differ
in branch-$b$ coverage; they differ only in the coupling $B\mid(X,Y)$, invisible to pre-decision data. The
nondegenerate gap is
$$
\frac{\mathbb E[\min(\alpha(X),q_b(X))-\max(0,\alpha(X)+q_b(X)-1)]}{q_b}>0.
$$

**(c) Sharp bound and minimax.** For a fixed branch-blind score rule, the sharp bound over compatible couplings is
$1-\mathbb E[\min(\alpha(X),q_b(X))]/q_b$. Within branch-blind score rules with $\mathbb E[\alpha(X)]=\alpha$ and
$\alpha(X)\le q_b(X)$ almost surely, when this class is nonempty and $q_b>0$, the minimax value is exactly $1-\alpha/q_b$.
Under the non-atomic conditional-law condition ($Y\mid X=x$ non-atomic for almost every $x$), the class is nonempty exactly when $q_b\ge\alpha$; Appendix~A.4 constructs a conditional-CDF score with threshold one and failure function $\alpha(x)=(\alpha/q_b)q_b(x)$.
Outside this class the sharp value can be higher, so the trivial bound may be loose. Finite-sample versions
are Theorems~3A--3C in Appendix~A.4.

**Interpretation.** Marginal coverage is a mixture over branches; a small-$q_b$
branch can absorb a large conditional failure rate while the marginal rate
stays $\alpha$. Pre-decision Mondrian cannot isolate a post-decision branch
whose label is unavailable at prediction time: an information limit, not an
algorithmic defect.

### 5.2 The price of branch-wise calibration (Proposition 2)

If branch labels are available in calibration, branch-wise split conformal restores branch coverage under within-branch exchangeability.

**Proposition~2 (Branch-wise calibration and its price; finite-sample form in Appendix~A.5).**

**(a) Branch-wise coverage.** Suppose calibration and test points are exchangeable, and the pairs
$(X_i,Y_i)$ are exchangeable within each branch $b$. Let $n_b=\#\{i\le n:B_i=b\}$,
$k_b=\lceil(n_b+1)(1-\alpha)\rceil$, and $\hat q_b$ be the $k_b$-th order statistic of branch-$b$ scores
($\hat q_b=\infty$ if $k_b>n_b$). Then $\Pr(Y\in C_b(X)\mid B=b)\ge1-\alpha$ and
$\Pr(Y\in C_\cup(X)\mid B=b)\ge1-\alpha$, where $C_\cup=C_0\cup C_1$; CQR uses the convex hull of the union.

**(b) Coverage dominance.** With $\hat q$ the marginal threshold and
$\hat Q=\max(\hat q_0,\hat q_1)$, any calibration set (including ties and empty
branches) gives $\hat Q\ge\hat q$. For a common scalar score the set
$\{y:s(x,y)\le\hat Q\}$ is exactly $C_0(x)\cup C_1(x)$, so the raw union
contains the marginal set; for CQR with a common base predictor the union is an interval and equals its
convex hull. For a general non-interval score, dominance holds for the convex
hull of the union, and if the branches use different score functions, raw-union
dominance must be checked separately. The price is a weakly larger width.

**(c) No distribution-free gain per unit width.** Fix a calibration set with $\hat Q>\hat q$. For any $m\ge1$
and positive $g(\Delta w)$, some test distribution gives zero branch-$b$ coverage gain while
$\Delta w=2(\hat Q-\hat q)$ (or the CQR analog) is strictly positive; hence no distribution-free bound
“coverage gain $\ge g(\Delta w)$” holds.

**Interpretation.** Branch-wise calibration buys branch coverage with width; the gain depends on the target
distribution, and scalar branch-union is not claimed optimal ($\hat Q$ is sufficient, not an optimizer). The within-$\tau$
width ratio is $1.03$--$3.97$ across the 12 identified within-$\tau$ cells (two policies $\times$ three scores
$\times$ two $\tau$ horizons), with small branches noise-dominated. Across the 56 branch-union blocks
(112 branch cells), every branch had a nonempty calibration set, no threshold was infinite, and the
smallest branch calibration count was 16.

### 5.3 Conformal-gated branch-aware neural conformal OPE (Algorithm 1 and Proposition 3)

Scalar branch-union in Proposition~2 applies a single global radius $\hat Q=\max(\hat q_0,\hat q_1)$ to every test point $x$, inflating width even on inputs where the high-variance branch ($B=1$) is unlikely given pre-decision features $X$. A naive fix---replacing the union with a hard plug-in threshold $\hat p_1(x)\ge\tau_0$ chosen heuristically---forfeits distribution-free finite-sample validity when the neural classifier $\hat p_1$ is miscalibrated or noisy. We resolve this tension with **Conformal-Gated Branch-Aware Neural Conformal OPE (`CG-BAN-COPE`)**, summarized in Algorithm~1.

Suppose we have a training split $D_{\mathrm{train}}$, an independent calibration split $D_{\mathrm{cal}}=\{(X_i,Y_i,B_i)\}_{i=1}^n$ partitioned into $D_{\mathrm{cal}}^{(b)}=\{i\le n:B_i=b\}$ of size $n_b$, and a test input $X_{\mathrm{test}}$ whose post-decision branch $B_{\mathrm{test}}\in\{0,1\}$ is unobserved at prediction time. On $D_{\mathrm{train}}$ alone, we fit (i) two branch-specific neural CQR (NCQR) quantile regressors $(\hat\ell_b,\hat u_b):\mathbb R^d\to\mathbb R^2$ ($b\in\{0,1\}$) minimizing pinball loss at $(\alpha/2,1-\alpha/2)$ for branch~0 and $(\alpha_{\mathrm{cal}}/2,1-\alpha_{\mathrm{cal}}/2)$ for branch~1, and (ii) a neural branch-probability classifier $\hat p_1:\mathbb R^d\to(0,1)$ predicting $\Pr(B=1\mid X=x)$. For any miscoverage budget $\beta\in(0,1)$, define the branch-specific NCQR nonconformity score
$$
S_i^{(b)}=\max\bigl(\hat\ell_b(X_i)-Y_i,\;Y_i-\hat u_b(X_i)\bigr), \qquad i\in D_{\mathrm{cal}}^{(b)},
$$
let $k(n_b,\beta)=\lceil(n_b+1)(1-\beta)\rceil$, set $\hat q_b(\beta)=S_{(k(n_b,\beta))}^{(b)}$ if $k(n_b,\beta)\le n_b$ (else $+\infty$), and define the calibrated branch interval $C_b^{\mathrm{NCQR}}(x;\beta)=[\hat\ell_b(x)-\hat q_b(\beta),\,\hat u_b(x)+\hat q_b(\beta)]$ (equal to $\mathbb R$ when $\hat q_b(\beta)=+\infty$).

The ungated branch-specific neural CQR union baseline (`BS-NCQR-Union`) outputs the convex hull $C_\cup^{\mathrm{NCQR}}(x)=\mathrm{conv}(C_0^{\mathrm{NCQR}}(x;\alpha)\cup C_1^{\mathrm{NCQR}}(x;\alpha))$. `CG-BAN-COPE` instead fixes a pre-specified miscoverage split $\alpha_{\mathrm{gate}}\in(0,\alpha)$ and $\alpha_{\mathrm{cal}}=\alpha-\alpha_{\mathrm{gate}}$ (default $\alpha_{\mathrm{gate}}=0.02$, $\alpha_{\mathrm{cal}}=0.08$ at $\alpha=0.10$), forms gate nonconformity scores $U_i=-\hat p_1(X_i)$ on $D_{\mathrm{cal}}^{(1)}$, takes the order statistic $\hat u=U_{(k(n_1,\alpha_{\mathrm{gate}}))}$ (or $+\infty$ if $k(n_1,\alpha_{\mathrm{gate}})>n_1$), sets $\hat\tau_1=-\hat u$, and outputs
$$
C_{\mathrm{gate}}(x)=
\begin{cases}
C_0^{\mathrm{NCQR}}(x;\alpha), & \text{if } \hat p_1(x)<\hat\tau_1,\\
\mathrm{conv}\bigl(C_0^{\mathrm{NCQR}}(x;\alpha)\cup C_1^{\mathrm{NCQR}}(x;\alpha_{\mathrm{cal}})\bigr), & \text{if } \hat p_1(x)\ge\hat\tau_1.
\end{cases}
$$

**Algorithm 1 Conformal-Gated Branch-Aware Neural Conformal OPE (`CG-BAN-COPE`)**

1. **Input:** Training split $D_{\mathrm{train}}$, calibration split $D_{\mathrm{cal}}=\{(X_i,Y_i,B_i)\}_{i=1}^n$, test pre-decision feature $X_{\mathrm{test}}$, target miscoverage $\alpha\in(0,1)$, and pre-specified gate budget $\alpha_{\mathrm{gate}}\in(0,\alpha)$ with $\alpha_{\mathrm{cal}}=\alpha-\alpha_{\mathrm{gate}}$.
2. **Neural training (on $D_{\mathrm{train}}$ only):** Fit $(\hat\ell_0,\hat u_0)$ on $\{i\in D_{\mathrm{train}}:B_i=0\}$ at quantiles $(\alpha/2,1-\alpha/2)$ and $(\hat\ell_1,\hat u_1)$ on $\{i\in D_{\mathrm{train}}:B_i=1\}$ at $(\alpha_{\mathrm{cal}}/2,1-\alpha_{\mathrm{cal}}/2)$ via pinball loss; fit branch classifier $\hat p_1(x)$ on $D_{\mathrm{train}}$ via binary cross-entropy. (If a training branch is empty, fall back to a pooled quantile network.)
3. **Branch CQR calibration (on $D_{\mathrm{cal}}$):** Compute $S_i^{(0)}$ on $D_{\mathrm{cal}}^{(0)}$ and $\hat q_0(\alpha)=S_{(k(n_0,\alpha))}^{(0)}$ (else $+\infty$); compute $S_i^{(1)}$ on $D_{\mathrm{cal}}^{(1)}$ and $\hat q_1(\alpha_{\mathrm{cal}})=S_{(k(n_1,\alpha_{\mathrm{cal}}))}^{(1)}$ (else $+\infty$).
4. **Conformal gate calibration (on $D_{\mathrm{cal}}^{(1)}$):** Compute $U_i=-\hat p_1(X_i)$ for $i\in D_{\mathrm{cal}}^{(1)}$, set $\hat u=U_{(k(n_1,\alpha_{\mathrm{gate}}))}$ if $k(n_1,\alpha_{\mathrm{gate}})\le n_1$ (else $+\infty$), and set $\hat\tau_1=-\hat u$.
5. **Prediction at $X_{\mathrm{test}}$:** Form $C_0^{\mathrm{NCQR}}(X_{\mathrm{test}};\alpha)$. If $\hat p_1(X_{\mathrm{test}})<\hat\tau_1$, return $C_0^{\mathrm{NCQR}}(X_{\mathrm{test}};\alpha)$; otherwise return $\mathrm{conv}(C_0^{\mathrm{NCQR}}(X_{\mathrm{test}};\alpha)\cup C_1^{\mathrm{NCQR}}(X_{\mathrm{test}};\alpha_{\mathrm{cal}}))$.

**Proposition~3 (Finite-sample branch validity and graceful degradation of `CG-BAN-COPE`; full proof in Appendix~A.7).** Suppose $D_{\mathrm{train}}$ is independent of $(D_{\mathrm{cal}},(X_{\mathrm{test}},Y_{\mathrm{test}},B_{\mathrm{test}}))$, and conditional on $B_{\mathrm{test}}=b$ and the branch index set of size $n_b$, the $n_b+1$ pairs $\{(X_i,Y_i):B_i=b\}\cup\{(X_{\mathrm{test}},Y_{\mathrm{test}})\}$ are exchangeable for each $b\in\{0,1\}$. Then, with no distributional, calibration, or consistency assumptions on $(\hat\ell_b,\hat u_b,\hat p_1)$:

**(a) Ungated neural union (`BS-NCQR-Union`).** For each $b\in\{0,1\}$,
$$
\Pr\bigl(Y_{\mathrm{test}}\in C_\cup^{\mathrm{NCQR}}(X_{\mathrm{test}})\mid B_{\mathrm{test}}=b\bigr)\ge 1-\alpha.
$$

**(b) Conformal-gated union (`CG-BAN-COPE`).** For every pre-specified $\alpha_{\mathrm{gate}}\in(0,\alpha)$ with $\alpha_{\mathrm{cal}}=\alpha-\alpha_{\mathrm{gate}}$,
$$
\begin{aligned}
\Pr\bigl(Y_{\mathrm{test}}\in C_{\mathrm{gate}}(X_{\mathrm{test}})\mid B_{\mathrm{test}}=0\bigr)&\ge 1-\alpha,\\
\Pr\bigl(Y_{\mathrm{test}}\in C_{\mathrm{gate}}(X_{\mathrm{test}})\mid B_{\mathrm{test}}=1\bigr)&\ge 1-\alpha.
\end{aligned}
$$
Both probabilities are marginal over $(D_{\mathrm{train}},D_{\mathrm{cal}},X_{\mathrm{test}},Y_{\mathrm{test}})$; they are not bounds conditional on a single realized calibration set.

**(c) Graceful degradation under uninformative classifiers.** Let $C_{\cup,\mathrm{cal}}(x)=\mathrm{conv}(C_0^{\mathrm{NCQR}}(x;\alpha)\cup C_1^{\mathrm{NCQR}}(x;\alpha_{\mathrm{cal}}))$ denote the $\alpha_{\mathrm{cal}}$-conservative full branch-union. Because $\alpha_{\mathrm{cal}}<\alpha$, $C_1^{\mathrm{NCQR}}(x;\alpha_{\mathrm{cal}})\supseteq C_1^{\mathrm{NCQR}}(x;\alpha)$ and hence $C_{\cup,\mathrm{cal}}(x)\supseteq C_\cup^{\mathrm{NCQR}}(x)$: degradation is weakly wider than the ungated `BS-NCQR-Union`. If $\hat p_1$ is constant ($\hat p_1(x)\equiv c$), then $C_{\mathrm{gate}}(x)=C_{\cup,\mathrm{cal}}(x)$ deterministically for every $x$. If pre-decision features carry no branch signal ($B\perp X$, implying $\hat p_1(X)\perp B\mid D_{\mathrm{train}}$) or $\hat p_1$ is replaced by an externally randomized score $\tilde p_1\perp(X,Y,B)$, then $\Pr(\hat p_1(X_{\mathrm{test}})\ge \hat\tau_1\mid B_{\mathrm{test}}=b)\ge 1-\alpha_{\mathrm{gate}}$ for both $b\in\{0,1\}$ (marginal over the joint calibration/test draw; realized per-run rates fluctuate around it), so the gate automatically opens on at least $1-\alpha_{\mathrm{gate}}$ of inputs in expectation and reverts safely to $C_{\cup,\mathrm{cal}}(X_{\mathrm{test}})$ without coverage collapse.

**Proof intuition and lower-tail separation.** On branch~$0$, $C_0^{\mathrm{NCQR}}(x;\alpha)\subseteq C_{\mathrm{gate}}(x)$ holds deterministically, so branch~$0$ incurs zero budget loss. On branch~$1$, miscoverage requires either a gate miss ($\hat p_1(X_{\mathrm{test}})<\hat\tau_1$, probability at most $\alpha_{\mathrm{gate}}$ by rank exchangeability of $U_i$) or a branch-$1$ CQR miss ($Y_{\mathrm{test}}\notin C_1^{\mathrm{NCQR}}(X_{\mathrm{test}};\alpha_{\mathrm{cal}})$, probability at most $\alpha_{\mathrm{cal}}$); the union bound directly yields miscoverage at most $\alpha_{\mathrm{gate}}+\alpha_{\mathrm{cal}}=\alpha$ without requiring independence between the two events or calibration of $\hat p_1$. Appendix~A.7 gives the complete finite-sample proof together with the exact branch-$0$ expected-width identity (Remark~A.7.1): selective width reduction over $C_{\cup,\mathrm{cal}}$ requires **lower-tail separation at true-positive rate $1-\alpha_{\mathrm{gate}}$** (a small false-positive gate rate $\Pr(\hat p_1(X)\ge\hat\tau_1\mid B=0)$) combined with nontrivial branch-$1$ width inflation over branch~$0$, rather than high global $\mathrm{AUC}(\hat p_1)$ alone. `CG-BAN-COPE` does **not** bypass Theorem~3 (it requires calibration-side branch labels $B_i$ and within-branch exchangeability) and cannot guarantee width reduction when pre-decision predictability is absent; Section~7.5 maps this predictability regime transition empirically.

### 5.4 Cross-event variation is substantive (Theorem 4)

Within the model class below, there are observationally equivalent models with different values.

**Theorem~4 (Within-class non-identification without I5/I5′; finite-sample two-point bound in Appendix~A.6).** Consider the class of models with
unobserved freeze interiors, only OPEN data and noisy endpoints, and common open-period dynamics, observation
kernel, endpoint noise, and calendar. Suppose the reward's bridge expectation is not determined by endpoints:
two bridge laws $Q_1,Q_2$ have the same endpoints and observable law but
$\mathbb E_{Q_1}[\rho]\ne\mathbb E_{Q_2}[\rho]$. Then there exist two models $P,Q$ in this class, independent of $n$ and
$\hat V_n$, such that for every $n$ and every observable-data estimator $\hat V_n$ (possibly randomized
externally): (i) the observable-data laws are identical under $P$ and $Q$; (ii)
$|V^\pi(P)-V^\pi(Q)|=\Delta>0$; and (iii)
$\max(\mathbb E_P|\hat V_n-V^\pi(P)|,\mathbb E_Q|\hat V_n-V^\pi(Q)|)\ge\Delta/2$.
The result is an existence statement inside this class. It does not assert that I5/I5′ are necessary for
identification in every model, and it does not prove that the constructed models satisfy I1′.

The construction uses two Brownian bridges with the same endpoints and different volatilities, plus a reward
with $-\lambda\,\mathrm{QV}_{\mathrm{freeze}}$ (where $\mathrm{QV}$ denotes quadratic variation); since $\mathbb E[\mathrm{QV}]=\sigma^2\tau$, the value gap is
$\lambda\tau|\sigma'^2-\sigma^2|$. The bound is information-theoretic: no estimator is uniformly consistent
over the class, though a particular plug-in may work on the observed data.

**Empirical correspondence.** The non-Markov bridge stress (Appendix Table~B2) directly tests the construction of Theorem~4, and the Markov unfreeze-jump stress in Section~7.7 exhibits a qualitative correspondence: open-only calibration under-covers when a latent freeze-period component is omitted, and cross-event calibration recovers marginal coverage.

### 5.5 Three independent axes

Table~4 summarizes the three independent axes of failure and their remedies.

**Table 4 Three independent failure axes and their remedies**

| Axis | What is missing | What fails | What can repair it | What cannot |
| --- | --- | --- | --- | --- |
| Regime shift | regime calibration data | marginal coverage under LORO, especially EXTENDED | within-regime calibration | marginal conformal on another regime |
| Branch conditioning | post-decision $B$ at prediction | branch-conditional coverage | branch-wise calibration with labels; `CG-BAN-COPE` can cut width under lower-tail branch separation and branch-$1$ width inflation | pre-decision Mondrian alone |
| Observation map | strong identification of $h$ | precise $h$ estimates | more informative data or stronger priors | treating $\hat h_{\mathrm{obs}}$ as truth |

The axes can co-occur, but fixing one does not fix another: regime-aware
calibration does not recover branch-conditional coverage, and branch-wise or conformal-gated
calibration does not recover coverage in a regime with no calibration data. The
third axis is empirical: Section~7.6 separates weak identification of $\sigma_o$ and
$\phi_{\mathrm{ext}}$ from the coverage sensitivity to those specifications.

---

## 6 Experimental design

### 6.1 Environment and data

The primary environment is a synthetic 24/7 tokenized-equity AMM. A latent reference
price follows a mean-reverting log process with hourly volatility
$\sigma=0.008\exp(N(0,0.35^2))$, mean reversion $\kappa=0.003$ toward
$\mu=\log 100$, and a jump $N(0,(3\sigma)^2)$ with probability $0.005$ per hour.
The pool price passes through a regime-dependent observation kernel: OPEN adds
$N(0,0.0005^2)$; EXTENDED adds an AR(1) deviation with $\phi=0.8$ and standard deviation (SD) 0.002;
WEEKEND and HOLIDAY add an AR(1) deviation with $\phi=0.98$ and SD 0.0008
around the last open price; HALT freezes the pool price. The 14-day calendar has
weekday OPEN 09:00--16:00, EXTENDED otherwise, a weekend freeze from Friday
16:00 to Monday 09:00, one holiday, and one two-hour halt.

The latent law is identical across regimes; only the observation kernel changes.
This isolates observation-mapping drift from latent-dynamics drift; the former is the
object of this study, though real venues may change both at once. The LP owns a
Uniswap v3 range position (30-basis-point fee tier, 1% in-range liquidity, 100,000
notional). Reward is fee income plus the change in fundamental IL minus
rebalancing cost, normalized by notional. The logging dataset spans 32 seeds $\times$ 4
windows $\times$ 6 heuristic policies $\times$ 336 hourly steps = 258,048 hourly steps; dropping the initial step ($t=0$) of each of the 768 trajectories to form lag-1 features leaves $768\times 335 = 257{,}280$ evaluated rows in the L0 coverage table (Appendix Table~B5, Panel~A). The six
policies are Passive Wide, Passive Narrow, Periodic 24 h, Threshold 2%, Exit
Freeze 50, and Stochastic 5%. The target policies Wide Rebalance 2% and Narrow
Rebalance 1% are outside the logging set, so all target-policy values are
model-based OPE. The environment is synthetic and the logging policies are
heuristic, not trained reinforcement learning agents; Section~7.9 reports a post-hoc real-path case, while the
synthetic environment remains the controlled identification study.

For the semi-synthetic calibration in Section~7.8, one year of public hourly bars (2025-10-22 to 2026-10-21) for
SPY, QQQ, TSLA, and NVDA provides return-dynamics benchmarks, and measured
Chainlink 24/5 stale intervals provide freeze-duration and reopen-gap benchmarks.
These inputs calibrate marginal scales; they are not used as a paired
pool-price/reference-price sample for independently fitting the full observation
map. Appendix Table~B3 reports the calibration and carries both synthetic
$h$ estimates (G0 true-$S$ diagnostic and observable-only) as a limitation.

### 6.2 Protocols

Each level isolates one design axis. L0 trains on a chronological 70% of the lagged rows
from the other four regimes, calibrates on the remaining 30%, and tests on all lagged rows
of a held-out regime, comparing pooled, Mondrian, similarity-class, and
strategy-conditional radii against an i.i.d. split (because all rows come from the same 32-seed, 768-trajectory panel, chronological regime splits share seeds across train, calibration, and test). L1 uses independent calibration
and evaluation sets of 512 paths each (128 seeds $\times$ 4 windows per set),
distinct from the 32-seed logging panel and the 128-path L2 event study. We use split conformal at $\alpha=0.10$ with raw, studentized, and CQR scores, alongside a Gaussian plug-in, under within-window,
within-regime, leave-one-window-out, and LORO protocols; the
paired bootstrap resamples test paths 2,000 times (treating the four windows per seed as path units; Section~8.2). L2 is a freeze-to-OPEN event study at $\tau=2$ (main) and $\tau=81$
(transfer), with five-fold out-of-fold predictions by path and branch thresholds
computed on the calibration side. L3 varies trimming and volatility source across
five observation-map specifications. The I5 stress suite has two variants: an
unfreeze-jump variant that compares $\gamma=4$ with a $\gamma=0$ placebo, and a
non-Markov bridge variant that replaces the freeze span with a Brownian bridge
pinned at the latent endpoints and compares $\nu_{\mathrm{mult}}=0.6$ with a
$\nu_{\mathrm{mult}}=0$ placebo. The separate misspecification protocol
reruns the L1 comparison on the same 128 calibration and 128 evaluation seeds per window with 20 model draws per path (versus 32 in L1) and the model side fixed at G0,
while the data-generating process departs from the generating family in one
ingredient at a time: AR(2) rather than AR(1) observation noise, Student-$t(3)$
rather than Gaussian jumps, 15% regime-label noise, and a hidden stale
observation state (Appendix Table~B4).
Full counts, hyperparameters, and stress-variant formulas are in Appendix~B.

**Linear-Gaussian sensor-POMDP.** To verify the branch boundary outside the AMM testbed, we construct a 48-step linear-Gaussian control POMDP with eight logging
burn-in steps and normal, degraded (AR(1)-biased), and outage (stale) observation regimes. The
predictors share the known control coefficient $B=0.35$ and the identified-belief
target-action rule and filter. The identified-transition predictor also knows $A$,
$\sigma$, and the observation model; the fitted-transition comparator estimates
only its rollout AR(1) coefficient and residual scale from burn-in data. This
compares transition misspecification, not
observation filters or joint estimation. The branch label records any target
intervention of magnitude at least 0.65 and is used only for calibration-side
thresholds and post-hoc coverage evaluation (Appendix~B).

**Neural conformal OPE benchmark (`CG-BAN-COPE` suite).** To evaluate Algorithm~1 and Proposition~3 across predictability regimes, we compare six conformal methods at fixed $\alpha=0.10$ across five neural training seeds ($\{101,202,303,404,505\}$). All predictors are two-hidden-layer 64-unit PyTorch multilayer perceptrons with LayerNorm and ReLU, trained strictly on $D_{\mathrm{train}}$ by full-batch AdamW (learning rate 0.003, weight decay $10^{-4}$, 100 epochs [45 in the self-test], gradient-norm clipping 5.0): three branch-blind baselines---`Marginal-NCQR`, `Pre-Mondrian-NCQR` (pre-decision covariate stratification), and `CovShift-WCP` (importance-weighted conformal prediction following Tibshirani et al., 2019, using clipped logistic density ratios)---and three calibration-side branch-aware methods---`Scalar-Branch-Union` (Proposition~2), `BS-NCQR-Union` (Proposition~3(a)), and `CG-BAN-COPE` (Proposition~3(b), primary $\alpha_{\mathrm{gate}}=0.02$, $\alpha_{\mathrm{cal}}=0.08$). Four independent testbeds span the predictability spectrum without test-set tuning:
1. **Scaled AMM branch study:** 1,024 disjoint seeds each for train, calibration, and test (one freeze-to-OPEN event per seed, yielding $n_{B=1}\ge 233$ in every $\tau=2$ and $\tau=81$ calibration/test split for Wide Rebalance 2% and Narrow Rebalance 1%), plus cross-duration transfer ($\tau=81\to 2$).
2. **Gymnasium nonlinear sensor-POMDPs (`Pendulum-v1` and `Acrobot-v1`):** native bounded 100-step environments (no early termination) with normal (steps 0--49), AR(1)-degraded (steps 50--64), stale-outage (steps 65--74), and recovery (steps 75--99) sensor schedules. Target neural policies are pre-trained on an independent clean seed; behavior policies act on noisy beliefs with 30% exploration. Pre-decision features use strictly steps 0--74 of the behavior log; an end-to-end perturbation test verifies bit-identical features after changing all later observations, actions, and rewards. The target $Y$ is the target policy's mean recovery return on steps 75--99 under paired same-seed rollouts, and $B=1$ marks high-stress recovery onset at step 75 (threshold fixed at the training 75th percentile; train/cal/test $=1{,}000/500/500$). Behavior and target rollouts of the same seed deliberately share the sensor-noise stream and environment reset (common random numbers, not test-label access). The Gymnasium and AUC-study test-$Y$ checks are API-level isolation validations because `predict` and `calibrate` accept no test outcomes or test branch labels; the core neural self-test separately reruns the complete fit--calibrate--predict pipeline after test-label mutation.
3. **Controlled synthetic AUC phase-transition sweep:** six signal levels $\beta\in\{0,0.5,1,1.5,2.5,4\}$ in $P(B=1\mid X)=\mathrm{sigmoid}(\beta_0+\beta X_1)$ with exact 20% marginal $B=1$ rate, skewed heteroscedastic $\mathrm{Gamma}(2)$ residuals, and $3.5\times$ larger branch-$1$ residual scale (train/cal/test $=1{,}000/500/500$ disjoint seeds per level).
4. **Safety and shift ablations:** uninformative random-$\hat p_1$ gating across all four main benchmarks, $\alpha_{\mathrm{gate}}\in\{0.01,0.02,0.03,0.05\}$ sensitivity on frozen networks, and LORO missing-outage shift in both Gymnasium environments.

### 6.3 Metrics and reporting conventions

Coverage is the fraction of test units whose interval contains the realized
reward. The aggregate gap is the test-weighted mean of
$\max(0,0.90-\text{coverage})$ over dense regimes, so a zero is saturated and not
by itself evidence of no under-coverage. Widths are mean interval widths; width
ratios are union width over marginal width unless stated otherwise (in L0, Appendix Table~B5, Panel~A, width ratios are relative to the naive-global baseline; in Section~7.5, width ratios relative to `Marginal-NCQR`, `Scalar-Branch-Union`, and `BS-NCQR-Union` are labeled explicitly). Binomial
standard errors treat rows or events as independent and are lower bounds.
In the five-seed neural benchmarks (Section~7.5), all five training seeds share one fixed calibration set $D_{\mathrm{cal}}$ and one fixed test set; only neural initialization and optimization vary. Reported coverages and widths are means across those five fits on the fixed test set, conditional on a single calibration realization. Proposition~3(b) is instead a marginal guarantee over $(D_{\mathrm{train}},D_{\mathrm{cal}},X_{\mathrm{test}},Y_{\mathrm{test}})$. Pooled Wilson intervals in Appendix Tables~B15--B17 are repeated-fit descriptive intervals, not confidence intervals over independent calibration or dataset replicates.
Paired comparisons use path-level bootstrap 95% intervals. The nominal level is
90% ($\alpha=0.10$); 95% intervals are a separate object and are labeled as such.
Branch cells with 24 events are read for direction only. Positive results are
consistency checks within the same parameter family, not claims of universal empirical superiority.
The inline result summaries and Appendix Tables~B1--B5 and B7--B17 are generated by
the scripts and inputs listed in Appendix~C; Appendix Table~B6 is hand-authored.

## 7 Results

We report results by research question. Unless stated otherwise, the nominal
level is 90% ($\alpha=0.10$), and intervals in brackets are 95% confidence
intervals for a coverage proportion, not prediction intervals. In every
multi-series panel, color is redundant with marker shape or line style, and
the legend names each series.

### 7.1 Row-level coverage (L0)

A naive-global split-conformal pipeline under-covers held-out WEEKEND at 0.8626 (row-level binomial interval [0.8604, 0.8648], a lower bound on cluster uncertainty given autocorrelation across 32 shared seeds), against 0.8997 for an i.i.d. random split. The under-coverage persists across all four windows (0.8467--0.8782) and three of the six logging strategies (Passive Narrow 0.680, Threshold 2% 0.776, Stochastic 5% 0.827), while the other three strategies exceed nominal 0.90 (Passive Wide 0.929, Periodic 24 h 0.965, Exit Freeze 50 0.999). A max fallback from the other regimes restores WEEKEND coverage to 0.9020 at $1.31\times$ the naive-global width; the two-class similarity fallback gives 0.9033 for OPEN and 0.9055 for EXTENDED at $0.83\times$ and $0.79\times$ naive-global width.

The held-out regime contributes no calibration rows, so L0 is a fallback consistency check, not within-regime calibration or evidence of superiority. The harder failures occur at trajectory and branch levels. Figure~3 reports the regime and strategy details.

[Figure 3 about here: `paper/figures/nn/fig3-l0-coverage.pdf`. Caption: Panel (a), held-out-regime row-level coverage for the naive-global and Mondrian rules, with dots as point estimates and 95% binomial whiskers. Panel (b), naive-global coverage across logging strategies only, with no Mondrian series and no whiskers. OP, EX, WK, HO, and HA abbreviate OPEN, EXTENDED, WEEKEND, HOLIDAY, and HALT; E50, PN, T2, S5, PW, and P24 abbreviate the six logging strategies (Exit Freeze 50, Passive Narrow, Threshold 2%, Stochastic 5%, Passive Wide, and Periodic 24 h). Nominal coverage is 90% ($\alpha=0.10$).]

### 7.2 Trajectory and regime coverage (L1)

**Plug-in intervals.** The naive Gaussian full-window interval covers 0.666 (Wide) and 0.670 (Narrow), against nominal 0.90. The identified G0 diagnostic pipeline improves this to 0.844 (Wide) and 0.836 (Narrow), still below nominal. Under the G0 model with 32 rollouts per path, the Gaussian plug-in interval still under-covers, consistent with non-Gaussian path-functional tails alongside finite-draw and parameter-estimation error.

**Recovery and hard boundaries.** Conformalizing the same predictions restores full-window within-window coverage to 0.895--0.930 and regime within-regime coverage to 0.892--0.908. Under LORO calibration, raw scores fall to 0.867--0.880; EXTENDED remains below nominal at 0.666--0.803 (studentized) and 0.576--0.740 (CQR), while width ratios stay near one. Within these tested score rules, evaluation-regime calibration data---rather than switching among these tested score rules under pooled LORO calibration---are the limiting resource (although a score choice that lowers score-distribution shift $\kappa$ can narrow the deficit).

Paired path-bootstrap intervals (resampling 512 paths across 128 seed clusters) show no uniform conformal advantage for identified over naive pipelines: all full-window score differences include zero, although regime-level CQR differences are positive and plug-in differences are large. Thus identification substantially improves plug-in coverage but yields little uniform coverage advantage after conformalization. Figure~4 reports the EXTENDED collapse and these comparisons.

[Figure 4 about here: `paper/figures/nn/fig4-l1-boundary.pdf`. Caption: Panel (a), LORO coverage for the Wide identified model by score; dots are point estimates and whiskers are 95% binomial intervals. Panel (b), identified-minus-naive coverage differences in percentage points (pp) at the regime level with 95% path-bootstrap intervals; W and N denote the Wide and Narrow policies, and Stud, CQR, and plug denote the studentized, CQR, and plug-in scores. OP, EX, WK, HO, and HA abbreviate OPEN, EXTENDED, WEEKEND, HOLIDAY, and HALT. Nominal coverage is 90% ($\alpha=0.10$).]

### 7.3 Post-decision branch coverage (L2)

Branch conditioning is a separate axis. In the Wide $\tau=2$ event study, the
marginal pipeline covers the hold branch at 0.971 ($n=104$) but the rebalance
branch at 0.667 ($n=24$); overall marginal coverage is 0.914. At $\hat q_b=24/128$ and the measured overall coverage 0.914, the trivial bound is 0.542, so the
observed branch coverage is above the worst-case floor but far below nominal.

The small-sample caveat is quantitative. Cell-wise Wilson 95% intervals (treating the 128 path events across 32 seeds as independent) are
[0.919, 0.990] on hold and [0.467, 0.820] on rebalance; the rebalance interval
is 0.35 wide and lies entirely below 0.90. The deficit is directionally clear,
but its magnitude is not pinned down; Appendix Table~B12 (Panel~D) reports
all three scores.

The calibration-side branch-union threshold $\max(\hat q_{\mathrm{hold}},\hat q_{\mathrm{rebalance}})$ raises
rebalance coverage to 0.958 for the studentized score (raw 0.917, CQR 0.917) and
overall union coverage to 0.992, at overall width ratios $3.97\times$, $3.96\times$, and $3.37\times$;
the hold union is 1.000 in all three rows. At $n=24$ the studentized rebalance
union interval [0.798, 0.993] contains 0.90, so union coverage is compatible with
nominal but does not establish it. Union coverage dominates marginal coverage in
56/56 method-by-direction blocks and 112/112 cells; Appendix Table~B12
(Panel~B) reports the taxonomy, showing that branch-union often spends width on a
branch that was already covered.

Pre-decision Mondrian cannot substitute for the post-decision label. Post-rebalance coverage under two pre-decision Mondrian stratifications (by onset action and onset side; Appendix Table~B12, Panel~C) ranges from
0.583 to 0.708 across the 12 cells (three seeds, two scores, two
stratifications), against 0.971 on hold and 0.667 on rebalance in the
unstratified pipeline. The branch label is not in the pre-decision
$\sigma$-field, exactly as Theorem~3 states.

Cross-event transfer is also only partial. Under $\tau=81\to2$ transfer, marginal Wide rebalance coverage is unchanged from the within-$\tau=2$ block at 0.667 (studentized) and 0.750 (CQR). Within the transfer block, branch-union raises these marginal values only to 0.750 and 0.875, respectively (width $1.27\times$ and $1.67\times$, both `ambiguous` because the 95% gain interval includes zero; Appendix Table~B12, Panel~B). At $n=24$ the confidence intervals remain wide, and neither union point estimate clears nominal 0.90. Figure~5 shows the branch dots and the union-dominance scatter.

[Figure 5 about here: `paper/figures/nn/fig5-l2-branches.pdf`. Caption: Panel (a), Wide $\tau=2$ branch coverage by score; `Rebal. union` is the rebalance-branch union coverage, while hold union equals 1.000 for all three scores (not shown). Dots are point estimates, the three ticks are the empirical trivial floors (Raw/Stud/CQR), and the gray line is nominal 0.90 ($\alpha=0.10$). Panel (b), marginal versus union coverage for all 112 branch cells; every cell lies on or above the diagonal. The table view is in Appendix Table~B12.]

### 7.4 Cross-environment confirmation in the linear-Gaussian sensor-POMDP

We next test the branch gap and recovery in the 48-step linear-Gaussian
sensor-POMDP of Section~6.2 (normal, degraded, and outage observations; eight logging
burn-in steps; known versus fitted rollout transitions; 128 calibration and 128
evaluation paths; 64 rollouts per model and path). True latent states generate the
truth return but never enter the estimators; Appendix Table~B7 reports the
protocol. Action realizations follow each simulated observation history, so the
comparison isolates predictive transition misspecification. Descriptive mean
absolute realized-return prediction error (MAE), without paired intervals, is 4.805
(identified transition) versus 5.850 (fitted transition).
Identified raw within-regime coverage is 0.938 (SE 0.021) on normal and 0.859
(SE 0.031) on each of degraded and outage, differences treated as sampling
variation. LORO outage coverage is 0.758 (SE 0.038) for identified transition
and 0.812 (SE 0.034) for fitted transition. Neither descriptive comparison
supports uniform superiority, and the missing-regime boundary persists in both.

The post-decision result also replicates for the identified raw score. Calibration
has 43 intervention events among 128 paths; evaluation has 39 among 128, with the
other 89 in the no-intervention branch. Marginal calibration covers 0.692
(SE 0.074) of the intervention branch and 0.966 (SE 0.019) of the no-intervention
branch; pre-decision stratification leaves the intervention branch at 0.692.
Branch-union raises intervention-branch coverage to 0.897 (SE 0.049) at $1.89\times$
the marginal width, with overall coverage 0.953 and no-intervention coverage
0.978 indicating over-coverage on the other branch. Thus the branch gap permitted by Theorem~3 and the
recovery mechanism of Proposition~2 are also reproduced
in this second synthetic environment (Figure~7).

[Figure 7 about here: `paper/figures/nn/fig7-general-pomdp.pdf`. Caption: Second synthetic sensor-POMDP testbed. K and F denote Known and Fitted (identified and fitted) transition. Panel (a), return-prediction MAE. Panel (b), raw LORO coverage by regime. Panel (c), identified-transition raw intervention-branch coverage under marginal, pre-decision, and branch-union calibration; the error bars in panels (b) and (c) are 95% binomial intervals. Gray lines mark nominal 0.90 coverage; the gray annotation in panel (c) gives the branch-union width relative to the marginal width ($1.89\times$). Horizontal-axis codes: K/F = Known/Fitted, N/D/O = normal/degraded/outage, M/P/U = marginal/pre-decision/branch-union.]

### 7.5 Conformal-gated neural OPE across predictability regimes (`CG-BAN-COPE`)

Sections~7.3 and 7.4 establish that scalar branch-union restores rare-branch coverage at substantial width inflation ($1.89\times$ to $3.97\times$). We now evaluate `CG-BAN-COPE` (Algorithm~1 and Proposition~3) against five baselines across three independent control/AMM environments and a six-level controlled predictability sweep. Table~5 summarizes the three main benchmarks; full five-seed Wilson intervals, `AMM Narrow`, $\alpha_{\mathrm{gate}}$ sensitivity, random-$\hat p_1$ ablations, LORO shift, cross-duration transfer, and the complete six-level synthetic sweep appear in Appendix Tables~B15--B17.

**Table 5 Six-method neural conformal OPE across predictability regimes (five-seed means, $\alpha=0.10$, primary $\alpha_{\mathrm{gate}}=0.02$)**

| Benchmark (test AUC) | Method | $B_0$ cov. | $B_1$ cov. | Mean width | Width / Scalar | Width / BS | Gate ($B_0$ / $B_1$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Pendulum-v1` (0.959) | Marginal-NCQR | 0.901 | 0.829 | 0.650 | 0.384 | 0.334 | -- |
| `Pendulum-v1` (0.959) | Pre-Mondrian-NCQR | 0.905 | 0.835 | 0.663 | 0.392 | 0.341 | -- |
| `Pendulum-v1` (0.959) | CovShift-WCP | 0.902 | 0.829 | 0.651 | 0.385 | 0.335 | -- |
| `Pendulum-v1` (0.959) | Scalar-Branch-Union | 0.997 | 0.869 | 1.692 | 1.000 | 0.870 | -- |
| `Pendulum-v1` (0.959) | BS-NCQR-Union | 0.933 | 0.911 | 1.944 | 1.149 | 1.000 | -- |
| `Pendulum-v1` (0.959) | **CG-BAN-COPE** | **0.888** | **0.904** | **0.757** | **0.447** | **0.389** | **0.182 / 0.985** |
| Scaled `AMM Wide` $\tau=2$ (0.589) | Marginal-NCQR | 0.950 | 0.806 | 0.00133 | 0.515 | 0.616 | -- |
| Scaled `AMM Wide` $\tau=2$ (0.589) | Pre-Mondrian-NCQR | 0.951 | 0.806 | 0.00134 | 0.518 | 0.619 | -- |
| Scaled `AMM Wide` $\tau=2$ (0.589) | CovShift-WCP | 0.951 | 0.806 | 0.00133 | 0.516 | 0.617 | -- |
| Scaled `AMM Wide` $\tau=2$ (0.589) | Scalar-Branch-Union | 0.995 | 0.918 | 0.00258 | 1.000 | 1.196 | -- |
| Scaled `AMM Wide` $\tau=2$ (0.589) | BS-NCQR-Union | 0.957 | 0.939 | 0.00216 | 0.836 | 1.000 | -- |
| Scaled `AMM Wide` $\tau=2$ (0.589) | **CG-BAN-COPE** | **0.955** | **0.918** | **0.00218** | **0.844** | **1.009** | **0.980 / 0.968** |
| `Acrobot-v1` (0.575) | Marginal-NCQR | 0.896 | 0.927 | 1.234 | 0.777 | 0.825 | -- |
| `Acrobot-v1` (0.575) | Pre-Mondrian-NCQR | 0.901 | 0.930 | 1.235 | 0.778 | 0.826 | -- |
| `Acrobot-v1` (0.575) | CovShift-WCP | 0.896 | 0.926 | 1.227 | 0.773 | 0.821 | -- |
| `Acrobot-v1` (0.575) | Scalar-Branch-Union | 0.920 | 0.906 | 1.588 | 1.000 | 1.062 | -- |
| `Acrobot-v1` (0.575) | BS-NCQR-Union | 0.961 | 0.982 | 1.496 | 0.942 | 1.000 | -- |
| `Acrobot-v1` (0.575) | **CG-BAN-COPE** | **0.963** | **0.983** | **1.548** | **0.975** | **1.035** | **0.986 / 0.988** |

**High pre-decision predictability (`Pendulum-v1`, test AUC 0.959).** All three branch-blind baselines under-cover the high-stress recovery branch $B=1$ (`Marginal-NCQR` 0.829, `Pre-Mondrian-NCQR` 0.835, `CovShift-WCP` 0.829; descriptive five-seed repeated-fit 95% Wilson intervals [0.798, 0.855], [0.804, 0.861], and [0.798, 0.855], respectively, on $n_{B=1}=133$ test episodes). Ungated `BS-NCQR-Union` restores $B=1$ coverage to 0.911 at $2.99\times$ the marginal width (1.944 versus 0.650). Because pre-decision trajectory features strongly separate the lower tail of $B=1$ from $B=0$, `CG-BAN-COPE` opens the gate on 98.5% of $B=1$ episodes but only 18.2% of $B=0$ episodes ($\hat\tau_1=0.00082$). It achieves five-seed mean coverage 0.904 on $B=1$ (descriptive repeated-fit Wilson interval [0.879, 0.924]) and 0.888 on $B=0$ (descriptive repeated-fit Wilson interval [0.873, 0.902]) while reducing mean interval width by **55.3%** relative to `Scalar-Branch-Union` ($0.447\times$) and **61.1%** relative to `BS-NCQR-Union` ($0.389\times$), at $1.165\times$ the `Marginal-NCQR` width (0.757 versus 0.650). The $B=0$ mean is below nominal 0.90 at the primary budget and ranges from 0.884 to 0.894 across all four gate budgets. Across the five fits, $B=1$ coverage ranges from 0.872 to 0.932 (SD 0.022). These realized values are conditional on the shared calibration and test sets, unlike the marginal guarantee in Proposition~3(b).

**Low pre-decision predictability (scaled `AMM Wide`, test AUC 0.589; `AMM Narrow`, test AUC 0.547).** Scaling the AMM event study to 1,024 disjoint seeds per split ($n_{B=1}=233$ in Wide test) substantially reduces small-sample uncertainty relative to Section~7.3: all three branch-blind baselines again fail on Wide $B=1$ at 0.806 (descriptive five-seed repeated-fit Wilson interval [0.782, 0.828]). However, pre-decision features weakly predict post-open rebalancing ($\mathrm{AUC}_{\mathrm{test}}=0.589$), so `CG-BAN-COPE` automatically keeps the gate open on 97.7% of test points (98.0% on $B=0$, 96.8% on $B=1$), degrading smoothly toward the $\alpha_{\mathrm{cal}}$-conservative full branch-union, consistent with the graceful-degradation behavior of Proposition~3(c). It preserves $B=1$ coverage 0.918 and $B=0$ coverage 0.955 while cutting width 15.6% relative to `Scalar-Branch-Union` ($0.844\times$) via branch-specific quantile networks, with essentially no gating gain over `BS-NCQR-Union` ($1.009\times$). In `AMM Narrow` ($\tau=2$, $n_{B=1}=516$; Appendix Table~B15), branch-blind baselines reach nominal on $B=1$ (0.901; descriptive interval [0.889, 0.912] straddles 0.90), illustrating that Theorem~3's worst-case gap does not bind in every policy; `CG-BAN-COPE` maintains 0.955 ($B=1$) and 0.967 ($B=0$) at $0.985\times$ `Scalar-Branch-Union` width (98.1% gate).

**Bounded nonlinear control negative benchmark (`Acrobot-v1`, test AUC 0.575).** Adding a second native bounded nonlinear control benchmark, `Acrobot-v1` ($n_{B=1}=132$), tests whether bounded nonlinear control automatically reproduces both the branch-blind deficit and gating savings. It does not: branch-blind baselines already cover $B=1$ at 0.926--0.930, and low pre-decision predictability ($\mathrm{AUC}_{\mathrm{test}}=0.575$) holds the gate open on 98.6% of inputs (`CG-BAN-COPE` coverage 0.963 on $B=0$ and 0.983 on $B=1$, width $0.975\times$ `Scalar-Branch-Union` and $1.035\times$ `BS-NCQR-Union`). Figure~8 visualizes all three benchmarks side by side.

[Figure 8 about here: `paper/figures/nn/fig8-cg-ban-cope-benchmarks.pdf`. Caption: Six-method neural conformal OPE comparison across `Pendulum-v1` (high predictability, test AUC 0.959), scaled `AMM Wide` ($\tau=2$, low predictability, test AUC 0.589), and `Acrobot-v1` (bounded nonlinear control negative benchmark, test AUC 0.575). Panel (a), $B=1$ branch coverage with 95% descriptive repeated-fit Wilson intervals and nominal 0.90 reference line. Panel (b), `CG-BAN-COPE` mean interval width relative to `Scalar-Branch-Union`. Panel (c), `Pendulum-v1` sensitivity across gate budgets $\alpha_{\mathrm{gate}}\in\{0.01,0.02,0.03,0.05\}$ and uninformative random-$\hat p_1$ gating (`Rand.`): the left blue axis shows $B=1$ coverage with a 0.90 dashed reference, and the right orange axis shows width relative to `Scalar-Branch-Union` with a 1.00 dash-dot reference.]

**Controlled synthetic AUC phase-transition sweep.** To isolate predictability from environment dynamics, Figure~9 (and Appendix Table~B16) sweeps $\beta\in\{0,0.5,1,1.5,2.5,4\}$ ($\mathrm{AUC}_{\mathrm{test}}: 0.524\to 0.936$) at fixed 20% $B=1$ rate and $3.5\times$ branch-$1$ residual scale. `Marginal-NCQR` under-covers $B=1$ across every level (0.673--0.830), whereas `BS-NCQR-Union` (0.916--0.960) and `CG-BAN-COPE` (0.927--0.956 on $B=1$, 0.933--0.987 on $B=0$) maintain coverage everywhere. In the low-to-moderate predictability regime ($\beta\le 1.5$, $\mathrm{AUC}_{\mathrm{test}}\le 0.799$), gate activation remains high (83.7%--98.7% on $B=0$) and `CG-BAN-COPE` offers no consistent width reduction over `BS-NCQR-Union` (0.993--1.043, with non-monotonic gate movement at $\beta=1.5$ consistent with finite calibration-quantile and neural-training variability). Once predictability enters the high-AUC regime ($\beta=2.5$ and $4$, $\mathrm{AUC}_{\mathrm{test}}=0.890$ and $0.936$), $B=0$ gate activation drops to 56.1% and 45.5% while $B=1$ gating stays at 96.2% and 96.7%, reducing width by **42.0% and 46.1%** relative to `Scalar-Branch-Union` ($0.580\times$ and $0.539\times$) and **8.5% and 17.0%** relative to `BS-NCQR-Union` ($0.915\times$ and $0.830\times$). Overlaying `AMM Wide`, `Acrobot-v1`, and `Pendulum-v1` onto the same AUC axis is consistent with pre-decision predictability---given nontrivial branch-width asymmetry and rare-branch structure---driving whether conformal gating yields large selective width reductions in these benchmarks.

[Figure 9 about here: `paper/figures/nn/fig9-auc-phase-transition.pdf`. Caption: Controlled synthetic predictability sweep ($\beta\in\{0,0.5,1,1.5,2.5,4\}$, test AUC $0.524\to 0.936$) with the three independent benchmarks (`Acrobot-v1`, `AMM Wide`, and `Pendulum-v1`) overlaid on the same AUC axis. Panel (a), `CG-BAN-COPE` width ratios (`CG / Scalar` and `CG / BS`) and $B=0$ gate activation across the synthetic sweep, with colored markers showing `CG / Scalar` width ratios for the three independent benchmarks. Panel (b), $B=1$ coverage for `Marginal-NCQR` versus $B=0$ and $B=1$ coverage for `CG-BAN-COPE` across the synthetic sweep against nominal 0.90.]

**Uninformative random-$\hat p_1$ safety, $\alpha_{\mathrm{gate}}$ sensitivity, and OOD negative results (Appendix Table~B16, Panel~B, and Appendix Table~B17).** Three diagnostics empirically test key operating boundaries of Proposition~3:
1. *Uninformative random-$\hat p_1$ ablation:* replacing $\hat p_1(X)$ with i.i.d. uniform noise ($\mathrm{AUC}\approx 0.478$--$0.521$) across `AMM Wide`, `AMM Narrow`, `Pendulum-v1`, and `Acrobot-v1` causes the gate to open on 97.7%--98.7% of inputs; `CG-BAN-COPE` $B=1$ coverage stays at 0.925, 0.957, 0.908, and 0.983, respectively (zero collapse), and `Pendulum-v1` width reverts to the `BS-NCQR-Union` level (1.944; marginally above 1.94428), confirming that the 55.3%--61.1% width reduction stems genuinely from the informative classifier.
2. *$\alpha_{\mathrm{gate}}$ budget sensitivity:* varying $\alpha_{\mathrm{gate}}\in\{0.01,0.02,0.03,0.05\}$ on frozen networks trades gate selectivity against $B=1$ calibration budget smoothly in `Pendulum-v1` (width 0.833 $\to$ 0.751--0.759, gate 45.5% $\to$ 36.4%, with $B=0$ dipping slightly to 0.884 at 0.05). The low-AUC controls also change materially at the largest budget: `Acrobot-v1` width relative to `Scalar-Branch-Union` rises from 0.963 to 1.038 as overall gate activation falls from 99.5% to 90.0%, while `AMM Narrow` $B_1$ coverage decreases from 0.967 to 0.922.
3. *OOD negative results:* `CG-BAN-COPE` relies on within-branch exchangeability and does **not** solve distribution shift. Under LORO missing-outage shift (train/cal without outage, test with outage), all finite-interval methods severely under-cover $B=1$ in both `Pendulum-v1` (`Marginal` 0.002, `Scalar` 0.081, `BS` 0.645, `CG` 0.707, with $n_1=19$ forcing $\hat\tau_1=-\infty$, combining OOD shift with small calibration branch support) and `Acrobot-v1` (`Marginal` 0.462, `Scalar` 0.526, `BS` 0.558, `CG` 0.620). Infinite intervals are not unique to `CovShift-WCP`: `Pre-Mondrian-NCQR` also returns $+\infty$ on 1,200 of 2,500 `Pendulum-v1` test evaluations ($B_1=0.543$), while clipped-logistic `CovShift-WCP` returns $+\infty$ on all 2,500. The domain-classifier AUC and density-ratio weights are in-sample fits, so these $+\infty$ outcomes are implementation-dependent rather than a necessary property of weighted conformal prediction. In `Acrobot-v1` LORO, half of the `Pre-Mondrian-NCQR` test points fall back to the marginal radius because their pre-group is absent from calibration. Likewise, in scaled AMM cross-duration transfer ($\tau=81\to 2$), every finite-interval method under-covers `Wide` ($B=1$: 0.655--0.822), over-covers `Narrow` ($B=1$: 0.967--0.998 except `Scalar` 0.868), and `CovShift-WCP` outputs $+\infty$ on 5,120/5,120 evaluations. This is a single confounded (duration, scale, prevalence, and covariate-support) shift, not an isolated duration effect: from calibration to test, Wide $y_{\mathrm{sd}}$ contracts 15.9-fold (Narrow 10.0-fold), Wide $y_{\mathrm{mean}}$ flips from $+0.00883$ to $-0.00011$, Wide rebalance prevalence shifts from 0.762 to 0.228 (Narrow 0.881 to 0.504), and the model input $\mathtt{event\_duration\_over\_81}$ moves from 1.000 to 0.025, outside its training support. These negative results reinforce the independence of regime-shift and branch-conditioning only at the level of their failure mechanisms.

### 7.6 Observation-map identification (L3)

The observable-only procedure estimates $\phi_{\mathrm{stale}}$, $\sigma_{\mathrm{stale}}$, and $\sigma_{\mathrm{ext}}$ close to their generating values, but $\sigma_o$ and $\phi_{\mathrm{ext}}$ remain weakly identified. The main $\phi_{\mathrm{ext}}$ estimate is 0.7741 (truth 0.8), with a 90% bootstrap interval [0.7480, 0.7930]; trimming moves the estimate from 0.7481 to 0.8455. Because the threshold is chosen, this is a specification-specific interval, not a uniform confidence statement.

Coverage is nevertheless stable across the true-$S$ G0 diagnostic and four observable-$h$ specifications: pooled $G$ coverage varies by at most 0.6 percentage points (pp) for Wide and 0.4 pp for Narrow; for identified raw, the largest per-regime five-specification spread is 1.6 pp (Narrow, EXTENDED), while across all conformal score and pipeline combinations the largest per-regime spread is 2.7 pp (identified studentized, Wide, OPEN). Within this five-specification curve in the controlled environment, pooled coverage is insensitive to replacing the G0 diagnostic $h$ with observable-only $h$ estimates, although this is a specification-curve robustness check rather than a general invariance guarantee under arbitrary $h$ misspecification, and the weakly identified parameters remain a boundary. Figure~6 and Appendix Table~B13 give the full specification curve.

[Figure 6 about here: `paper/figures/nn/fig6-l3-h.pdf`. Caption: Panels (a) and (b) vary the $h$ specification; dots are point estimates, the whisker on the main row is the 90% bootstrap interval, and the gray line is the simulator truth. These $h$ estimates are common to both the Wide and Narrow policies (the Wide/Narrow legend applies only to panel (c)). Panel (c) is the change in $G$ coverage relative to the true-$S$ G0 row (pp); nominal coverage is 90% ($\alpha=0.10$), and no 95% interval is attached to individual cells. Horizontal-axis codes: 3/2.5/4 = trim threshold $z$, S = OPEN-SD volatility, U = unmasked MLE; U appears only in panels (a)--(b), not in the coverage re-run in panel (c).]

### 7.7 Stress and misspecification robustness

The Markov unfreeze-jump stress variant exhibits a qualitative correspondence with the cross-event non-identification boundary of Theorem~4 (whose exact non-Markov Brownian-bridge construction is tested in the bridge stress below and Appendix Table~B2). With $\gamma=4$, open-only calibration covers 0.864 (oracle) and 0.843 (estimated), whereas cross-event calibration reaches 0.902 and 0.902 at $1.10\times$ and $1.16\times$ width. The $\gamma=0$ placebo gives 0.906/0.895 and 0.901/0.900, with no false positive. The OPEN-to-OPEN one-step kernel is $\gamma$-free by construction, whereas the unfreeze $z^2$ variance ratio is 1.233 with paired path-permutation $p=0.0005$: the signal is cross-event variation, not open increments.

The full stress-test table is provided in Appendix Table~B10 of the Supplementary Material.

**Non-Markov bridge.** Appendix Table~B2 replaces the jump with the bridge law of Theorem~4. In the $\nu_{\mathrm{mult}}=0.6$ world, open-only calibration covers 0.818 (oracle) and 0.806 (estimated), while cross-event calibration reaches 0.900 and 0.900 at $1.27\times$ and $1.32\times$ width. Same-endpoint observed paths remain bit-identical under $\nu$ and $2\nu$ despite a latent QV ratio of 3.85. Cross-event calibration therefore recovers marginal coverage, not coverage conditional on the latent bridge state.

**Misspecification suite.** Appendix Table~B4 perturbs observation-noise memory, jump tails, regime labels, and a hidden stale state. Identified bias stays within absolute value 0.0053, and identified plug-in $G$ coverage stays at 0.822--0.861 against 0.621--0.723 naive. In contrast, the conformal component is fragile: full-window differences are not uniformly positive, the small identified-versus-naive studentized regime-level edge does not survive 15% regime-label noise (Appendix Table~B4, Panel~C; CQR is not included in the misspecification suite), and no perturbation repairs LORO coverage (identified 0.861--0.875, naive 0.872--0.884). Thus identification robustly helps bias and plug-in coverage, whereas the small identified-versus-naive studentized regime-level edge does not survive 15% regime-label noise and no perturbation removes the LORO boundary.

The suite uses one perturbation magnitude per class and the same 128 + 128 seeds, so it supports these four departures rather than a dose-response map.

### 7.8 Semi-synthetic calibration

The semi-synthetic calibration (2025-10-22 to 2026-10-21 hourly bars and Chainlink 24/5 feeds) anchors scales rather than reproducing a market. Mean reversion and jump frequency bracket the simulator, while its volatility is deliberately at the high end. The measured SD of weekend and holiday gaps is 0.26--0.40 of the continuous-diffusion scale and 0.54--0.95 of the $\gamma=4$ jump-only scale, so the stress is conservative in standard-deviation scale relative to the four feeds. This does not independently validate $h$, the exact freeze duration, or the policy family; it establishes that the synthetic scales are of the right order.

### 7.9 Real-path usage check in a liquid-regime case

This **post-hoc, regime-conditional case** tests the pipeline on observed pool paths. After inspecting month-level liveness, we selected the 2026-07-01 to 2026-10-20 liquid-regime window comprising 48 candidate symbol-events (16 independent calendar freeze episodes across three Ethereum Ondo pools: `TSLAon`, `SPYon`, and `NVDAon`, hereafter referred to by ticker when unambiguous). Fifteen candidate symbol-events failed the 2 h availability and boundary-basis filter (the A-layer availability criterion): 12 NVDAon events had no swap during the freeze window, one NVDAon event failed the $>10\%$ boundary-basis filter ($-23.06\%$), and one SPYon and one TSLAon event had no swap within 2 h post-open. Replaying the two target policies on the remaining 33 A-layer symbol-events (68.8%: 15 TSLAon, 15 SPYon, 3 NVDAon; 16 economically thin and 17 non-thin) covers 16 independent freeze episodes (14 weekend, two holiday). Because multiple symbols share the same calendar freeze dates, cross-symbol clustering caps the effective independent sample size at 16 episodes in the main case (and 32 in the nine-month rerun). Selection into the replayable subset favors active trading episodes and induces selection effects, and small per-symbol and per-branch cells ($n\in\{3,4,7,14,15\}$) are read as directional diagnostics rather than precision estimates. The larger nine-month audit fails the pre-registered G1-R availability gate (53/109, 48.6%), so this is a replayable liquid-regime subset, not a representative market sample.

**Data and protocol.** Truth is deterministic target-policy replay with $P$-marked fee income, change in IL at the observed price, and gas/slippage costs. One observed realization identifies neither a deployed-policy counterfactual nor price impact. The identified pipeline uses regime-dependent volatility and a stale anchor; the naive pipeline treats the observed price as a random walk. We use leave-one-freeze-episode-out split conformal at $\alpha=0.10$, with raw, studentized, and CQR scores (Appendix Table~B9, Panels~B and D). Observation-map parameters are fitted once on all events; episode folds recalibrate only the conformal radius. Full data and model specifications are in Appendix Tables~B9 and B14.

**Coverage and width.** At nominal 0.90, both pipelines cover 30 of 33 events (0.909) across all five targets. At equal coverage, the identified freeze interval is $3.30\times10^{-4}$ wide versus $1.91\times10^{-3}$ naive (ratio 0.17), with a 7.8-fold reduction in MAE. Aggregate event intervals are not sharper: width is $4.02\times10^{-3}$ versus $4.14\times10^{-3}$ (ratio 0.97), and identified MAE is $1.05\times10^{-3}$ versus $0.95\times10^{-3}$ naive ($0.000955$ to six decimal places, $0.0009546$ to seven decimal places; Appendix Table~B9, Panel~B). Within this liquid-regime calibration window (with in-sample $h$ estimation), the observation map sharpens the freeze interval but not the aggregate event interval. The three uncovered total-window events are all TSLAon; identified covers all four holiday freeze symbol-events versus two of four naive (across only two independent holiday episodes).

**Branch diagnostics.** The Wide policy has only seven of 33 post-open rebalances, below the nine calibration events needed for a finite 90% branch interval, so its finite-sample 90% branch-union interval is infinite (underpowered calibration support, $\hat q_b=\infty$). The Narrow policy has 14 of 33 post-open rebalances; branch-wise calibration covers 18/19 (0.947) on hold and 13/14 (0.929) on rebalance, while its union interval covers 32/33 (0.970) overall at $1.28\times$ the marginal width (Appendix Table~B9, Panel~E). This mirrors the width/power trade-off in Section~5.2. Because only 33 clustered events are available, training deep neural quantile predictors (`CG-BAN-COPE`) on this real-path subset is unsupported and intentionally omitted.

**Transfer diagnostics.** Raw leave-one-symbol-out coverage on TSLAon is 0.267 for both pipelines, consistent with TSLAon's fee tier and higher volatility placing its reward scale outside the SPYon/NVDAon calibration; however, the small fold counts do not identify the cause of failure. CQR repairs it to 0.933 for both; within-symbol calibration also gives 0.933 macro coverage over SPYon and TSLAon, while NVDAon's three events are too few for a 90% radius. Coverage under the in-sample 2 h $\to$ 24 h shift is 0.879 identified and 0.848 naive. Thus a pooled radius is neither a cross-symbol nor a per-symbol duration guarantee.

**Window sensitivity.** A nine-month rerun over 53 replayable events and 32 freeze episodes retains pooled coverage of 48/53 (0.906) and the freeze-width advantage. It also exposes calibration-window dependence: identified total-window coverage is 17/22 on SPYon, 27/27 on TSLAon, and 4/4 on NVDAon; the post-open width ratio reverses to 1.22. Coverage under the in-sample 2 h $\to$ 24 h shift falls to 0.415 identified versus 0.792 naive, with identified coverage of 1/22 on SPYon, 17/27 on TSLAon, and 4/4 on NVDAon. We therefore treat transfer, thin-event, and width results as diagnostics of the calibration window rather than stable advantages.

**Caveats.** The main case has only three NVDAon events, cross-symbol clustering caps independent episodes at 16, and truth is single-path, model-based replay. The observation map is fitted once on all events rather than by nested cross-validation. Interpretation is limited to this regime-conditional usage case, not a representative market study or causal deployed-policy evaluation.

### 7.10 Answers to Q1--Q3

Appendix Table~B8 summarizes the answers to Q1--Q3. **Q1** (Theorem~1; L3 results): the observation kernels, short-range dynamics, belief, and value are identified under the stated assumptions, with I5/I5′ required only for the non-Markov bridge; $\sigma_o$ and $\phi_{\mathrm{ext}}$ remain weakly identified. **Q2** (L0--L2, linear-Gaussian sensor-POMDP, and `CG-BAN-COPE` neural benchmarks; Sections~5.2, 5.3, and 7.1--7.5; Appendix Tables~B5, B7, B12, and B15--B17): evaluation-regime calibration recovers marginal coverage, calibration-side branch labels recover branch coverage under within-branch exchangeability and sufficient branch calibration support, and `CG-BAN-COPE` substantially reduces the width cost when pre-decision branch predictability is high while gracefully reverting to full union when predictability is low; LORO and cross-duration shifts remain hard boundaries, and the small identified-versus-naive studentized regime-level edge does not survive 15% regime-label noise. **Q3** (Theorems~3 and 4): pre-decision information cannot guarantee post-decision branch coverage for branch-blind, nondegenerate score rules, and observationally equivalent non-Markov models can differ in value when endpoints do not determine the bridge reward (Appendix Table~B2); Appendix Table~B1 retains all three decomposition terms rather than a uniform value-error bound.

---

## 8 Discussion and limitations

### 8.1 Implications for practice

Protocol~1 turns the boundary map into a reusable audit that separates
recoverable coverage from missing support and information limits.

**Protocol 1: Regime-aware OPE coverage audit.**
**Input.** Logged trajectories $\{(P_t,a_t,r_t)\}$ with timestamps and calendar labels; target policy
$\pi$; nominal level $1-\alpha$; a calibration/evaluation split; candidate
observation maps $h_r$.

1. **Support.** State whether the window was pre-registered; if post-hoc, label
   the result descriptive. Tabulate calibration/evaluation events by regime and
   symbol; pre-specify $n_{\min}$; mark under-supported regimes and omit their
   regime-conditional claims. Report LORO coverage per regime.

2. **Observation map.** State which components of $h_r$ are estimated and which
   are fixed; report a specification curve over weakly identified components (in
   this paper, $\sigma_o$, $\phi_{\mathrm{ext}}$, and trimming). If coverage moves, report the
   range, not a single plug-in value.

3. **Coverage, branch timing, and gating predictability.** Report L0 (row), L1 (trajectory), and L2
   (branch) separately, with $n$, coverage, a 95% interval, and width; flag small
   cells (this paper uses $n\leq 24$) as directional. If the branch label is not in
   the pre-decision $\sigma$-field, branch-wise calibration needs calibration-side
   labels and pays a width price (Proposition~2); when calibration support permits neural models, apply `CG-BAN-COPE` (Algorithm~1) with a pre-specified $\alpha_{\mathrm{gate}}$ and report pre-decision test AUC, gate activation by branch, and width ratios against both scalar and ungated neural union.

4. **Identification and report.** For a non-Markov bridge, check cross-event
   variation; when variation is absent, report the identification status explicitly.
   Report the level achieved, calibration support, coverage and width, branch
   gaps, and the $h$ range.

**Stop rules.** Stop and report a negative result if L0 fails, a regime is
unsupported, branch coverage is claimed without branch labels, or a non-Markov
bridge lacks cross-event variation. Do not repair a failed level by pooling.

Protocol~1 makes the achieved level, calibration support, predictability regime, and width inseparable.
The levels are diagnostic, not ordered by repair difficulty: passing L0 does not
imply L1 or L2.

### 8.2 Limitations

**1. Controlled evidence and identification scope.**

The controlled synthetic environment shares the latent law across regimes and
changes only the observation kernel; fees, maximal extractable value,
oracle latency, and cross-venue basis are absent, so it isolates the
observation map rather than live-market magnitudes. In the linear-Gaussian
sensor-POMDP, the identified-transition predictor is treated as the target
setup, while the fitted-transition comparator estimates only its rollout
transition; the shared observation filter means this is not an observation-filter
ablation or a joint-estimation study. While Section~4.1 validates recovery of $\sigma_o$,
$\kappa_{\mathrm{mr}}$, and freeze-condition slopes in a standalone G0 run, the main coverage
experiments hold $\kappa$, $\mu$, and the jump law fixed and treat per-path
$\sigma$ as known (except in the OPEN-$\sigma$ row of Section~7.6); primary L1/L2
tables use the G0 true-$S$ diagnostic $h$, whereas Section~7.6 evaluates observable-only
$h$ sensitivity, and joint estimation of dynamics and observation parameters is
not tested. Moreover, $\phi_{\mathrm{ext}}$ is weakly identified in this design and trimming
range. Theorem~1 and its positive results are within-family identification
statements; the misspecification suite (Section~7.7) probes one perturbation per class,
and the small identified-versus-naive studentized regime-level edge does not survive
15% regime-label noise while the bias and plug-in components do survive.

**2. Estimation-side uncertainty, predictability dependence, and calibration scope.**

Uncertainty in $h$ is not propagated through a joint sampling distribution: L3
varies $h$ after the fact, so the resulting coverage stability is a
specification-curve robustness observation rather than a corollary of Theorem~1(e).
The calendar is shared across calibration and test, so LORO measures regime-shift
robustness rather than extrapolation to a future calendar; regime-aware
calibration repairs marginal coverage only when evaluation-regime calibration
data exist and does not repair all observation-map drift. Logging policies in L0--L3 are
heuristic, and standard observed-reward IPS/DR are unavailable because the reward
contains an unobserved path functional; comparisons are plug-in versus conformal
rather than among IPS/DR estimators. For `CG-BAN-COPE`, Proposition~3 guarantees branch-conditional coverage of at least $1-\alpha$ only under within-branch exchangeability across independent splits and sufficient branch calibration support ($k(n_1,\alpha_{\mathrm{gate}})\le n_1$ and $k(n_1,\alpha_{\mathrm{cal}})\le n_1$ for finite intervals); it fails under OOD regime shift (LORO outage and AMM $\tau=81\to 2$ transfer), and as `AMM Wide` and `Acrobot-v1` demonstrate, selective width savings require lower-tail branch separation at true-positive rate $1-\alpha_{\mathrm{gate}}$ together with nontrivial branch-$1$ width inflation. In addition, L0 rows share 32 seeds across chronological splits with strong within-trajectory autocorrelation, and L1/L2 paths group four calendar windows per seed (128 and 32 seed clusters, respectively), so row- and path-level binomial, Wilson, and path-bootstrap intervals treat windows or rows as independent and are lower bounds on cluster-level uncertainty. In the Gymnasium benchmarks, target returns come from paired same-seed simulator rollouts rather than deployed physical control trials. All five neural fits share the same calibration and test sets, so the repeated-fit Wilson intervals reflect neural training variability conditional on one calibration realization rather than independent dataset replications. Accordingly, Proposition~3(b)'s marginal bound over $(D_{\mathrm{train}},D_{\mathrm{cal}},X_{\mathrm{test}},Y_{\mathrm{test}})$ does not require every realized mean to exceed 0.90: `Pendulum-v1` `CG-BAN-COPE` has $B_0=0.888$ at the primary budget (0.884--0.894 across budgets) and five-fit $B_1$ range 0.872--0.932 (SD 0.022).

**3. Real-path scope.**

The real-path case is a post-hoc,
model-based, calibration-window-specific usage check rather than a
representative market study or a causal deployed-policy evaluation: Section~7.9
reports its sample and model boundaries, in-sample $h$ estimation, cross-symbol clustering, selection effects, and the nine-month
sensitivity, and its 33-event sample size is too small to train neural `CG-BAN-COPE` models. Synthetic conclusions are therefore limited to the controlled
evidence; a larger pre-registered empirical study is required before transfer to
live tokenized equities.

---

## 9 Related work

### 9.1 AMM liquidity provision and loss-versus-rebalancing

The loss-versus-rebalancing literature studies loss relative to a
rebalancing benchmark (Nezlobin and Tassy, 2025; Willetts and Harrington, 2024;
Fukasawa, 2026). Bundi (2026) studies optimal block time for AMM liquidity
providers under jump-diffusion prices. A second line studies liquidity provision
and its management (Cartea et al., 2024; Bergault et al., 2025; Chionas et al.,
2026). Anchuri (2026) studies regime adaptation in mean-reverting markets.
Heimbach et al. (2022) document return dispersion, Amini and
Feinstein (2026) analyze oracle-parametrized constant-function market makers, and
Cha et al. (2026) propose a stale-robust measurement protocol. Our question is
different: what offline evaluation guarantees remain when the observation kernel
is regime-dependent and must be estimated from passive logs?

### 9.2 Off-policy evaluation in partially observed systems

OPE has been studied under several headings (Shi et al., 2022;
Uehara et al., 2023; Zhang and Jiang, 2024, 2025; Kwon et al., 2024; Luo et al.,
2026; van der Laan and Kallus, 2025; Gan et al., 2025). Confounded-POMDP bridge
functions require bridge existence and associated moment conditions; future-dependent
values require proxy informativeness, overlap, and Bellman completeness for their
estimation guarantee. The model-free/model-based separation for history-dependent
target policies is a distinct query-access result and uses observed rewards. A separate line studies offline POMDP learning (Zhu and Lu, 2026) and
model-based bootstrap for controlled Markov chains (Su et al., 2026). Our setting
differs in three respects: the observation map is indexed by the calendar regime,
the reward contains an unobserved path functional, and the target includes
branch-conditional coverage. Theorem~4 shows why proxy-based identification cannot
be presumed in its observationally equivalent freeze class; we do not claim that
model-based estimation is the only possible route.

### 9.3 Conformal prediction under shift and non-exchangeability

Split conformal requires exchangeability (Vovk et al., 2005; Lei et al., 2018).
The general non-exchangeability framework of Barber et al. (2023) contains
Theorem~2A as a sup-CDF specialization; our technical development here focuses on
the estimated-drift PAC form and the four-object separation in Section~4.3. Barber et al. (2021)
show that marginal coverage cannot be upgraded to conditional coverage without
distributional assumptions. A large literature studies conformal prediction under distribution shift and
non-exchangeability (Tibshirani et al., 2019; Ai and Ren, 2024; Xu et al.,
2025; Correia and Louizos, 2025; Aolaritei et al., 2025; Pournaderi, 2026;
Choi, 2026; Wang and Goel, 2026). A separate line studies adaptive conformal
inference (Gibbs and Candès, 2021; Principato and Stoltz, 2025; Lade et al.,
2026), and risk-controlling sets relax coverage to PAC (Bates et al., 2021).
Our shift is in the observation kernel, not the covariate or label
law, and the target is a functional of a latent state. Unlike Barber et al.
(2021), the obstruction in Theorem~3 is the timing of the branch label relative
to the pre-decision $\sigma$-field, not conditional inference in general.
Selection-conditional conformal inference constructs reference sets for
permutation-invariant selection rules (Jin and Ren, 2024). That selection event
is not automatically our post-decision branch: applying the construction requires
its selection/reference-set conditions and does not remove the pre-decision
information limit. Weighted conformal prediction (Tibshirani et al., 2019) corrects covariate shift when likelihood ratios are well-behaved, but our benchmarks confirm that it cannot repair post-decision branch under-coverage. Our clipped-logistic implementation outputs infinite intervals under the evaluated regime-shift support mismatches; `Pre-Mondrian-NCQR` also outputs infinite intervals under `Pendulum-v1` LORO, so this failure is not unique to weighting. `CG-BAN-COPE` instead uses a conformal gate over a pre-decision branch classifier paired with branch-specific neural quantile predictors, achieving finite-sample branch coverage of at least $1-\alpha$ under within-branch exchangeability regardless of classifier calibration while adapting width to lower-tail pre-decision predictability.

### 9.4 Partial-information market making and regime switching

Market-making and execution models with latent liquidity or information
asymmetries have been studied (Chevalier et al., 2024, 2025; Barucci et al.,
2025), as has non-stationarity in reinforcement learning (Akgül et al., 2025).
Our question is whether the observation model is estimable from passive logs
and what coverage remains when it is weakly identified.

### 9.5 Positioning

Our contribution is a calendar-regime observation model, an identification and
impossibility map, a provably valid conformal-gated neural calibration algorithm (`CG-BAN-COPE`), and a four-level diagnostic ladder. One application-side
point of contact is the oracle-parametrized constant-function market maker of
Amini and Feinstein (2026), whose subject is stale-oracle mechanism design.
Appendix Table~B6 places the methodological evaluation objects of the cited literature side by side with our contributions. The timing obstruction is
analogous to selective labels (Lakkaraju et al., 2017), where the outcome label
is observed only for decisions taken. A related line studies human decisions and
machine predictions (Kleinberg et al., 2018). Here the unavailable object is the
branch label in the pre-decision $\sigma$-field.

---

## 10 Conclusion

Theorem~1 identifies policy value under regime-dependent observation, with I5 and I5′ required only for non-Markov freeze bridges, whereas observationally equivalent non-Markov models can differ in value when endpoints do not determine the bridge reward (Theorem~4). Branch-blind marginal coverage does not identify post-decision branch coverage (Theorem~3); under within-branch exchangeability across independent splits, calibration-side labels restore branch coverage at a width price (Proposition~2), and `CG-BAN-COPE` (Algorithm~1 and Proposition~3) guarantees finite-sample coverage of at least $1-\alpha$ on both branches (with finite intervals when branch calibration support is sufficient) regardless of classifier calibration. It cuts width substantially under lower-tail branch separation and branch-$1$ width inflation, and reverts safely to the $\alpha_{\mathrm{cal}}$-conservative full branch-union otherwise. Multi-environment experiments map this transition alongside persistent OOD boundaries, while the post-hoc real-path replay illustrates the protocol within its calibration window. The transferable design rule is to make observation-channel identification, calibration support, gate selectivity, branch coverage, and width joint requirements of neural OPE evaluation.

---

## Open items for Neural Networks submission
- v1.4 is an author-side remediation candidate closing the 2 MAJOR and the MINOR findings of the v1.3 OpenCode seven-part independent review (Scope 3C-1 MAJOR-1/MAJOR-2, Scope 1 stale-version MINOR, Scope 3A-1 `fig9` marker MINORs, Scope 3A-2 duplicate arXiv MINOR, Scope 3B-1 and Scope 3B-2 MINORs), together with a user-approved title update and four-point abstract refinement before Kimi independent review. Items recorded as written exceptions: Scope 3C-2 pre-existing MINOR/NOTE items, the seven inert code-hygiene MINORs (`m19`, `m20`, `m23`--`m27`), and the Scope 3A-1 NOTEs (noting that the abstract word-count exception is superseded by the refined 247-word abstract).
- Open author-confirmation item: the historical `mapie` version (1.5.0) quoted in Appendix C.1 could not be verified from any artifact in this repository; the current environment resolves `mapie` 1.6.0, which Appendix C.1 now states explicitly.
- Next: fresh read-only independent review of the v1.4 candidate (reviewer = Kimi, per the author's assignment; this author-side session does not review its own changes). No author-side check in this revision constitutes a PASS or submission-ready decision.
