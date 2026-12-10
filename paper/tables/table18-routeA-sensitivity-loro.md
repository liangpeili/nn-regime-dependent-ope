# Table 18 — Gate-budget sensitivity, LORO missing-outage shift, and cross-duration transfer

## Panel A. CG-BAN-COPE with frozen predictors and varied Gate budget

| Benchmark | $\alpha_{\mathrm{gate}}$ | B0 | B1 | Width | /Scalar | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| Pendulum-v1 | 0.01 | 0.8943 | 0.9053 | 0.833 | 0.492× | 0.455 |
| Pendulum-v1 | 0.02 | 0.8883 | 0.9038 | 0.757 | 0.447× | 0.396 |
| Pendulum-v1 | 0.03 | 0.8872 | 0.8947 | 0.751 | 0.444× | 0.379 |
| Pendulum-v1 | 0.05 | 0.8839 | 0.8992 | 0.759 | 0.448× | 0.364 |
| Acrobot-v1 | 0.01 | 0.9636 | 0.9818 | 1.530 | 0.963× | 0.995 |
| Acrobot-v1 | 0.02 | 0.9630 | 0.9833 | 1.548 | 0.975× | 0.986 |
| Acrobot-v1 | 0.03 | 0.9620 | 0.9803 | 1.570 | 0.989× | 0.969 |
| Acrobot-v1 | 0.05 | 0.9587 | 0.9864 | 1.648 | 1.038× | 0.900 |
| AMM Wide | 0.01 | 0.9560 | 0.9185 | 0.002150 | 0.834× | 0.985 |
| AMM Wide | 0.02 | 0.9550 | 0.9185 | 0.002178 | 0.844× | 0.977 |
| AMM Wide | 0.03 | 0.9545 | 0.9107 | 0.002173 | 0.842× | 0.964 |
| AMM Wide | 0.05 | 0.9525 | 0.9039 | 0.002228 | 0.864× | 0.942 |
| AMM Narrow | 0.01 | 0.9673 | 0.9667 | 0.008159 | 0.990× | 0.994 |
| AMM Narrow | 0.02 | 0.9673 | 0.9550 | 0.008115 | 0.985× | 0.981 |
| AMM Narrow | 0.03 | 0.9673 | 0.9450 | 0.008071 | 0.979× | 0.965 |
| AMM Narrow | 0.05 | 0.9673 | 0.9225 | 0.008071 | 0.979× | 0.934 |

## Panel B. LORO with the outage regime missing from training and calibration

| Environment | Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pendulum-v1 | Marginal-NCQR | 0.1760 | 0.2392 [0.2203, 0.2593] | 0.0015 [0.0003, 0.0085] | 0.201 | 1.000× | 0.127× | 0.140× |
| Pendulum-v1 | Pre-Mondrian-NCQR | 0.5940 | 0.6125 [0.5900, 0.6346] | 0.5429 [0.5049, 0.5804] | +inf | +inf | +inf | +inf |
| Pendulum-v1 | CovShift-WCP | 1.0000 | 1.0000 [0.9979, 1.0000] | 1.0000 [0.9943, 1.0000] | +inf | +inf | +inf | +inf |
| Pendulum-v1 | Scalar-Branch-Union | 0.7112 | 0.9395 [0.9277, 0.9495] | 0.0812 [0.0628, 0.1044] | 1.580 | 7.870× | 1.000× | 1.105× |
| Pendulum-v1 | BS-NCQR-Union | 0.8984 | 0.9902 [0.9845, 0.9938] | 0.6451 [0.6080, 0.6806] | 1.430 | 7.122× | 0.905× | 1.000× |
| Pendulum-v1 | CG-BAN-COPE | 0.9172 | 0.9935 [0.9886, 0.9963] | 0.7068 [0.6711, 0.7401] | 1.528 | 7.608× | 0.967× | 1.068× |
| Acrobot-v1 | Marginal-NCQR | 0.6304 | 0.6908 [0.6693, 0.7115] | 0.4621 [0.4244, 0.5003] | 0.937 | 1.000× | 0.746× | 0.829× |
| Acrobot-v1 | Pre-Mondrian-NCQR | 0.6324 | 0.6929 [0.6715, 0.7136] | 0.4636 [0.4259, 0.5018] | 0.941 | 1.004× | 0.749× | 0.833× |
| Acrobot-v1 | CovShift-WCP | 1.0000 | 1.0000 [0.9979, 1.0000] | 1.0000 [0.9942, 1.0000] | +inf | +inf | +inf | +inf |
| Acrobot-v1 | Scalar-Branch-Union | 0.6288 | 0.6658 [0.6439, 0.6869] | 0.5258 [0.4876, 0.5636] | 1.257 | 1.341× | 1.000× | 1.112× |
| Acrobot-v1 | BS-NCQR-Union | 0.7296 | 0.7913 [0.7721, 0.8093] | 0.5576 [0.5195, 0.5950] | 1.130 | 1.206× | 0.899× | 1.000× |
| Acrobot-v1 | CG-BAN-COPE | 0.7568 | 0.8060 [0.7873, 0.8234] | 0.6197 [0.5821, 0.6559] | 1.183 | 1.262× | 0.942× | 1.047× |

## Panel C. AMM cross-duration transfer, $\tau=81 \rightarrow 2$

| Policy | Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wide | Marginal-NCQR | 0.7393 | 0.7221 [0.7080, 0.7359] | 0.7974 [0.7734, 0.8195] | 0.026024 | 1.000× | 0.920× | 0.837× |
| Wide | Pre-Mondrian-NCQR | 0.7391 | 0.7219 [0.7077, 0.7356] | 0.7974 [0.7734, 0.8195] | 0.026074 | 1.002× | 0.922× | 0.838× |
| Wide | CovShift-WCP | 1.0000 | 1.0000 [0.9990, 1.0000] | 1.0000 [0.9967, 1.0000] | +inf | +inf | +inf | +inf |
| Wide | Scalar-Branch-Union | 0.6684 | 0.6723 [0.6575, 0.6868] | 0.6549 [0.6272, 0.6817] | 0.028280 | 1.087× | 1.000× | 0.909× |
| Wide | BS-NCQR-Union | 0.7721 | 0.7573 [0.7437, 0.7704] | 0.8223 [0.7993, 0.8432] | 0.031101 | 1.195× | 1.100× | 1.000× |
| Wide | CG-BAN-COPE | 0.7500 | 0.7317 [0.7177, 0.7453] | 0.8120 [0.7886, 0.8334] | 0.030816 | 1.184× | 1.090× | 0.991× |
| Narrow | Marginal-NCQR | 0.9990 | 1.0000 [0.9985, 1.0000] | 0.9981 [0.9955, 0.9992] | 0.068356 | 1.000× | 0.926× | 0.920× |
| Narrow | Pre-Mondrian-NCQR | 0.9992 | 1.0000 [0.9985, 1.0000] | 0.9984 [0.9960, 0.9994] | 0.068583 | 1.003× | 0.929× | 0.923× |
| Narrow | CovShift-WCP | 1.0000 | 1.0000 [0.9985, 1.0000] | 1.0000 [0.9985, 1.0000] | +inf | +inf | +inf | +inf |
| Narrow | Scalar-Branch-Union | 0.8861 | 0.9043 [0.8923, 0.9152] | 0.8682 [0.8546, 0.8807] | 0.073825 | 1.080× | 1.000× | 0.993× |
| Narrow | BS-NCQR-Union | 0.9990 | 1.0000 [0.9985, 1.0000] | 0.9981 [0.9955, 0.9992] | 0.074332 | 1.087× | 1.007× | 1.000× |
| Narrow | CG-BAN-COPE | 0.9656 | 0.9642 [0.9562, 0.9707] | 0.9671 [0.9594, 0.9733] | 0.073215 | 1.071× | 0.992× | 0.985× |

Notes. All panels use nominal coverage 0.90 ($\alpha=0.10$) and 5 training seeds.
Panel A changes only calibration Gate budgets; predictors remain frozen. All fits in every
panel share one fixed calibration set and one fixed test set. Panel B removes outage
from LORO training/calibration while retaining the fixed outage test set. CovShift-WCP has
+inf width and width ratios for both environments; Pendulum-v1 Pre-Mondrian-NCQR also has
+inf width and ratios on 1,200/2,500 evaluations (B1=0.543). In Acrobot-v1 LORO,
Pre-Mondrian-NCQR falls back to q_marginal on 50% of test points because their pre-group
is absent from calibration. The domain-classifier AUC and density weights are in-sample
fits, so infinite weighted intervals are implementation-dependent. LORO diagnostics:
Pendulum-v1: AUC=0.861, Gate=1.000; Acrobot-v1: AUC=0.459, Gate=0.964.
Panel C fits and calibrates on independent $\tau=81$ splits and evaluates unchanged on the
fixed $\tau=2$ test split; CovShift-WCP has +inf width and width ratios for both policies.
This is a single confounded (duration, scale, prevalence, and covariate-support) shift:
Wide y_sd contracts 15.9x (Narrow 10.0x),
Wide y_mean flips from +0.00883 to -0.00011, Wide rebalance
prevalence shifts from 0.762 to 0.228
(Narrow 0.881 to 0.504), and the
model input event_duration_over_81 moves from 1.000 to 0.025, outside training support.
Transfer diagnostics: Wide: AUC=0.550, Gate=0.932; Narrow: AUC=0.549, Gate=0.966.
