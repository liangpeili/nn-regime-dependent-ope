# Table 16 — Branch-aware neural conformal OPE across three benchmarks

## Panel A. Pendulum-v1

| Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Marginal-NCQR | 0.8816 | 0.9008 [0.8863, 0.9137] | 0.8286 [0.7981, 0.8553] | 0.650 | 1.000× | 0.384× | 0.334× |
| Pre-Mondrian-NCQR | 0.8864 | 0.9052 [0.8909, 0.9177] | 0.8346 [0.8044, 0.8609] | 0.663 | 1.019× | 0.392× | 0.341× |
| CovShift-WCP | 0.8824 | 0.9019 [0.8874, 0.9147] | 0.8286 [0.7981, 0.8553] | 0.651 | 1.001× | 0.385× | 0.335× |
| Scalar-Branch-Union | 0.9628 | 0.9967 [0.9929, 0.9985] | 0.8692 [0.8414, 0.8927] | 1.692 | 2.604× | 1.000× | 0.870× |
| BS-NCQR-Union | 0.9272 | 0.9330 [0.9206, 0.9435] | 0.9113 [0.8872, 0.9306] | 1.944 | 2.991× | 1.149× | 1.000× |
| CG-BAN-COPE | 0.8924 | 0.8883 [0.8731, 0.9019] | 0.9038 [0.8790, 0.9239] | 0.757 | 1.165× | 0.447× | 0.389× |

## Panel B. AMM Wide Rebalance 2% ($\tau=2$, 1024 independent seeds)

| Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Marginal-NCQR | 0.9172 | 0.9499 [0.9427, 0.9563] | 0.8060 [0.7823, 0.8277] | 0.001329 | 1.000× | 0.515× | 0.616× |
| Pre-Mondrian-NCQR | 0.9178 | 0.9507 [0.9435, 0.9570] | 0.8060 [0.7823, 0.8277] | 0.001335 | 1.005× | 0.518× | 0.619× |
| CovShift-WCP | 0.9180 | 0.9509 [0.9438, 0.9573] | 0.8060 [0.7823, 0.8277] | 0.001330 | 1.001× | 0.516× | 0.617× |
| Scalar-Branch-Union | 0.9779 | 0.9954 [0.9928, 0.9971] | 0.9185 [0.9013, 0.9328] | 0.002580 | 1.942× | 1.000× | 1.196× |
| BS-NCQR-Union | 0.9525 | 0.9565 [0.9497, 0.9624] | 0.9391 [0.9238, 0.9514] | 0.002157 | 1.623× | 0.836× | 1.000× |
| CG-BAN-COPE | 0.9467 | 0.9550 [0.9481, 0.9610] | 0.9185 [0.9013, 0.9328] | 0.002178 | 1.639× | 0.844× | 1.009× |

## Panel C. Low-AUC and negative-result controls: Acrobot-v1 and AMM Narrow Rebalance 1% ($\tau=2$)

| Benchmark | Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Acrobot-v1 | Marginal-NCQR | 0.9044 | 0.8962 [0.8814, 0.9093] | 0.9273 [0.9049, 0.9447] | 1.234 | 1.000× | 0.777× | 0.825× |
| Acrobot-v1 | Pre-Mondrian-NCQR | 0.9084 | 0.9005 [0.8860, 0.9134] | 0.9303 [0.9083, 0.9473] | 1.235 | 1.001× | 0.778× | 0.826× |
| Acrobot-v1 | CovShift-WCP | 0.9040 | 0.8962 [0.8814, 0.9093] | 0.9258 [0.9032, 0.9434] | 1.227 | 0.994× | 0.773× | 0.821× |
| Acrobot-v1 | Scalar-Branch-Union | 0.9164 | 0.9201 [0.9068, 0.9316] | 0.9061 [0.8814, 0.9260] | 1.588 | 1.286× | 1.000× | 1.062× |
| Acrobot-v1 | BS-NCQR-Union | 0.9668 | 0.9614 [0.9516, 0.9693] | 0.9818 [0.9685, 0.9896] | 1.496 | 1.212× | 0.942× | 1.000× |
| Acrobot-v1 | CG-BAN-COPE | 0.9684 | 0.9630 [0.9534, 0.9707] | 0.9833 [0.9704, 0.9907] | 1.548 | 1.254× | 0.975× | 1.035× |

| Benchmark | Method | Overall | B0 cov. [95% Wilson] | B1 cov. [95% Wilson] | Width | /Marginal | /Scalar | /BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AMM Narrow | Marginal-NCQR | 0.9178 | 0.9350 [0.9248, 0.9440] | 0.9008 [0.8886, 0.9117] | 0.005309 | 1.000× | 0.644× | 0.650× |
| AMM Narrow | Pre-Mondrian-NCQR | 0.9186 | 0.9366 [0.9265, 0.9454] | 0.9008 [0.8886, 0.9117] | 0.005317 | 1.001× | 0.645× | 0.651× |
| AMM Narrow | CovShift-WCP | 0.9178 | 0.9350 [0.9248, 0.9440] | 0.9008 [0.8886, 0.9117] | 0.005309 | 1.000× | 0.644× | 0.650× |
| AMM Narrow | Scalar-Branch-Union | 0.9467 | 0.9890 [0.9841, 0.9924] | 0.9050 [0.8931, 0.9158] | 0.008240 | 1.552× | 1.000× | 1.009× |
| AMM Narrow | BS-NCQR-Union | 0.9693 | 0.9673 [0.9597, 0.9736] | 0.9713 [0.9641, 0.9771] | 0.008166 | 1.538× | 0.991× | 1.000× |
| AMM Narrow | CG-BAN-COPE | 0.9611 | 0.9673 [0.9597, 0.9736] | 0.9550 [0.9463, 0.9624] | 0.008115 | 1.529× | 0.985× | 0.994× |

Notes. Nominal coverage is 0.90 ($\alpha=0.10$); the main gate budget is
$\alpha_{\mathrm{gate}}=0.02$, with 5 training seeds. Widths are mean interval widths;
/Marginal, /Scalar, and /BS divide by the unrounded mean widths of Marginal-NCQR,
Scalar-Branch-Union, and BS-NCQR-Union, respectively. All 5 fits share one fixed
calibration set and one fixed test set. Repeated-fit Wilson intervals pool five model fits on the same test outcomes; they are descriptive and are not independent-replication confidence intervals.
Test branch-predictability and overall Gate activation: Pendulum-v1: AUC=0.959, Gate=0.396; AMM Wide: AUC=0.589, Gate=0.977; Acrobot-v1: AUC=0.575, Gate=0.986; AMM Narrow: AUC=0.547, Gate=0.981.
