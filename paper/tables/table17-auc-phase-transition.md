# Table 17 — Controlled predictability phase transition and graceful degradation

## Panel A. Controlled synthetic predictability levels

| $\beta$ | AUC_test | Gate overall | Gate B0 | Gate B1 | Marginal B1 | Scalar B1 | BS B1 | CG B0 | CG B1 | CG Width | CG/Scalar | CG/BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.524 | 0.988 | 0.987 | 0.988 | 0.7188 | 0.9485 | 0.9465 | 0.9875 | 0.9446 | 3.055 | 0.779× | 1.043× |
| 0.5 | 0.593 | 0.966 | 0.961 | 0.988 | 0.7580 | 0.8660 | 0.9600 | 0.9770 | 0.9560 | 2.757 | 0.833× | 0.993× |
| 1.0 | 0.711 | 0.864 | 0.837 | 0.969 | 0.6731 | 0.9500 | 0.9462 | 0.9747 | 0.9288 | 2.713 | 0.687× | 1.003× |
| 1.5 | 0.799 | 0.954 | 0.944 | 0.991 | 0.7688 | 0.9028 | 0.9339 | 0.9852 | 0.9303 | 3.111 | 0.887× | 0.997× |
| 2.5 | 0.890 | 0.649 | 0.561 | 0.962 | 0.7564 | 0.8855 | 0.9164 | 0.9369 | 0.9273 | 2.126 | 0.580× | 0.915× |
| 4.0 | 0.936 | 0.550 | 0.455 | 0.967 | 0.8304 | 0.9261 | 0.9457 | 0.9333 | 0.9348 | 1.673 | 0.539× | 0.830× |

## Panel B. Random $\hat p_1$ degradation ablation

| Benchmark | Random AUC | Gate | CG B0 | CG B1 | CG/Scalar |
| --- | --- | --- | --- | --- | --- |
| Wide AMM | 0.478 | 0.986 | 0.9558 | 0.9253 | 0.848× |
| Narrow AMM | 0.497 | 0.977 | 0.9654 | 0.9570 | 0.981× |
| Pendulum-v1 | 0.521 | 0.987 | 0.9324 | 0.9083 | 1.149× |
| Acrobot-v1 | 0.518 | 0.986 | 0.9641 | 0.9833 | 0.975× |

Notes. Panel A uses the six prespecified $\beta$ levels, 5 training seeds,
$\alpha=0.10$, and $\alpha_{\mathrm{gate}}=0.02$. All fits share one fixed
calibration set and one fixed test set. AUC_test is the mean test AUC over
training-seed runs; Gate columns are activation fractions overall and by branch.
Coverage entries are repeated-fit means; widths and width ratios use unrounded means.
Panel B replaces the learned branch predictor with a random predictor; Random AUC and
Gate are the corresponding test diagnostics. B0/B1 denote the true outcome branches.
