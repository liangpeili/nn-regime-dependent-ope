# P1 Neural Networks v1.4b Evidence Map

> Maps every claim, table, and figure in `paper/main-nn.md` (SHA256 `be61ba32d246e284…`) and the 56-page Supplementary Material (`06fc1fe63b21a7c0…`) to existing on-disk artifacts and generator scripts. Key-level JSON paths for every scalar slug are maintained in `paper/tables/number-sources.md` and programmatically verified by `code/audit_numbers.py` (**201/201**) and `code/audit_routeA_numbers.py` (**1616/1616**).

## 1. Core Experimental Artifacts (`results/`)

| Claim / Section | Tables & Figures | Artifact Path | Generator Script |
| --- | --- | --- | --- |
| L0 row-level regime coverage & fallbacks (§7.1) | Fig. 2, Table B5 Panel A | `results/coverage_gap.json`, `results/coverage_gap_naive_global.json`, `results/coverage_gap_exp1_mondrian.json`, `results/coverage_gap_similarity.json`, `results/coverage_gap_strategy.json`, `results/coverage_gap_strategy_globalmax.json`, `results/coverage_gap_classes_two_class.json`, `results/coverage_gap_classes_three_class.json` | `code/coverage_eval.py` |
| L1 trajectory & LORO boundary (§7.2) | Fig. 3, Table B5 Panels B–C | `results/trajectory_value_check.json` | `code/trajectory_value_check.py` |
| L2 post-decision branches & branch-union (§7.3) | Fig. 4, Table B12 | `results/policy_value_check.json` | `code/policy_value_check.py` |
| Theorem 2 drift-aware bounds & 100-rep independent 3-sample check (§4.3) | Table 3, Tables A2–A3 | `results/theorem2_bounds.json` | `code/theorem2_bounds.py` |
| Linear-Gaussian sensor-POMDP confirmation (§7.4) | Fig. 5, Table B7 | `results/general_pomdp_check.json` | `code/general_pomdp_check.py` |
| Scaled 1,024-seed AMM neural branch study (`CG-BAN-COPE`, §7.5) | Table 5, Figs. 6–7, Tables B15–B17 | `results/amm_neural_branch_study.json` | `code/amm_neural_branch_study.py` |
| Nonlinear Gymnasium sensor-POMDPs (`Pendulum-v1`, `Acrobot-v1`, §7.5) | Table 5, Figs. 6–7, Tables B15–B17 | `results/gym_sensor_pomdp_ope.json` | `code/gym_sensor_pomdp_ope.py` |
| Controlled 6-level AUC phase-transition sweep (§7.5) | Fig. 7, Table B16 | `results/auc_phase_transition_study.json` | `code/auc_phase_transition_study.py` |
| Neural conformal OPE self-test & end-to-end leakage mutation control (§6.2) | §6.2, Appendix C.2 | `results/neural_conformal_ope_self_test.json` | `code/neural_conformal_ope.py` |
| G0 identification validation (§4.1) & L3 observable-$h$ specification curve (§7.6) | Fig. 8, Table B13 | `results/identifiability_check.json`, `results/observable_h_check.json`, `results/trajectory_value_check_obs_h.json`, `results/trajectory_value_check_obs_h_z25.json`, `results/trajectory_value_check_obs_h_z40.json`, `results/trajectory_value_check_obs_h_sigma_open.json` | `code/identifiability_check.py`, `code/observable_h_check.py` |
| I5 unfreeze-jump & Theorem 4 non-Markov bridge stress (§7.7) | Tables B2, B10 | `results/stress_variant.json` | `code/stress_variant.py` |
| Four-class misspecification suite (§7.7) | Table B4 | `results/stress/misspecification_suite.json` | `code/misspecification_suite.py` |
| Semi-synthetic calibration (§7.8) | Table B3 | `results/semi_synthetic_calibration.json`, `results/semi_synthetic_check.json` | `code/semi_synthetic_calibration.py` |
| Post-hoc real-path usage check & 9-month sensitivity (§7.9) | Tables B9, B14 | `results/real_data_replay.json`, `results/real_data_replay_53.json`, `results/real_slice_case_summary.json`, `results/real_slice_9m_summary.json` | `code/real_data_replay.py` |

## 2. Delivered Neural Networks Figures (`paper/figures/nn/`)

- Figure 1 (boundary schematic): `paper/figures/nn/fig0-observation-boundary.pdf`, `paper/figures/nn/fig0-observation-boundary.png`, `paper/figures/nn/fig0-observation-boundary.json`
- Figure 2 (L0 coverage): `paper/figures/nn/fig3-l0-coverage.pdf`, `paper/figures/nn/fig3-l0-coverage.png`, `paper/figures/nn/fig3-l0-coverage.json`
- Figure 3 (L1 boundary): `paper/figures/nn/fig4-l1-boundary.pdf`, `paper/figures/nn/fig4-l1-boundary.png`, `paper/figures/nn/fig4-l1-boundary.json`
- Figure 4 (L2 branches): `paper/figures/nn/fig5-l2-branches.pdf`, `paper/figures/nn/fig5-l2-branches.png`, `paper/figures/nn/fig5-l2-branches.json`
- Figure 5 (linear-Gaussian sensor-POMDP): `paper/figures/nn/fig7-general-pomdp.pdf`, `paper/figures/nn/fig7-general-pomdp.png`, `paper/figures/nn/fig7-general-pomdp.json`
- Figure 6 (`CG-BAN-COPE` benchmarks & $\alpha_{\mathrm{gate}}$ sensitivity): `paper/figures/nn/fig8-cg-ban-cope-benchmarks.pdf`, `paper/figures/nn/fig8-cg-ban-cope-benchmarks.png`, `paper/figures/nn/fig8-cg-ban-cope-benchmarks.json`
- Figure 7 (AUC phase transition): `paper/figures/nn/fig9-auc-phase-transition.pdf`, `paper/figures/nn/fig9-auc-phase-transition.png`, `paper/figures/nn/fig9-auc-phase-transition.json`
- Figure 8 (L3 observable-$h$ curve): `paper/figures/nn/fig6-l3-h.pdf`, `paper/figures/nn/fig6-l3-h.png`, `paper/figures/nn/fig6-l3-h.json`

## 3. Compiled Frozen Candidate PDFs (`results/build/nn-v14-2026-12-10/`)

- Main manuscript (38 pp): `results/build/nn-v14-2026-12-10/main/main-nn.pdf`
- Supplementary Material (56 pp): `results/build/nn-v14-2026-12-10/supp/main-nn-supp.pdf`
