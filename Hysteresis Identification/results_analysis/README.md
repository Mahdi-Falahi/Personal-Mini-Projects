# Focused analysis of network size and training iterations

[Back to the project overview](../README.md) · [Full parameter sweep results](../results/README.md)

This folder contains the output of [`analyze_hysteresis_results.m`](../analyze_hysteresis_results.m). The aim is to answer two main questions: **how many hidden neurons are useful, and how much additional training improves the dynamic model?** Integration method and activation function are treated as secondary factors, used to identify a suitable combination for the detailed size–iteration analysis.

All 144 configurations are usable, and all 24 hidden-size/iteration-limit blocks contain every solver/activation combination. No data are omitted from the recorded averages. The primary metric is free-run test RMSE (lower is better), with one-step test RMSE as a secondary metric. Averages are arithmetic means across matched configurations, rather than averages of individual sample errors pooled across experiments.

## 1. Select the integration method and activation function

Each integration method is compared across 72 matched configurations; each activation function is compared across 48 matched configurations. A matched comparison keeps every other parameter fixed.

| Factor | Level | Mean one-step RMSE | Mean free-run RMSE | Free-run gap vs. winner | Matched wins vs. winner |
|---|---|---:|---:|---:|---:|
| Integration | **Euler** | 0.003703 | **0.101274** | — | — |
| Integration | ODE45 | 0.003903 | 0.110663 | +9.27% | 45.8% |
| Activation | **tanh** | 0.003077 | **0.082971** | — | — |
| Activation | ReLU | 0.004512 | 0.134509 | +62.12% | 16.7% |
| Activation | sigmoid | 0.003820 | 0.100426 | +21.04% | 37.5% |

The gap is the percentage by which a level's mean free-run error exceeds the corresponding winner. Matched wins are the percentage of otherwise identical settings in which the alternative achieves strictly lower free-run RMSE than that winner.

**Integration:** Euler has the lower average identification error, but ODE45 wins 45.8% of matched cases. The 9.27% mean gap is below the study's configurable 10% practical threshold. The data therefore indicate a modest average preference for Euler, not a consistent or statistically established superiority. This comparison concerns identification against each solver's own outputs, not numerical accuracy relative to the differential equation.

**Activation:** tanh provides the lowest mean one-step and free-run errors. ReLU and sigmoid have notably higher mean free-run errors by the 10% practical criterion. Tanh is a reasonable default for this experiment, though the matched win rates show that neither alternative loses in every configuration. The differences are descriptive, not formal significance tests.

The marginal winners, Euler and tanh, are also the best joint combination by mean free-run RMSE:

| Mean free-run RMSE | tanh | ReLU | sigmoid |
|---|---:|---:|---:|
| Euler | **0.078350** | 0.124532 | 0.100939 |
| ODE45 | 0.087591 | 0.144485 | 0.099913 |

These joint means are computed from the 24 configurations per solver/activation pair in the [full sweep table](../results/all_results.csv). The following focused figures compare the overall sweep with the selected **Euler/tanh** combination.

## 2. Effect of hidden layer size

![Mean one-step and free-run RMSE as a function of hidden neurons](figures/layer_size_effect.png)

The solid curve represents the mean across all six solver/activation pairs and all four iteration limits. The dashed curve represents Euler/tanh only, averaged across its four iteration limits. Each overall mean uses 24 runs; each selected mean uses four runs. These are averages over grid settings, not repeated random trials or confidence intervals.

| Hidden neurons | Parameters | Overall one-step RMSE | Overall free-run RMSE | Euler/tanh one-step RMSE | Euler/tanh free-run RMSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 0.006318 | 0.168079 | 0.006342 | 0.165199 |
| 2 | 11 | 0.005694 | 0.154226 | 0.002598 | 0.085468 |
| 3 | 16 | 0.003652 | 0.100647 | 0.002786 | 0.093390 |
| 5 | 26 | 0.002627 | 0.089320 | **0.001759** | 0.040304 |
| 7 | 36 | **0.002166** | **0.057767** | 0.001827 | **0.038294** |
| 10 | 51 | 0.002361 | 0.065773 | 0.001828 | 0.047446 |

### Interpretation

- **Capacity matters most at smaller sizes.** Increasing from one to seven neurons reduces the overall mean free-run RMSE by 65.6%. A single hidden neuron is insufficient to reproduce the tested dynamics with the accuracy achieved by the larger networks.
- **Seven neurons give the best average free-run result** both across the full sweep and within Euler/tanh. Increasing to ten neurons raises the overall average error by 13.9% relative to seven neurons. More capacity does not automatically yield more accurate recursive simulation for the given training procedure.
- Within Euler/tanh, five neurons give the lowest mean one-step error and a mean free-run error only 5.25% higher than that of seven neurons, while requiring 26 instead of 36 parameters. Three neurons perform worse on average than two in that pair, revealing a non-monotonic relationship between capacity and optimization outcome.

The five-to-seven-neuron range is attractive in this grid. However, the average curve should not be used to rule out smaller individual configurations: the best three-neuron model in the full sweep is much more accurate than the three-neuron average.

## 3. Effect of iteration limit

![Mean one-step and free-run RMSE as a function of optimization iteration budget](figures/iteration_limit_effect.png)

Each overall point averages 36 configurations (six hidden sizes and six solver/activation pairs). Each selected point averages the six Euler/tanh sizes. All models were independently initialized with the same seed; the limits do not represent checkpoints of a single sequential training experiment.

| Iteration limit | Overall one-step RMSE | Overall free-run RMSE | Euler/tanh one-step RMSE | Euler/tanh free-run RMSE |
|---:|---:|---:|---:|---:|
| 1,000 | 0.004555 | 0.137274 | 0.003619 | 0.121672 |
| 2,000 | 0.003792 | 0.111774 | 0.002860 | 0.087794 |
| 3,000 | 0.003461 | 0.089563 | 0.002491 | 0.052839 |
| 5,000 | **0.003404** | **0.085262** | **0.002457** | **0.051096** |

### Interpretation

Increasing the limit from 1,000 to 3,000 lowers the overall mean free-run RMSE by 34.8%. Increasing it again to 5,000 gives only a further 4.8% reduction. Within Euler/tanh, the 1,000-to-5,000 improvement is 58.0%, but the final increase from 3,000 to 5,000 accounts for only a further 3.3% relative reduction. These are clear signs of diminishing average returns at the upper end of the tested budgets.

The term *iteration limit* is important: MATLAB may stop earlier if convergence criteria are satisfied. In the full sweep, 71 runs used fewer iterations than their maximum budget. A higher limit is also not a guarantee of better free-run performance. Training minimizes one-step prediction error, while recursive simulation depends on the dynamics of the learned feedback mapping as well as local errors.

## 4. Interaction between layer size and iteration limit

The following heatmaps isolate the selected Euler/tanh combination. Rows are hidden neurons; columns are iteration limits. The cells contain actual RMSE values, colors use logarithmic error scales (separate for each metric), and the minimum-error cell in each panel is highlighted.

![One-step and free-run error matrices for Euler and tanh](figures/selected_error_heatmaps.png)

### One-step test RMSE

| Neurons | 1,000 | 2,000 | 3,000 | 5,000 |
|---:|---:|---:|---:|---:|
| 1 | 0.006342 | 0.006342 | 0.006342 | 0.006342 |
| 2 | 0.003725 | 0.002222 | 0.002222 | 0.002222 |
| 3 | 0.004618 | 0.003101 | 0.001677 | 0.001750 |
| 5 | 0.002318 | 0.001675 | 0.001550 | 0.001494 |
| 7 | 0.002230 | 0.001916 | 0.001624 | 0.001540 |
| 10 | 0.002480 | 0.001907 | 0.001531 | **0.001393** |

### Free-run test RMSE

| Neurons | 1,000 | 2,000 | 3,000 | 5,000 |
|---:|---:|---:|---:|---:|
| 1 | 0.165199 | 0.165199 | 0.165199 | 0.165199 |
| 2 | 0.194260 | 0.049203 | 0.049203 | 0.049203 |
| 3 | 0.127217 | 0.183705 | 0.035085 | 0.027551 |
| 5 | 0.088990 | 0.031849 | 0.021929 | **0.018448** |
| 7 | 0.062716 | 0.040963 | 0.025070 | 0.024428 |
| 10 | 0.091651 | 0.055843 | 0.020545 | 0.021745 |

Three interesting cases emerge from these matrices:

1. **One and two neurons:** the one-neuron model stops improving at the first tested limit; the two-neuron model reaches its plateau at 2,000. Additional iterations cannot improve these already-terminated fits without changing the optimization setup.
2. **Five neurons:** increasing the budget steadily improves free-run error in this particular row. The 5,000-limit result is the best within Euler/tanh, achieving a 98.01% free-run fit with only 26 trainable parameters.
3. **Ten neurons:** the smallest one-step error occurs at 5,000 iterations, but the best free-run result in that row is at 3,000. This illustrates why selecting a dynamic model using one-step error alone can be misleading. A similar non-monotonic effect occurs at three neurons between the 1,000 and 2,000 limits.

The best average hidden size (seven) is therefore not the size of the best individual Euler/tanh model (five). Averages identify broad tendencies; the interaction matrix identifies the actual best settings for a given combination.

## 5. Engineering recommendations

| Objective | Solver / activation | Neurons | Iteration limit | Parameters | Recorded training (s) | Free-run RMSE | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| Best individual accuracy | ODE45 / tanh | 7 | 3,000 | 36 | 1.386 | 0.017781 | 98.08% |
| Best within the average-winning pair | Euler / tanh | 5 | 5,000 | 26 | 2.256 | 0.018448 | 98.01% |
| Compact, near-best accuracy | ODE45 / tanh | 3 | 2,000 | 16 | 0.725 | 0.018710 | 97.98% |
| Fastest recorded training | ODE45 / ReLU | 1 | 2,000 | 6 | 0.0151 | 0.171221 | 81.50% |
| Smallest, best accuracy at that size | Euler / sigmoid | 1 | 1,000 | 6 | 0.166 | 0.162458 | 82.49% |

The final three rows are obtained by additionally comparing size, time and error in [`all_results.csv`](../results/all_results.csv). For the smallest model, the lowest-error one-neuron setting ties across all iteration limits, so the smallest sufficient limit is shown. The near-best three-neuron model stops after 1,784 iterations, with identical accuracy for budgets of 2,000, 3,000 and 5,000. Its recorded 2,000-limit time is about 48% lower than the best-accuracy model's time, and it has 55.6% fewer trainable parameters. Its free-run RMSE is only 5.2% higher. This is a useful candidate when both model compactness and training cost matter.

A sensible starting point for similar exploratory identification experiments is tanh with a small hidden layer (roughly five to seven neurons) and a 3,000-iteration budget, followed by free-run evaluation and comparison with smaller models. The compact model above demonstrates why the best individual trade-off may differ from that general tendency. The fastest raw fit is not a good accuracy compromise; its timing alone does not establish feasibility for online identification.

## 6. Files and reproducibility

| File | Purpose |
|---|---|
| [`summary.md`](summary.md) | Automatically generated numerical report from the analysis script |
| [`solver_activation_comparison.csv`](solver_activation_comparison.csv) | Secondary-factor means, relative gaps and matched win rates |
| [`layer_size_effect.csv`](layer_size_effect.csv) | Overall and selected-pair mean errors versus hidden neurons |
| [`iteration_limit_effect.csv`](iteration_limit_effect.csv) | Overall and selected-pair mean errors versus iteration budget |
| [`selected_one_step_rmse.csv`](selected_one_step_rmse.csv) | 6 × 4 one-step error matrix |
| [`selected_free_run_rmse.csv`](selected_free_run_rmse.csv) | 6 × 4 free-run error matrix |
| [`focused_analysis.mat`](focused_analysis.mat) | MATLAB analysis variables, selected factors and best configurations |
| [`figures/`](figures/) | The three figures embedded in this document |

To regenerate the analysis from the repository root (without retraining):

```matlab
analyze_hysteresis_results
```

The script reads `results/error_matrices.mat` or falls back to `results/all_results.csv` and writes the numerical summaries and figures into `results_analysis/`. The `practicalGapPct` setting controls the descriptive threshold used for solver and activation comparisons. This README adds interpretation to the generated report and is not overwritten by that script.

## 7. Conclusions and limitations

This sweep demonstrates that model architecture and optimization budget affect recursive simulation much more visibly than one-step fit alone. Moderate network sizes achieve strong accuracy, and the average improvement from additional iterations diminishes beyond 3,000. Euler/tanh performs best on average, but the single most accurate configuration uses ODE45/tanh. A compact three-neuron alternative delivers nearly the same accuracy at lower recorded computational cost.

These conclusions apply to the observed grid only. The experiment uses one seed, noise-free synthetic data and one held-out trajectory that also serves for model selection. The practical 10% threshold and matched win rates are not statistical significance tests. Solver-specific target outputs differ, and no independent solver-accuracy benchmark or online timing study was performed. Independent validation on new excitation trajectories, initial conditions, random seeds and noisy measurements would be necessary before generalizing the recommendations.
