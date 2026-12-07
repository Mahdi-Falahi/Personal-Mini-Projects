# Parameter sweep results

[Back to the project overview](../README.md) · [Focused parameter analysis](../results_analysis/README.md)

This folder contains the recorded output of [`hysteresis_identification_sweep.m`](../hysteresis_identification_sweep.m). The sweep extends the original development model into a controlled comparison of network size, iteration budget, activation function and integration method. All **144 of 144 configurations** completed successfully. The numbers and figures below come from the saved experiment, not hypothetical results.

## 1. Experimental setup

The reference system is the displacement-driven Bouc–Wen hysteresis operator:

$$
y=ku+\alpha z,\qquad
\dot z=A\dot u-\beta|\dot u||z|^{n-1}z-\gamma\dot u|z|^n.
$$

The parameters are fixed at $A=1$, $\beta=\gamma=0.5$, $n=2$, $k=0.3$ and $\alpha=1$, with $z(0)=0$ for each simulation. The sample interval is 0.02 s. Neither the internal state nor the physical parameters are used as network features.

| Setting | Values |
|---|---|
| Reference solver | Forward Euler, ODE45 |
| Hidden neurons | 1, 2, 3, 5, 7, 10 |
| Maximum optimization iterations | 1,000, 2,000, 3,000, 5,000 |
| Hidden activation | tanh, ReLU, sigmoid |
| Network | One hidden layer, three input features, one scalar output |
| Training | MATLAB `fitrnet`, standardized predictors, MSE objective, no regularization |
| Random seed | 42, reset before each independent training run |
| Training observations | 5,000 (100 s, 5,001 samples before forming delays) |
| Test observations | 1,500 (30 s, 1,501 samples before forming delays) |

The training input is the sum of sinusoids with amplitudes 1.2, 0.6 and 0.3 and frequencies 0.13, 0.37 and 0.71 Hz. The test input is a 0.2 Hz sinusoid whose amplitude grows linearly from 0.5 to 2. Both solvers receive the same sampled inputs, and each network is trained and tested on the outputs of its corresponding solver.

## 2. Reference dynamics and numerical integration

Forward Euler takes a single step per sampling interval. ODE45 integrates adaptively within that same interval, using a constant input slope derived from the two input samples. Relative and absolute tolerances are $10^{-8}$ and $10^{-10}$. This setup avoids comparing solvers that are driven by different interpolated inputs.

### System behavior

![Bouc–Wen system simulated using forward Euler](figures/system_euler.png)

![Bouc–Wen system simulated using ODE45](figures/system_ode45.png)

Both methods produce a hysteresis loop with distinct loading and unloading branches. The internal state tracks the input history, explaining why the output is not a single-valued function of the input. The system plots show the first 20 s of the demonstration signal in the time domain.

### Direct integration comparison

![Comparison of Euler and ODE45 response, hysteresis loops and output difference](figures/integration_comparison.png)

The outputs and loops nearly overlap, although a structured difference remains visible in the error panel. The recorded differences over all samples are:

| Dataset | RMSE between solver outputs | Maximum absolute difference |
|---|---:|---:|
| Sinusoidal demonstration | 0.003858 | 0.008927 |
| Multisine training | 0.005029 | 0.011999 |
| Variable-amplitude testing | 0.002834 | 0.008359 |

The training input produces the largest solver discrepancy in this experiment. These values measure numerical disagreement, not absolute error against an analytical solution. ODE45 is a higher-order adaptive solver, but neither dataset is treated as an independently verified ground truth for physical accuracy.

### Training and testing datasets

![Training and testing data generated with Euler](figures/datasets_euler.png)

![Training and testing data generated with ODE45](figures/datasets_ode45.png)

The multisine training input generates a rich collection of loading and unloading trajectories, including smaller loops. The test signal generates progressively wider loops. This separation is important: simply training and testing on the same sinusoid would provide much weaker evidence that the identified model has learned the dynamics.

## 3. Representative neural network performance

The saved trajectory plots use a **fixed reference configuration**: 10 hidden neurons, tanh activation and a 3,000-iteration limit, for both solvers. This is the original development configuration, not the best configuration selected after ranking all runs. The network has 51 trainable weights and biases, excluding standardization statistics.

### Training

![Euler reference network training predictions and residuals](figures/training_euler.png)

![ODE45 reference network training predictions and residuals](figures/training_ode45.png)

The training trajectories are almost indistinguishable from their targets at the plotted scale. The residuals reveal small, structured errors that are not obvious from the overlays. A low training error alone does not establish independent simulation accuracy.

### One-step prediction

![Euler reference network one-step prediction](figures/one_step_euler.png)

![ODE45 reference network one-step prediction](figures/one_step_ode45.png)

At each test sample, the network receives the measured previous output:

$$\hat y_k=f_\theta(u_k,u_{k-1},y_{k-1}).$$

Both models achieve almost identical one-step accuracy and reproduce the hysteresis loops closely. Since the sample interval is short, the persistence baseline $\hat y_k=y_{k-1}$ is already reasonably accurate; comparing against it confirms that the neural network is learning more than simple output persistence.

### Free-run simulation

![Euler reference network free-run simulation and reconstructed loops](figures/free_run_euler.png)

![ODE45 reference network free-run simulation and reconstructed loops](figures/free_run_ode45.png)

After one initialization with the true initial output, the network uses its own previous prediction instead of the measured output:

$$\hat y_k=f_\theta(u_k,u_{k-1},\hat y_{k-1}).$$

The free-run trajectories capture the evolving amplitude and hysteresis loops, but the accumulated errors are larger than the one-step residuals. The Euler reference configuration gives a better free-run result than the ODE45 reference configuration, despite their almost identical one-step fits.

| Metric | Euler reference | ODE45 reference |
|---|---:|---:|
| Training RMSE | 0.001849 | 0.001875 |
| One-step RMSE | 0.001531 | 0.001522 |
| One-step fit | 99.84% | 99.84% |
| Persistence RMSE | 0.024531 | 0.024454 |
| Improvement over persistence | 93.76% | 93.78% |
| Free-run RMSE | 0.020545 | 0.037323 |
| Free-run fit | 97.79% | 95.97% |
| Free-run / one-step RMSE | 13.42 | 24.52 |
| Recorded training time (s) | 1.536 | 1.495 |

The ratio of simulation error to one-step error is descriptive; it is not a stability bound or a direct estimate of the network's feedback gain.

## 4. Full sweep: error and fit heatmaps

Each figure contains six panels (two solvers × three activation functions). Rows identify hidden neurons and columns identify maximum iterations. RMSE heatmaps use a shared logarithmic color scale across panels within a figure, with lower values preferred. Fit heatmaps use a shared linear scale, with higher values preferred. Values are printed in the cells; different metrics have different scales.

### Training RMSE

![Training RMSE for all 144 configurations](figures/heatmap_RMSE_train.png)

Training error generally falls as the network gains capacity and as the optimizer is given more iterations. The lowest recorded training RMSE, approximately 0.001575, occurs for ODE45/tanh with seven neurons and a 5,000-iteration limit. Repeated values in some rows are consistent with optimizer termination before the requested limit, rather than a guarantee that more iterations will improve the result.

### One-step test RMSE and fit

![One-step test RMSE across the sweep](figures/heatmap_RMSE_test.png)

![One-step test fit across the sweep](figures/heatmap_Fit_test.png)

All models achieve one-step fits between 99.31% and 99.85%, even though their model sizes and free-run performance differ considerably. The best one-step RMSE is 0.001359 (ODE45/tanh, seven neurons, 5,000 limit). This is not the configuration with the best free-run RMSE.

### Free-run test RMSE and fit

![Free-run RMSE across the sweep](figures/heatmap_RMSE_free.png)

![Free-run fit across the sweep](figures/heatmap_Fit_free.png)

These are the most important sweep figures. The differences between configurations become much clearer once measured output feedback is removed. Free-run fit spans **76.24% to 98.08%**, and all 144 free-run RMSE values exceed their corresponding one-step RMSE. The median free-run/one-step error ratio is 26.34. Small one-step errors can accumulate or be amplified in recursive simulation, making free-run validation essential.

The lowest individual free-run RMSE is 0.017781 (ODE45/tanh, seven neurons, 3,000 limit). In contrast, the largest is 0.219894 (ODE45/ReLU, five neurons, 2,000 limit). The mean errors across all six solver/activation pairs are investigated in the [focused analysis](../results_analysis/README.md), where size and iteration effects are separated from these secondary factors.

## 5. Accuracy, training cost and model size

A one-hidden-layer network with three inputs, $H$ hidden neurons and one output has $5H+1$ trainable parameters. For $H=1,2,3,5,7,10$, the corresponding counts are 6, 11, 16, 26, 36 and 51.

The table below gives representative winners based on the full [results table](all_results.csv). Free-run RMSE is the ranking metric for accuracy; training time is the measured `fitrnet` duration only.

| Objective | Solver / activation | H | Limit | Actual iterations | Parameters | Training (s) | Free-run RMSE | Free-run fit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lowest free-run RMSE | ODE45 / tanh | 7 | 3,000 | 3,000 | 36 | 1.386 | 0.017781 | 98.08% |
| Lowest one-step RMSE | ODE45 / tanh | 7 | 5,000 | 5,000 | 36 | 2.325 | 0.021567 | 97.67% |
| Fastest recorded fit | ODE45 / ReLU | 1 | 2,000 | 35 | 6 | 0.0151 | 0.171221 | 81.50% |
| Best among smallest models | Euler / sigmoid | 1 | 1,000 | 452 | 6 | 0.166 | 0.162458 | 82.49% |
| Compact near-best | ODE45 / tanh | 3 | 2,000 | 1,784 | 16 | 0.725 | 0.018710 | 97.98% |

For the smallest-model category, all one-neuron networks share the same parameter count. The Euler/sigmoid model has the lowest free-run error among them, with identical errors at all four iteration limits; 1,000 is the smallest sufficient tested budget. For the compact near-best model, the 2,000, 3,000 and 5,000 limits yield identical errors after 1,784 iterations. The 3,000 limit recorded a slightly faster time (0.724 s), but the timing difference is negligible as evidence of efficiency; the 2,000 limit is sufficient.

The compact model uses 55.6% fewer trainable parameters, approximately 48% less measured training time and only 5.2% higher free-run RMSE than the accuracy winner. The fastest raw fit instead gives up substantial simulation accuracy. The timing results can inform future online-identification experiments, but do not establish online feasibility: hardware dependence, data acquisition, update scheduling and inference latency have not been tested.

Across all runs, 71 of 144 optimizations terminated below their iteration limit. The sum of the measured training durations was 108.13 s, excluding simulation, evaluation, checkpoint and figure-export overhead. The elapsed time for the entire sweep is not recorded here.

## 6. Metrics and data files

For an output sequence $y$ and predicted sequence $\hat y$, the metrics are:

$$\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{k=1}^{N}(y_k-\hat y_k)^2}$$

$$\mathrm{Fit}=100\left(1-\frac{\|y-\hat y\|_2}{\|y-\bar y\|_2}\right).$$

The reported test metrics exclude the initialization sample. Fit is a normalized error-norm measure, not the coefficient of determination ($R^2$). Lower RMSE and higher fit indicate better agreement with the corresponding reference.

| File or folder | Contents |
|---|---|
| [`all_results.csv`](all_results.csv) | One row per configuration, including errors, fit, training time, actual iterations and run status |
| [`ranked_by_free_run_rmse.csv`](ranked_by_free_run_rmse.csv) | Successful configurations sorted by free-run error |
| [`integration_comparison.csv`](integration_comparison.csv) | Direct solver-output differences |
| [`error_matrices.mat`](error_matrices.mat) | Complete numeric arrays, configuration and results table |
| [`checkpoint.mat`](checkpoint.mat) | Recorded sweep state for resumption |
| [`reference_model_euler.mat`](reference_model_euler.mat), [`reference_model_ode45.mat`](reference_model_ode45.mat) | Compact trained 10-neuron tanh reference models (not the global winners) |
| [`matrices/`](matrices/) | 60 CSV slices: ten metrics for each of the six solver/activation combinations |
| [`figures/`](figures/) | 16 saved PNG figures shown above |

The arrays have shape `6 × 4 × 3 × 2`, with dimensions `[hidden neurons, iteration limit, activation, integration]`. For example:

```matlab
S = load('results/error_matrices.mat');  % Run from the repository root
S.RMSE_free(:,:,1,1)   % Euler / tanh, rows = neurons, columns = limits
S.RMSE_free(:,:,1,2)   % ODE45 / tanh
```

The CSV matrices follow the same row and column order; the header labels identify each level. The `Error_ratio`, `RMSE_naive` and `RMSE_improvement` fields supplement the three RMSE measures, two fits, actual iterations and training time.

## 7. Interpretation limits

The comparison is descriptive: one synthetic noise-free plant, one seed and one held-out input trajectory used for both evaluation and model ranking. The grid is balanced but does not supply independent repeated trials. Solver-specific targets differ, so a lower identification error does not imply a more accurate numerical integrator. The observed performance establishes neither arbitrary-input generalization nor long-term stability. The reported winning configurations should be validated on additional excitations, seeds and initial conditions before use in a practical application.
