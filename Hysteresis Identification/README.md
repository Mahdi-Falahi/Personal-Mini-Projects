# Neural Network System Identification of Hysteresis

A small MATLAB project exploring whether a neural network can learn the behavior of a nonlinear system with memory from input–output data alone.

## Motivation

Hysteresis appears in many engineering systems, from mechanical components and magnetic materials to smart actuators. Its defining feature is that the output depends not just on the current input, but also on the path taken to reach it. A conventional static input–output model cannot capture this behavior in general.

The goal of this mini-project is to learn the basic workflow of **neural network system identification**: generate data from a known system, train a model without giving it the governing equations, and test whether it can reproduce the original dynamics independently. The project uses a simulated Bouc–Wen hysteresis model, so the reference response is known and the identification results can be checked directly.

After developing a working model, the project expands into a small comparison study. The central questions are how many hidden neurons are needed and how much training is worthwhile. The effects of activation function and numerical integration method are also investigated.

## Method and development workflow

The starting point is [`hysteresis_identification.m`](hysteresis_identification.m), a standalone MATLAB script implementing the complete identification procedure.

```mermaid
flowchart TD
    A[1. Simulate Bouc–Wen hysteresis] --> B[2. Generate training and test data]
    B --> C[3. Build delayed inputs and train neural network]
    C --> D[4. One-step prediction on unseen data]
    D --> E[5. Free-run simulation with output feedback]
    E --> F[Compare responses and hysteresis loops]
    F --> G[Parameter sweep: 144 configurations]
    G --> H[Focused analysis and model selection]
```

### 1. Simulate the reference system

A sinusoidal input is applied to the Bouc–Wen model. Its internal state represents hysteretic memory, and the development script uses forward Euler integration to calculate the output. The resulting loop shows that the same input can produce different outputs depending on the direction and history of motion.

![Bouc–Wen system response and hysteresis loop](results/figures/system_euler.png)

### 2. Generate independent training and testing data

The training input combines three sinusoids to expose the model to different amplitudes and reversal points. The testing input is a different sinusoid with a gradually increasing amplitude. Both are sampled every 0.02 s, with 100 s of training data and 30 s of testing data. The internal hysteretic state is not supplied to the neural network.

### 3. Train a small neural network with memory

A feedforward neural network with one hidden layer is trained using MATLAB's `fitrnet`. Rather than introducing a more complicated recurrent architecture, the network receives the current input, previous input and previous output. This delayed input–output structure is a simple form of nonlinear autoregression with exogenous input (NARX).

```mermaid
flowchart LR
    U[Current input] --> NN[Neural network: one hidden layer]
    UP[Previous input] --> NN
    YP[Previous output] --> NN
    NN --> Y[Predicted output]
```

The development model uses 10 hidden neurons, tanh activation, standardized input features and a maximum of 3,000 optimization iterations. Training minimizes the mean squared one-step prediction error.

### 4–5. Validate the model in two ways

One-step prediction uses the true previous output at every sample. Free-run simulation instead feeds back the network's own prediction, after initializing it once with the known starting output. Both tests use the unseen excitation from step 2.

```mermaid
flowchart TB
    subgraph A[One-step prediction]
        direction LR
        A1[Current and previous inputs] --> A3[Trained network]
        A2[Measured previous output] --> A3
        A3 --> A4[Predicted output]
    end
    subgraph B[Free-run simulation]
        direction LR
        B1[Current and previous inputs] --> B3[Trained network]
        B3 --> B4[Predicted output]
        B4 --> B2[One-sample delay]
        B2 --> B3
    end
```

Free-run simulation is the more demanding test: errors can accumulate through the feedback loop. A good one-step prediction therefore does not automatically imply a good dynamic model.

## Results

### Initial identification

The development configuration successfully reproduced the reference hysteresis loops and achieved a **97.79% free-run fit**. Its one-step RMSE was about 94% lower than a simple baseline that predicts the next output will equal the previous output.

| Metric | Development configuration (Euler, tanh, 10 neurons, 3,000 limit) |
|---|---:|
| Training RMSE | 0.001849 |
| One-step test RMSE | 0.001531 |
| One-step fit | 99.84% |
| Free-run test RMSE | 0.020545 |
| Free-run fit | 97.79% |

![Free-run simulation and reconstructed hysteresis loops for the development configuration](results/figures/free_run_euler.png)

The predicted and reference curves closely overlap, including the changing loop sizes. The residual errors are small but not zero. RMSE is root mean squared error (lower is better); fit measures the reduction in error norm relative to predicting the mean output (100% is perfect).

### Parameter sweep

Once the development code worked, [`hysteresis_identification_sweep.m`](hysteresis_identification_sweep.m) was introduced to compare 144 configurations systematically. Every combination below was evaluated successfully, using the same excitation signals and random seed.

| Parameter | Values |
|---|---|
| Integration method | Forward Euler, ODE45 |
| Hidden neurons | 1, 2, 3, 5, 7, 10 |
| Iteration limit | 1,000, 2,000, 3,000, 5,000 |
| Activation function | tanh, ReLU, sigmoid |

The focused analysis in [`analyze_hysteresis_results.m`](analyze_hysteresis_results.m) uses free-run RMSE as the main criterion. Euler and tanh gave the lowest average errors for their respective factors, and their combination also had the lowest joint mean error.

| Secondary factor | Mean free-run RMSE | Gap from factor winner |
|---|---:|---:|
| Euler | 0.101274 | — |
| ODE45 | 0.110663 | +9.27% |
| tanh | 0.082971 | — |
| ReLU | 0.134509 | +62.12% |
| sigmoid | 0.100426 | +21.04% |

![Error matrices for the best average solver and activation combination, Euler and tanh](results_analysis/figures/selected_error_heatmaps.png)

The main findings are:

- **Network size matters:** across the full sweep, increasing from one to seven neurons reduced mean free-run RMSE by 65.6%. Ten neurons did not improve the average further.
- **Training has diminishing returns:** increasing the iteration limit from 1,000 to 3,000 reduced mean free-run RMSE by 34.8%; increasing it further to 5,000 gave only another 4.8% reduction relative to 3,000.
- **The best average combination is not necessarily the best individual model:** Euler/tanh wins on average, while the best individual free-run result is obtained with ODE45/tanh.

### Which configuration is most effective?

There is no single winner for every engineering objective. The following table compares the best observed accuracy, fastest recorded training and smallest model (breaking size ties by free-run accuracy, then by the smaller iteration budget). A compact near-best model is included as a practical alternative.

| Objective | Solver / activation | Neurons | Iteration limit | Parameters | Training (s) | Free-run RMSE | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| Lowest free-run error | ODE45 / tanh | 7 | 3,000 | 36 | 1.386 | **0.017781** | **98.08%** |
| Fastest recorded training | ODE45 / ReLU | 1 | 2,000 | 6 | **0.0151** | 0.171221 | 81.50% |
| Smallest, best accuracy at that size | Euler / sigmoid | 1 | 1,000 | **6** | 0.166 | 0.162458 | 82.49% |
| Compact near-best compromise | ODE45 / tanh | 3 | 2,000 | 16 | 0.725 | 0.018710 | 97.98% |
| Best within Euler / tanh | Euler / tanh | 5 | 5,000 | 26 | 2.256 | 0.018448 | 98.01% |

The three-neuron compromise has 55.6% fewer trainable parameters than the accuracy winner and about 48% lower recorded training time, while its free-run RMSE is only 5.2% higher. It stopped after 1,784 iterations and produced the same errors at the 2,000, 3,000 and 5,000 limits. For a potential online identification application, training cost matters, but these are offline `fitrnet` timings on the original machine, not measurements of real-time update or inference latency. The fastest raw configuration sacrifices considerable accuracy and should not be confused with the best accuracy–cost trade-off.

For detailed figures, numerical comparisons and interpretation, see the [sweep results](results/README.md) and [focused analysis](results_analysis/README.md).

## Repository structure

```text
.
├── README.md
├── hysteresis_identification.m          # Original development code
├── hysteresis_identification_sweep.m    # Automated parameter sweep
├── analyze_hysteresis_results.m         # Focused analysis of the sweep
├── results/
│   ├── README.md                        # Detailed sweep results
│   ├── all_results.csv                  # All 144 runs
│   ├── ranked_by_free_run_rmse.csv       # Accuracy ranking
│   ├── integration_comparison.csv       # Solver-output differences
│   ├── error_matrices.mat                # Metrics and configuration
│   ├── checkpoint.mat                   # Resume sweep
│   ├── reference_model_*.mat            # Fixed 10-neuron tanh models
│   ├── figures/                         # Simulation, prediction and heatmaps
│   └── matrices/                        # CSV slices of the metric arrays
└── results_analysis/
    ├── README.md                        # Interpretation of parameter effects
    ├── summary.md                       # Automatically generated summary
    ├── focused_analysis.mat             # Focused analysis variables
    ├── *.csv                            # Numerical comparisons and matrices
    └── figures/                         # Three focused comparison figures
```

### Running the project

The scripts were developed for MATLAB R2025a with the Statistics and Machine Learning Toolbox (`fitrnet`). Simulink is not required. Run the scripts from the repository directory in the following order, or run the last script directly using the included sweep results.

```matlab
hysteresis_identification
hysteresis_identification_sweep
analyze_hysteresis_results
```

The sweep supports a small `quickRun` mode and checkpoint-based resumption. Set `resumeSweep = false` to start a fresh full sweep. The analysis script does not retrain the networks.

## Scope and limitations

This is an educational study on synthetic, noise-free data, with one seed and one held-out input trajectory. That trajectory is also used to rank hyperparameters, so the reported winners are exploratory rather than independently validated. The solver comparison measures identification against solver-specific targets, not the physical accuracy of either solver. No statistical significance or long-term stability guarantee is claimed.

## Development and AI contribution

- `hysteresis_identification.m` — **Human-developed, with AI assistance in coding.** The original identification workflow was developed by the repository author.
- `hysteresis_identification_sweep.m` and `analyze_hysteresis_results.m` — **Entirely AI-written, human-verified.** The repository author ran and verified the scripts and their resulting outputs.
- The README documentation was prepared with AI assistance using the recorded project results.
