# Focused parameter comparison

Usable configurations: 144/144. Complete size/iteration settings for solver and activation comparison: 24/24.

Primary metric: free-run test RMSE. All averages are arithmetic means over matched settings; lower RMSE is better. One-step test RMSE is secondary.

## Solver and activation averages

| Factor | Level | Matched settings | Mean one-step RMSE | Mean free-run RMSE | Gap vs best (%) | Wins vs best (%) | Assessment |
|---|---|---:|---:|---:|---:|---:|---|
| Integration | euler | 72 | 0.00370304 | 0.101274 | 0.00 | - | Best mean |
| Integration | ode45 | 72 | 0.00390307 | 0.110663 | 9.27 | 45.8 | Small mean gap |
| Activation | tanh | 48 | 0.00307697 | 0.0829707 | 0.00 | - | Best mean |
| Activation | relu | 48 | 0.00451196 | 0.134509 | 62.12 | 16.7 | Notable mean gap |
| Activation | sigmoid | 48 | 0.00382023 | 0.100426 | 21.04 | 37.5 | Notable mean gap |

Gap = percentage by which a level's mean free-run RMSE exceeds its factor winner. Wins = fraction of matched settings where that level has strictly lower free-run RMSE than the winner. A gap of 10.0% or more is marked as practically notable (user-configurable, not a significance test).

Selected marginal winners: **euler / tanh**, joint mean free-run RMSE 0.0783501.

Best joint average: euler / tanh, mean free-run RMSE 0.0783501.

## Hidden neurons and iteration limit

### Hidden neurons

| Hidden neurons | Overall one-step | Overall free-run | Selected one-step | Selected free-run | Overall matched blocks | Selected matched blocks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00631779 | 0.168079 | 0.00634165 | 0.165199 | 24 | 4 |
| 2 | 0.00569446 | 0.154226 | 0.00259754 | 0.0854676 | 24 | 4 |
| 3 | 0.00365155 | 0.100647 | 0.00278645 | 0.0933896 | 24 | 4 |
| 5 | 0.00262744 | 0.0893197 | 0.00175911 | 0.040304 | 24 | 4 |
| 7 | 0.00216646 | 0.0577667 | 0.0018274 | 0.0382941 | 24 | 4 |
| 10 | 0.00236062 | 0.0657727 | 0.00182783 | 0.0474459 | 24 | 4 |

OverallFreeRunRMSE: level 1 to 10 changes mean RMSE by -60.87%; lowest mean is 0.0577667 at level 7.

SelectedFreeRunRMSE: level 1 to 10 changes mean RMSE by -71.28%; lowest mean is 0.0382941 at level 7.

![Hidden neurons effect](figures/layer_size_effect.png)

### Iteration limit

| Iteration limit | Overall one-step | Overall free-run | Selected one-step | Selected free-run | Overall matched blocks | Selected matched blocks |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.00455521 | 0.137274 | 0.00361876 | 0.121672 | 36 | 6 |
| 2000 | 0.00379156 | 0.111774 | 0.00286032 | 0.0877938 | 36 | 6 |
| 3000 | 0.00346111 | 0.0895631 | 0.00249088 | 0.0528386 | 36 | 6 |
| 5000 | 0.00340434 | 0.0852621 | 0.00245669 | 0.0510958 | 36 | 6 |

OverallFreeRunRMSE: level 1000 to 5000 changes mean RMSE by -37.89%; lowest mean is 0.0852621 at level 5000.

SelectedFreeRunRMSE: level 1000 to 5000 changes mean RMSE by -58.01%; lowest mean is 0.0510958 at level 5000.

![Iteration limit effect](figures/iteration_limit_effect.png)

## Selected combination: error matrices

![Selected error matrices](figures/selected_error_heatmaps.png)

**Best observed model in the selected combination:** euler / tanh, 5 neurons, iteration limit 5000; one-step RMSE 0.00149403, free-run RMSE 0.0184477, free-run fit 98.01%.

**Best observed model in the full sweep:** ode45 / tanh, 7 neurons, iteration limit 3000; one-step RMSE 0.00146865, free-run RMSE 0.0177812, free-run fit 98.08%.

## Interpretation limits

Results use one random seed and one held-out input trajectory, reused for ranking. They do not establish statistical significance, uncertainty across independent experiments, or independent final-test performance. Matched win rates and relative gaps describe this grid only. Solver-specific target outputs differ, so lower identification RMSE does not demonstrate greater numerical or physical accuracy. Iteration limits are maximum budgets, not necessarily actual optimizer iterations. NaN cells represent unavailable/failed runs; incomplete matched blocks are omitted from averages.
