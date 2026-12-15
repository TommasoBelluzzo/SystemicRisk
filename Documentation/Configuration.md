# CONFIGURATION

The configuration must be a UTF-8 JSON file containing a single object.

Throughout this document:
* `T` denotes the number of observations;
* `N` denotes the number of firms;
* `tᵢ` denotes the number of usable pre-default observations for firm `i`.

## 1. General Requirements

### Field Format

* All sections and fields are required, including those of disabled measure families.
* Field names are case-sensitive.
* Missing, unknown or duplicate fields are invalid; no implicit defaults apply.
* All fields must satisfy their types, domains and configuration dependencies.

### Data Format

* Type coercion is not allowed.
* Values equal to `null` are invalid.
* Paths may be absolute or relative to the project root.
* Booleans must be `true` or `false`.
* Strings must be non-empty and trimmed; string comparisons are case-sensitive, except where filesystem rules apply.
* Both `integer` and `decimal` values must be finite JSON numbers; `integer` values must have no fractional part.
* Rates, proportions and quantiles are expressed in decimals; windows, lags and steps are integers, unless stated otherwise.

Dataset-independent constraints apply to all configuration fields.\
Dataset-dependent constraints and data requirements apply only to enabled measure families and active calculations.

## 2. Structure

| Name         | Type     | Description                                  |
| ------------ | -------- | -------------------------------------------- |
| `execution`  | `object` | The input, output and execution settings.    |
| `measures`   | `object` | The settings for each measure family.        |
| `comparison` | `object` | The comparative analysis settings.           |
| `analysis`   | `object` | The plot selection and presentation settings. |

* The `execution.dataset` field must identify an existing MAT file complying with [Dataset.md](Dataset.md).
* The `execution.output_directory` must identify a writable directory; it is created if it does not exist.
* A new result directory is created under `execution.output_directory` for each execution that passes initial validation; existing directories are never overwritten.
* Result directories use the format `yyyyMMdd_HHmmss_SSS_<guid>`, where the timestamp corresponds to the local execution start time and the GUID is a lowercase 32-character hexadecimal identifier.
* Completed result directories contain the preprocessed dataset (`dataset.mat`), the original configuration (`configuration.json`), the execution manifest (`execution.mat`) and one MAT file per completed measure family.
* The manifest records execution status and local-time-zone timestamps. Comparison is computed automatically when eligible.

## 3. Execution

| Name               | Type                  | Domain                                  | Description                                                                |
| ------------------ | --------------------- | --------------------------------------- | -------------------------------------------------------------------------- |
| `dataset`          | `string`              | Existing MAT file path.                 | The path to the input MAT dataset.                                        |
| `output_directory` | `string`              | Writable directory path.                | The parent directory for execution results.                               |
| `mode`             | `string`              | Either `parallel` or `serial`.          | The execution mode.                                                        |
| `parallel_profile` | `string`              | MATLAB parallel profile name or `auto`. | The parallel profile; `auto` corresponds to the MATLAB default.            |
| `workers`          | `integer` or `string` | Nonzero integer or `auto`.              | The worker allocation request (see below).                                 |
| `random_seed`      | `integer`             | Value in range `[0, 4294967295]`.       | The random seed used for reproducibility.                                  |
| `show_progress`    | `boolean`             | Either `true` or `false`.               | A flag indicating whether execution progress is displayed.                 |

### Execution Mode and Worker Allocation

* `serial` always runs on the MATLAB client, without inspecting, creating, terminating or reconfiguring a parallel pool. The `parallel_profile` and `workers` fields remain required and validated but do not affect execution.
* `parallel` resolves the worker request against the selected process-based MATLAB cluster profile. The literal `auto` for `parallel_profile` selects the MATLAB default profile. Thread-based pools are not supported.
* `workers = 1` runs serially even when `mode` is `parallel`; no Parallel Computing Toolbox or cluster lookup is required. Other parallel requests require an installed and licensed Parallel Computing Toolbox.

Let `C` denote the configured capacity (`parcluster(profile).NumWorkers`) of the selected cluster. For local profiles, this is the configured worker limit, normally based on physical CPU cores; for remote profiles, it is the cluster's configured worker capacity. It is not a measurement of currently idle CPU cores, available memory or available licenses.

| `workers` | Effective concurrency |
| --------- | --------------------- |
| `1` | Serial execution. |
| `-1` | `C` (all configured worker slots). |
| Integer less than `-1` | `max(1, C + 1 + workers)` (Joblib convention; `-2` leaves one slot unused). |
| Integer greater than `1` | `min(workers, C)` (cap the request at capacity). |
| `auto` | Reuse a compatible pool or let MATLAB determine the default pool size. |
| `0` | Invalid. |

For example, with `C = 8`:

| `workers` | Effective concurrency | Execution mode |
| --------- | --------------------- | -------------- |
| `1` | 1 | `serial` |
| `-1` | 8 | `parallel` |
| `-2` | 7 | `parallel` |
| `-3` | 6 | `parallel` |
| `-8` | 1 | `serial` |
| `4` | 4 | `parallel` |
| `12` | 8 | `parallel` |

A resolved concurrency of one runs serially, without creating a numeric-request pool. For `auto`, MATLAB may determine that only one worker can be started when opening the default pool; in that case calculations run serially and the pool is left available for later use. A compatible existing single-worker pool under `auto` is also left untouched. Numeric requests of two or more resolved workers request that exact pool size; cluster scheduling, licensing or resource failures are not silently retried with a smaller count.

Compatible idle process pools are reused; incompatible idle pools may be replaced. Busy pools are not replaced. Recovery after pool loss requests the original effective parallel worker count rather than silently changing execution mode. Reducing the worker count leaves worker slots unused but does not reserve CPU cores exclusively for other applications.

The archived `configuration.json` preserves the requested mode and worker value. The execution manifest records `Workers = 0` for serial computation (including fallback), and the actual worker count and profile for parallel computation.

## 4. Measures

A configuration must be supplied for each measure family.\
Each configuration requires the following common fields in addition to the family-specific fields:

| Name      | Type      | Domain                    | Description                                                                       |
| --------- | --------- | ------------------------- | --------------------------------------------------------------------------------- |
| `enabled` | `boolean` | Either `true` or `false`. | A flag indicating whether the measures of the family are computed.                |

* At least one measure family must be enabled when running computations.

### 4.1. Bubbles Detection (`bubbles_detection`)

| Name                  | Type                  | Domain                                          | Description                                                                |
| --------------------- | --------------------- | ----------------------------------------------- | -------------------------------------------------------------------------- |
| `cv_quantile`         | `decimal`             | Value in range `[0.90, 0.99]`.                  | The critical-value quantile.                                               |
| `max_lag`             | `integer`             | Value in range `[0, 10]`.                       | The maximum lag order.                                                     |
| `lag_selection`       | `string`              | One of `aic`, `bic`, `fixed`, `fpe` or `hqic`.  | The lag selection criterion.                                               |
| `min_bubble_duration` | `integer` or `string` | Value in range `[10, ceil(0.2 × tᵢ)]` or `auto`. | Minimum number of consecutive critical-value exceedances required to retain an episode; `auto` uses `max(10, 2 × floor(ln(tᵢ)))`. |
| `max_bubble_gap`      | `integer`             | Value greater than or equal to `5`.              | Maximum number of intervening observations between retained episodes for them to be merged (default example: `10`). |
| `iterations` | `integer` | Value in range `[100, 10000]`. | Number of wild bootstrap replications (default example: `500`). |

* Critical values are estimated using the wild bootstrap on the full retained pre-default sample of each firm. The same simulated trajectories provide pointwise, horizon-specific expanding ADF thresholds before the target minimum window and the original constant BSADF threshold thereafter; calibration is retrospective.
* `tᵢ` is the number of retained pre-default observations for firm `i`; the upper duration bound applies to explicit integer settings.
* The target minimum regression window is `wᵢ = floor((0.01 + 1.8 / sqrt(tᵢ)) × tᵢ)` and must satisfy `wᵢ >= 2 × max_lag + 4`. The initial minimum is `kᵢ = min(wᵢ, max(round(wᵢ^(1/1.81)), 5, 2 × max_lag + 4))`. Observations before `kᵢ` are unavailable (`NaN`); from `kᵢ` to `wᵢ - 1`, the statistic is the ADF statistic of the expanding prefix. From `wᵢ` onward, the original BSADF regression windows and threshold are unchanged. The expanding stage is a heuristic extension, not the original PSY test; its pointwise thresholds do not establish joint false-positive control. Aggregate indicators use only firms with finite statistics. Early episodes may affect subsequent episode classification. Both windows depend on the final retained sample length, so historical estimates may change when the sample is extended.
* Episode duration filtering precedes merging. A merged episode includes all intervening observations. Both parameters refer to observations, not calendar days.

### 4.2. Component (`component`)

| Name                      | Type      | Domain                         | Description                                                      |
| ------------------------- | --------- | ------------------------------ | ---------------------------------------------------------------- |
| `window_length`           | `integer` | Value in range `[21, 252]`.    | The rolling window length.                                       |
| `catfin_confidence_level` | `decimal` | Value in range `[0.90, 0.99]`. | The `CATFIN` confidence level.                                   |
| `catfin_decay_factor`     | `decimal` | Value in range `[0.50, 0.99]`. | The `CATFIN` exponential decay factor.                           |
| `catfin_gpd_threshold`    | `decimal` | Value in range `[0.01, 0.10]`. | The target fraction of loss-tail observations for the `CATFIN` GPD fit. |
| `absorption_fraction`     | `decimal` | Value in range `[0.2, 0.8]`.   | The `Absorption Ratio` component fraction.                       |
| `surprise_quantile`       | `decimal` | Value in range `(0.5, 1)`.     | The `Correlation Surprise` and `Turbulence Index` plot quantile. |

Configuration validation requires `k = round(window_length * catfin_gpd_threshold)` to satisfy `2 <= k < window_length` and `1 - catfin_confidence_level <= k / window_length` (within floating-point tolerance). These dependencies apply even when Component is disabled.

Each full rolling window must supply at least two distinct finite strict GPD exceedances, and `1 - catfin_confidence_level` must not exceed their empirical probability. Ties can reduce the actual count below `k`. Ineligible expanding windows yield unavailable GPD estimates, without increasing the configured fraction. CATFIN does not assign estimates from future initial-window observations to earlier dates. Its PCA uses complete rows of available VaR estimators; unavailable rows remain `NaN`. The Comparison cutoff must exclude unavailable CATFIN observations if Component participates.

### 4.3. Connectedness (`connectedness`)

| Name                   | Type      | Domain                         | Description                                             |
| ---------------------- | --------- | ------------------------------ | ------------------------------------------------------- |
| `window_length`        | `integer` | Value in range `[21, 252]`.    | The rolling window length.                              |
| `granger_significance` | `decimal` | Value in range `(0.00, 0.10]`. | The Granger-causality significance level.               |
| `robust_p_values`      | `boolean` | Either `true` or `false`.      | A flag indicating whether HAC-robust p-values are used. |
| `hac_bw`               | `decimal` | Value in range `[0.05, 0.20]`. | HAC bandwidth as a sample fraction (`0.1`).             |
| `dci_confidence_level` | `decimal` | Value in range `[0.90, 0.99]`. | The confidence level of the DCI threshold (`0.95`).      |
| `dci_simulation_iterations` | `integer` | Value in range `[100, 10000]`. | The number of DCI permutations per execution (`500`). |

The DCI threshold is the empirical quantile of simulated DCI values obtained by jointly permuting the rows of the first complete rolling window once per Connectedness execution. This preserves contemporaneous dependence and marginal return distributions but destroys temporal ordering, including serial dependence and volatility clustering. The resulting scalar benchmark is persisted as `DCIThreshold` and applied to all rolling windows; exceedance is defined by a strictly greater observed DCI. It does not adapt to changing contemporaneous dependence, active firm availability or expanding window lengths. For dates preceding the end of the reference window, the benchmark uses future observations and must not be interpreted as a real-time threshold.

### 4.4. Cross-Entropy (`cross_entropy`)

| Name                    | Type      | Domain                           | Description                               |
| ----------------------- | --------- | -------------------------------- | ----------------------------------------- |
| `window_length`         | `integer` | Value in range `[21, 252]`.      | The rolling window length.                |
| `entity_type`           | `string`  | Either `firms` or `groups`.      | The entity aggregation level.             |
| `recovery_rate`         | `decimal` | Value in range `(0, 1]`.         | The recovery rate.                        |
| `probability_weighting` | `string`  | Either `equal` or `exponential`. | The default-probability weighting method. |
| `distribution`          | `string`  | Either `normal` or `student_t`.  | The CIMDO reference distribution.         |
| `decay_factor` | `decimal` | Value in range `(0, 1)`. | Exponential probability weighting decay (`0.98`); used only for exponential weighting. |
| `full_limit` | `integer` | Value in range `[10, 14]`. | Maximum full-universe portfolio size (`10`). |
| `reduced_size` | `integer` | One of `4`, `6` or `8`. | Ranked portfolio size (`6`). |

### 4.5. Cross-Quantilogram (`cross_quantilogram`)

| Name                     | Type      | Domain                                                                   | Description                                        |
| ------------------------ | --------- | ------------------------------------------------------------------------ | -------------------------------------------------- |
| `window_length`          | `integer` | Value in range `[21, 252]`.                                              | Trailing rolling window length for CQI and PCQI.   |
| `quantile`               | `decimal` | Value in range `[0.01, 0.10]`.                                           | The lower-tail quantile.                           |
| `max_lag`                | `integer` | Value in range `[10, 60]`.                                               | The maximum lag order.                             |
| `confidence_method`      | `string`  | Either `stationary_bootstrap` or `self_normalization`.                   | The confidence-bound estimation method.            |
| `significance_level_sb`  | `decimal` | Value in range `(0, 0.10]`.                                              | The stationary bootstrap significance level.       |
| `bootstrap_iterations`   | `integer` | Value in range `[10, 1000]`.                                             | The number of stationary bootstrap replications.   |
| `significance_level_sn`  | `decimal` | One of `0.005`, `0.01`, `0.025`, `0.05` or `0.10`.                       | The self-normalization significance level.         |
| `min_subsample_fraction` | `decimal` | One of `0.00`, `0.01`, `0.03`, `0.05`, `0.10`, `0.15`, `0.20` or `0.30`. | The self-normalization minimum subsample fraction. |

The fields `significance_level_sb` and `bootstrap_iterations` apply only when `confidence_method` is `stationary_bootstrap`.\
The fields `significance_level_sn` and `min_subsample_fraction` apply only when `confidence_method` is `self_normalization`.

* The rolling window must fit the dataset and exceed `max_lag` by at least two observations.
* CQI and its From/To indicators use point estimates across all ordered pairs of active firms and lags from `1` to `max_lag`. PCQI and its From/To indicators are computed only when state variables are available, using lagged state-variable quantile hits as controls. The confidence settings affect only the original lag-indexed firm-benchmark measures.
* Indices are unavailable before the first complete window. Defaulted firms are excluded from their default date. Undefined link estimates propagate to affected directional means and the aggregate; they are not treated as zero. A zero aggregate has no relative contribution shares.
* CQI and PCQI participate in comparative analysis; the cutoff must exclude structural warm-up and all retained indicators must be finite.

### 4.6. Cross-Sectional (`cross_sectional`)

| Name                         | Type      | Domain                         | Description                                                                    |
| ---------------------------- | --------- | ------------------------------ | ------------------------------------------------------------------------------ |
| `confidence_level`           | `decimal` | Value in range `[0.90, 0.99]`. | The tail-risk confidence level.                                                |
| `caviar_shock`              | `decimal` | Value in range `[0.5, 5.0]`.   | The `CAViaR` impulse-response shock magnitude in standard-deviation units.    |
| `market_decline`             | `decimal` | Value in range `[0.1, 0.6]`.   | The market decline magnitude used for LRMES.                                   |
| `capital_adequacy_ratio`     | `decimal` | Value in range `[0.03, 0.20]`. | The capital adequacy ratio.                                                    |
| `separate_accounts_fraction` | `decimal` | Value in range `[0.0, 1.0]`.   | The fraction of separate accounts retained in liabilities.                     |
| `liability_roll_months`      | `integer` | Value in range `[0, 6]`.       | The liability roll interval in calendar months; `0` corresponds to no rolling. |
| `dcc_q` | `integer` | Integer greater than or equal to `1`. | DCC innovation order (`1`). |
| `dcc_p` | `integer` | Integer greater than or equal to `1`. | DCC persistence order (`1`). |
| `arch_q` | `integer` or `array` | Positive integer or array of two positive integers. | ARCH order for market and firm, respectively; a scalar applies to both (`1`). |
| `garch_p` | `integer` or `array` | Positive integer or array of two positive integers. | GARCH order for market and firm, respectively; a scalar applies to both (`1`). |

The pre-default sample must support the configured DCC and GJR-GARCH orders; the runner rejects insufficient observations.

The `separate_accounts_fraction` value applies only when `SeparateAccounts` is available.

CAViaR impulse responses use a fixed horizon of 200 observations and pointwise 95% normal-approximation confidence bands.

### 4.7. Default (`default`)

| Name                            | Type                 | Domain                                              | Description                                                                          |
| ------------------------------- | -------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `window_length`                 | `integer`            | Value in range `[21, 252]`.                         | The rolling window length.                                                           |
| `option_pricing_model`          | `string`             | Either `black_scholes_merton` or `gram_charlier`.   | The structural option pricing model.                                                 |
| `time_to_maturity`              | `decimal`            | Positive number.                                    | Structural default barrier maturity in years.                                        |
| `long_short_liabilities_ratio`  | `decimal` or `array` | Positive number or array of `N` positive numbers.   | The long-term to short-term liabilities ratio.                                       |
| `capital_adequacy_ratio`        | `decimal`            | Value in range `[0.03, 0.20]`.                      | The capital adequacy ratio.                                                          |
| `systematic_factors`            | `integer`            | Value in range `[2, min(N, window_length - 1)]`.    | The number of `Distress Insurance Premium` systematic factors.                       |
| `minu`                          | `decimal`            | Value in range `[0.000001, 1)`.                     | The minimum idiosyncratic variance in the `Distress Insurance Premium` factor model. |
| `loss_given_default`            | `decimal`            | Value in range `(0.0, 1.0]`.                        | The `Distress Insurance Premium` mean loss given default.                            |
| `lgd_samples`                   | `integer`            | Value in range `[500, 10000]`.                      | The maximum number of portfolio scenarios per `Distress Insurance Premium` LGD simulation batch. |
| `importance_sampling_threshold` | `decimal`            | Value in range `[0.05, 0.20]`.                      | The `Distress Insurance Premium` importance-sampling loss threshold.                 |
| `simulation_samples`            | `integer`            | Value in range `[50, 1000]`                         | The `Distress Insurance Premium` simulation sample count.                            |
| `simulation_iterations`         | `integer`            | Value in range `[5, 100]`.                          | The `Distress Insurance Premium` simulation iteration count.                         |
| `scca_confidence_level`         | `decimal`            | Value in range `[0.90, 0.99]`.                      | The `Systemic Contingent Claims Analysis` confidence level.                          |

SCCA uses the fixed quantile grid `[0.90, 0.925, 0.95, 0.975, 0.99]`, retaining values greater than or equal to `scca_confidence_level`.

If `long_short_liabilities_ratio` is an array, its elements must follow the order of `FirmNames`.

The `minu` parameter bounds the systematic variance of each firm by `1 - minu`. The supplied configuration uses `0.005` (0.5% minimum idiosyncratic variance). This is a numerical stabilization parameter, not a calibrated estimate of firm-specific risk.

The Distress Insurance Premium (DIP) uses a fixed one-year default horizon and the constant-hazard approximation `PD = 1 - exp(-CDS / LGD)`, with annualized CDS spreads expressed in decimals. This horizon is independent of `time_to_maturity`, which applies to the structural default barrier.

The configured `loss_given_default` is the mean of a symmetric triangular distribution bounded by `max(0, 2 * LGD - 1)` and `min(1, 2 * LGD)`. At LGD = 1, loss given default is deterministic. LGDs are drawn independently across firms and portfolio scenarios, independently of the default events and systematic factors. Default-event twisting uses mean LGD loss weights; the payoff uses realized LGDs. Each iteration generates `simulation_samples` systematic-factor draws and the same number of conditional default and LGD scenarios per draw. `lgd_samples` limits the number of scenarios processed in a batch; it does not change the total simulation budget. Existing configurations remain valid, but changing the batch size can change the random-number sequence. DIP estimates the expected portfolio loss in scenarios where the loss fraction strictly exceeds `importance_sampling_threshold`; it is not the expected excess over that threshold.

The factor-loading iteration uses an RMS uniqueness-change tolerance of `0.01` and a maximum of 100 iterations. The importance-sampling proposal includes a 10% standard-normal component to preserve support and bound systematic-factor likelihood ratios. If a mixture proposal cannot be fitted reliably, a valid previous proposal or the standard normal is used; the default and LGD model is unchanged.

### 4.8. Liquidity (`liquidity`)

| Name                               | Type      | Domain                                                           | Description                                                |
| ---------------------------------- | --------- | ---------------------------------------------------------------- | ---------------------------------------------------------- |
| `long_window_length`               | `integer` | Value in range `[90, 252]`.                                      | The long window length.                                    |
| `medium_window_length`             | `integer` | Value in range `[21, 89]`.                                       | The medium window length.                                  |
| `short_window_length`              | `integer` | Value in range `[5, 20]`.                                        | The short window length.                                   |
| `mem_type`                         | `string`  | One of `baseline`, `asymmetric`, `asymmetric_power` or `spline`. | The `Illiquidity Measure` multiplicative error model.      |
| `mem_q` | `integer` | Integer greater than or equal to `1`. | MEM first order (`1`). |
| `mem_p` | `integer` | Integer greater than or equal to `1`. | MEM second order (`1`). |
| `roll_sweeps`                      | `integer` | Value in range `[100, 1000]`.                                     | The number of `Roll Implicit Spread` Gibbs sampler sweeps. |
| `roll_initial_innovation_variance` | `decimal` | Value in range `(0.0, ∞)`.                                       | The `Roll Implicit Spread` initial innovation variance.    |

The `long_window_length` value must be at least twice `medium_window_length`, and `medium_window_length` must be at least twice `short_window_length`.

### 4.9. Regime Switching (`regime_switching`)

| Name           | Type      | Domain                    | Description                                                |
| -------------- | --------- | ------------------------- | ---------------------------------------------------------- |
| `two_states`   | `boolean` | Either `true` or `false`. | A flag indicating whether the two-state model is fitted.   |
| `three_states` | `boolean` | Either `true` or `false`. | A flag indicating whether the three-state model is fitted. |
| `four_states`  | `boolean` | Either `true` or `false`. | A flag indicating whether the four-state model is fitted.  |

At least one of `two_states`, `three_states` or `four_states` must be `true` when `enabled` is `true`.

### 4.10. Spillover (`spillover`)

| Name               | Type      | Domain                                | Description                                     |
| ------------------ | --------- | ------------------------------------- | ----------------------------------------------- |
| `window_length`    | `integer` | Value in range `[21, 252]`.           | The rolling window length.                      |
| `fevd_type`        | `string`  | Either `generalized` or `orthogonal`. | The forecast error variance decomposition type. |
| `var_lags`         | `integer` | Value in range `[1, 3]`.              | The VAR lag order.                              |
| `forecast_horizon` | `integer` | Value in range `[1, 10]`.             | The forecast horizon.                           |

### 4.11. Tail Dependence (`tail_dependence`)

| Name                     | Type      | Domain                         | Description                                                    |
| ------------------------ | --------- | ------------------------------ | -------------------------------------------------------------- |
| `window_length`          | `integer` | Value in range `[21, 252]`.    | The rolling window length.                                     |
| `tail_fraction`          | `decimal` | Value in range `[0.05, 0.20]`. | The selected-tail fraction.                                    |
| `tail_direction` | `string` | Either `lower` or `upper`. | Direction for asymptotic dependence (`lower`); does not change FRM quantiles. |
| `min_window_fraction` | `decimal` | Value in range `[0.10, 0.30]`. | Target minimum fraction of the sample for the expanded dependence window (`0.3`); effective window must be shorter than the sample. |
| `initial_sample_penalty` | `decimal` | Value in range `[0.0, 1.0)`.   | The initial tail-dependence penalty multiplier.                |
| `frm_quantile`           | `decimal` | Value in range `[0.01, 0.10]`. | The `Financial Risk Meter` quantile.                           |
| `frm_max_steps`          | `integer` | Value in range `[50, 1000]`.   | The maximum number of `Financial Risk Meter` regression steps. |

## 5. Comparative Analysis

| Name                      | Type      | Domain                                   | Description                                                        |
| ------------------------- | --------- | ---------------------------------------- | ------------------------------------------------------------------ |
| `cutoff`                  | `integer` | Value in range `[1, T - 99]`.            | The index of the first retained observation (one-based).           |
| `granger_weight`          | `decimal` | Value in range `[0.0, ∞)`.               | The Granger-causality score weight.                                |
| `logistic_weight`         | `decimal` | Value in range `[0.0, ∞)`.               | The logistic regression score weight.                              |
| `predictive_power_weight` | `decimal` | Value in range `[0.0, ∞)`.               | The Predictive Power Score weight.                                 |
| `price_discovery_weight`  | `decimal` | Value in range `[0.0, ∞)`.               | The price discovery score weight.                                  |
| `max_lag`                 | `integer` | Integer greater than or equal to `1`.    | The maximum lag order.                                             |
| `lag_selection`           | `string`  | One of `aic`, `bic`, `fpe` or `hqic`.    | The lag selection criterion.                                       |
| `granger_significance`    | `decimal` | Value in range `[0.01, 0.10]`.           | The Granger-causality significance level.                          |
| `adjusted_mcfadden_r2`    | `boolean` | Either `true` or `false`.                | A flag indicating whether the adjusted McFadden pseudo-R² is used. |
| `predictive_power_folds`  | `integer` | Value in range `[2, 10]`.                | The number of `Predictive Power Score` cross-validation folds.     |
| `price_discovery_metric`  | `string`  | Either `gonzalo_granger` or `hasbrouck`. | The price discovery metric.                                        |

* Comparison runs automatically after all enabled families have been attempted and any requested family analyses performed, provided at least two eligible families completed successfully. Cancellation prevents further execution.
* Comparison consumes finalized, unsmoothed indicators. Its standardized time series, similarity matrices and applicable scores are saved in `comparison.mat`; plots are saved in `analysis` if requested.
* Comparison is included in the manifest once eligible. A computation or analysis failure is recoverable and makes the execution partial.
* Retained indicators must be finite. Constant indicators standardize to zero; undefined pairwise diagnostics have no wins. Crisis-based scoring requires both crisis and non-crisis observations in the retained sample.
* At least one score weight must be positive; a value of `0` disables the corresponding scoring method.
* Successfully completed participating families must use identical values for semantically equivalent configuration parameters. This is checked when Comparison starts, not when loading the configuration.

## 6. Analysis

| Name | Type | Description |
| ---- | ---- | ----------- |
| `smoothing_window` | `integer` | The positive odd smoothing window for plotted series. |
| `tests_significance` | `decimal` | Significance level in `(0, 1)` for dataset diagnostic tests (Shapiro, ARCH and Ljung–Box); supplied value `0.05`. |
| `dataset` | `boolean` | Analyze the dataset before computation. |
| `measures` | `array` | Zero or more case-sensitive identifiers from `measures`. Unknown identifiers are rejected. |
| `comparison` | `boolean` | Analyze Comparison if it was successfully computed. |

* The required `analysis` object is independent of computation. Disabled measure families are not analyzed even if listed; repeated identifiers do not repeat analysis. An empty array selects no measure analysis. Comparison computation and its participation rules are unchanged.
* The `smoothing_window` value must be a positive odd integer and, when analysis is potentially requested, must not exceed the dataset observation count; a value of `1` disables smoothing.
* Enabled measure families are processed alphabetically by identifier. Each selected family is analyzed immediately after successful computation, validation and persistence. Comparison remains the last computational stage.
* Figures are maximized, saved as native MATLAB FIG files in the execution directory's `analysis` subdirectory and closed. Analysis succeeds if at least one figure is saved; individual plotting and saving failures are counted, and their exceptions are recorded in `Errors` even when the analysis succeeds.
* Computation or analysis failures do not prevent subsequent enabled families from being attempted. Explicit cancellation stops execution; fatal infrastructure failures are propagated.
* The schema-version-5 manifest records `ExpectedFamilies`, `CompletedFamilies`, `ExpectedAnalysisFamilies`, `AnalyzedFamilies`, `DatasetAnalysisRequested`, `DatasetAnalyzed`, `ComparisonAnalysisRequested`, per-attempt `PlotCounts` and recoverable/fatal `Errors`. Each recorded exception retains its identifier, message, stack, nested causes and extended MATLAB diagnostic report. Expected analysis includes selected enabled families and, once eligible, Comparison if requested. Skipped analysis has no plot-count entry and does not affect status. Status is `running`, `completed`, `partial`, `failed` or `cancelled`. Partial executions have at least one completed family and an unsuccessful computation or requested analysis. An execution with no completed families is failed unless cancelled.
* Open saved FIG files with MATLAB. Interactive sequence figures require the SystemicRisk source directories on the MATLAB search path and the original compatible plotting functions. A FIG file does not embed the source code of its callbacks.
