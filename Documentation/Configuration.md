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
| `workers`          | `integer` or `string` | Positive integer or `auto`.             | The number of workers; `auto` uses the compatible pool or profile default. |
| `random_seed`      | `integer`             | Value in range `[0, 4294967295]`.       | The random seed used for reproducibility.                                  |
| `show_progress`    | `boolean`             | Either `true` or `false`.               | A flag indicating whether execution progress is displayed.                 |

The fields `parallel_profile` and `workers` apply only in parallel mode.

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
| `cv_method`           | `string`              | Either `finite_sample` or `wild_bootstrap`.     | The critical-value estimation method.                                      |
| `cv_quantile`         | `decimal`             | Value in range `[0.90, 0.99]`.                  | The critical-value quantile.                                               |
| `max_lag`             | `integer`             | Value in range `[0, 10]`.                       | The maximum lag order.                                                     |
| `lag_selection`       | `string`              | One of `aic`, `bic`, `fixed`, `fpe` or `hqic`.  | The lag selection criterion.                                               |
| `min_bubble_duration` | `integer` or `string` | Value in range `[3, ceil(0.2 × tᵢ)]` or `auto`. | The minimum bubble duration; `auto` corresponds to a sample-derived value. |

### 4.2. Component (`component`)

| Name                      | Type      | Domain                         | Description                                                      |
| ------------------------- | --------- | ------------------------------ | ---------------------------------------------------------------- |
| `window_length`           | `integer` | Value in range `[21, 252]`.    | The rolling window length.                                       |
| `catfin_confidence_level` | `decimal` | Value in range `[0.90, 0.99]`. | The `CATFIN` confidence level.                                   |
| `catfin_decay_factor`     | `decimal` | Value in range `[0.50, 0.99]`. | The `CATFIN` exponential decay factor.                           |
| `catfin_gpd_threshold`    | `decimal` | Value in range `[0.01, 0.10]`. | The `CATFIN` GPD threshold parameter.                            |
| `absorption_fraction`     | `decimal` | Value in range `[0.2, 0.8]`.   | The `Absorption Ratio` component fraction.                       |
| `surprise_quantile`       | `decimal` | Value in range `(0.5, 1)`.     | The `Correlation Surprise` and `Turbulence Index` plot quantile. |

### 4.3. Connectedness (`connectedness`)

| Name                   | Type      | Domain                         | Description                                             |
| ---------------------- | --------- | ------------------------------ | ------------------------------------------------------- |
| `window_length`        | `integer` | Value in range `[21, 252]`.    | The rolling window length.                              |
| `granger_significance` | `decimal` | Value in range `(0.00, 0.10]`. | The Granger-causality significance level.               |
| `robust_p_values`      | `boolean` | Either `true` or `false`.      | A flag indicating whether HAC-robust p-values are used. |
| `dci_threshold`        | `decimal` | Value in range `(0.00, 0.20]`. | The degree of connectedness plot threshold.             |

### 4.4. Cross-Entropy (`cross_entropy`)

| Name                    | Type      | Domain                           | Description                               |
| ----------------------- | --------- | -------------------------------- | ----------------------------------------- |
| `window_length`         | `integer` | Value in range `[21, 252]`.      | The rolling window length.                |
| `entity_type`           | `string`  | Either `firms` or `groups`.      | The entity aggregation level.             |
| `recovery_rate`         | `decimal` | Value in range `(0, 1]`.         | The recovery rate.                        |
| `probability_weighting` | `string`  | Either `equal` or `exponential`. | The default-probability weighting method. |
| `distribution`          | `string`  | Either `normal` or `student_t`.  | The CIMDO reference distribution.         |

### 4.5. Cross-Quantilogram (`cross_quantilogram`)

| Name                     | Type      | Domain                                                                   | Description                                        |
| ------------------------ | --------- | ------------------------------------------------------------------------ | -------------------------------------------------- |
| `quantile`               | `decimal` | Value in range `[0.01, 0.10]`.                                           | The lower-tail quantile.                           |
| `max_lag`                | `integer` | Value in range `[10, 60]`.                                               | The maximum lag order.                             |
| `confidence_method`      | `string`  | Either `stationary_bootstrap` or `self_normalization`.                   | The confidence-bound estimation method.            |
| `significance_level_sb`  | `decimal` | Value in range `(0, 0.10]`.                                              | The stationary bootstrap significance level.       |
| `bootstrap_iterations`   | `integer` | Value in range `[10, 1000]`.                                             | The number of stationary bootstrap replications.   |
| `significance_level_sn`  | `decimal` | One of `0.005`, `0.01`, `0.025`, `0.05` or `0.10`.                       | The self-normalization significance level.         |
| `min_subsample_fraction` | `decimal` | One of `0.00`, `0.01`, `0.03`, `0.05`, `0.10`, `0.15`, `0.20` or `0.30`. | The self-normalization minimum subsample fraction. |

The fields `significance_level_sb` and `bootstrap_iterations` apply only when `confidence_method` is `stationary_bootstrap`.\
The fields `significance_level_sn` and `min_subsample_fraction` apply only when `confidence_method` is `self_normalization`.

Cross Quantilogram does not participate in comparative analysis.

### 4.6. Cross-Sectional (`cross_sectional`)

| Name                         | Type      | Domain                         | Description                                                                    |
| ---------------------------- | --------- | ------------------------------ | ------------------------------------------------------------------------------ |
| `confidence_level`           | `decimal` | Value in range `[0.90, 0.99]`. | The tail-risk confidence level.                                                |
| `market_decline`             | `decimal` | Value in range `[0.1, 0.6]`.   | The market decline magnitude used for LRMES.                                   |
| `capital_adequacy_ratio`     | `decimal` | Value in range `[0.03, 0.20]`. | The capital adequacy ratio.                                                    |
| `separate_accounts_fraction` | `decimal` | Value in range `[0.0, 1.0]`.   | The fraction of separate accounts retained in liabilities.                     |
| `liability_roll_months`      | `integer` | Value in range `[0, 6]`.       | The liability roll interval in calendar months; `0` corresponds to no rolling. |

The `separate_accounts_fraction` value applies only when `SeparateAccounts` is available.

### 4.7. Default (`default`)

| Name                            | Type                 | Domain                                            | Description                                                                          |
| ------------------------------- | -------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `window_length`                 | `integer`            | Value in range `[21, 252]`.                       | The rolling window length.                                                           |
| `option_pricing_model`          | `string`             | Either `black_scholes_merton` or `gram_charlier`. | The structural option pricing model.                                                 |
| `long_short_liabilities_ratio`  | `decimal` or `array` | Positive number or array of `N` positive numbers. | The long-term to short-term liabilities ratio.                                       |
| `capital_adequacy_ratio`        | `decimal`            | Value in range `[0.03, 0.20]`.                    | The capital adequacy ratio.                                                          |
| `systematic_factors`            | `integer`            | Value in range `[2, N]`.                          | The number of `Distress Insurance Premium` systematic factors.                       |
| `minimum_uniqueness`            | `decimal`            | Value in range `[0.000001, 1)`.                   | The minimum idiosyncratic variance in the `Distress Insurance Premium` factor model. |
| `loss_given_default`            | `decimal`            | Value in range `(0.0, 1.0]`.                      | The `Distress Insurance Premium` loss given default.                                 |
| `importance_sampling_threshold` | `decimal`            | Value in range `[0.05, 0.20]`.                    | The `Distress Insurance Premium` importance-sampling loss threshold.                 |
| `simulation_samples`            | `integer`            | Value in range `[50, 1000]`.                      | The `Distress Insurance Premium` simulation sample count.                            |
| `simulation_iterations`         | `integer`            | Value in range `[5, 100]`.                        | The `Distress Insurance Premium` simulation iteration count.                         |
| `scca_confidence_level`         | `decimal`            | Value in range `[0.90, 0.99]`.                    | The `Systemic Contingent Claims Analysis` confidence level.                          |

If `long_short_liabilities_ratio` is an array, its elements must follow the order of `FirmNames`.

`minimum_uniqueness` bounds the systematic variance of each firm by `1 - minimum_uniqueness`. The supplied configuration uses `0.005` (0.5% minimum idiosyncratic variance). This is a numerical stabilization parameter, not a calibrated estimate of firm-specific risk.

### 4.8. Liquidity (`liquidity`)

| Name                               | Type      | Domain                                                           | Description                                                |
| ---------------------------------- | --------- | ---------------------------------------------------------------- | ---------------------------------------------------------- |
| `long_window_length`               | `integer` | Value in range `[90, 252]`.                                      | The long window length.                                    |
| `medium_window_length`             | `integer` | Value in range `[21, 89]`.                                       | The medium window length.                                  |
| `short_window_length`              | `integer` | Value in range `[5, 20]`.                                        | The short window length.                                   |
| `mem_type`                         | `string`  | One of `baseline`, `asymmetric`, `asymmetric_power` or `spline`. | The `Illiquidity Measure` multiplicative error model.      |
| `roll_sweeps`                      | `integer` | Integer greater than or equal to `500`.                          | The number of `Roll Implicit Spread` Gibbs sampler sweeps. |
| `roll_initial_coefficient`         | `decimal` | Value in range `(0.0, ∞)`.                                       | The `Roll Implicit Spread` initial coefficient.            |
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
| `window_step`      | `integer` | Value in range `[1, 10]`.             | The spacing between estimation windows.         |
| `fevd_type`        | `string`  | Either `generalized` or `orthogonal`. | The forecast error variance decomposition type. |
| `var_lags`         | `integer` | Value in range `[1, 3]`.              | The VAR lag order.                              |
| `forecast_horizon` | `integer` | Value in range `[1, 10]`.             | The forecast horizon.                           |

### 4.11. Tail Dependence (`tail_dependence`)

| Name                     | Type      | Domain                         | Description                                                    |
| ------------------------ | --------- | ------------------------------ | -------------------------------------------------------------- |
| `window_length`          | `integer` | Value in range `[21, 252]`.    | The rolling window length.                                     |
| `tail_fraction`          | `decimal` | Value in range `[0.05, 0.20]`. | The lower-tail fraction.                                       |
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

* Comparison runs automatically after all enabled families have been attempted and any requested family analyses performed, provided at least two eligible families completed successfully. Cross Quantilogram is excluded. Cancellation prevents further execution.
* Comparison consumes finalized, unsmoothed indicators. Its standardized time series, similarity matrices and applicable scores are saved in `comparison.mat`; plots are saved in `analysis` if requested.
* Comparison is included in the manifest once eligible. A computation or analysis failure is recoverable and makes the execution partial.
* Retained indicators must be finite. Constant indicators standardize to zero; undefined pairwise diagnostics have no wins. Crisis-based scoring requires both crisis and non-crisis observations in the retained sample.
* At least one score weight must be positive; a value of `0` disables the corresponding scoring method.
* Successfully completed participating families must use identical values for semantically equivalent configuration parameters. This is checked when Comparison starts, not when loading the configuration.

## 6. Analysis

| Name | Type | Description |
| ---- | ---- | ----------- |
| `smoothing_window` | `integer` | The positive odd smoothing window for plotted series. |
| `dataset` | `boolean` | Analyze the dataset before computation. |
| `measures` | `array` | Zero or more case-sensitive identifiers from `measures`. Unknown identifiers are rejected. |
| `comparison` | `boolean` | Analyze Comparison if it was successfully computed. |

* The required `analysis` object is independent of computation. Disabled measure families are not analyzed even if listed; repeated identifiers do not repeat analysis. An empty array selects no measure analysis. Comparison computation and its participation rules are unchanged.
* The `smoothing_window` value must be a positive odd integer and, when analysis is potentially requested, must not exceed the dataset observation count; a value of `1` disables smoothing.
* Enabled measure families are processed alphabetically by identifier. Each selected family is analyzed immediately after successful computation, validation and persistence. Comparison remains the last computational stage.
* Figures are maximized, saved as native MATLAB FIG files in the execution directory's `analysis` subdirectory and closed. Analysis succeeds if at least one figure is saved; individual plotting and saving failures are counted.
* Computation or analysis failures do not prevent subsequent enabled families from being attempted. Explicit cancellation stops execution; fatal infrastructure failures are propagated.
* The schema-version-3 manifest records `ExpectedFamilies`, `CompletedFamilies`, `ExpectedAnalysisFamilies`, `AnalyzedFamilies`, `DatasetAnalysisRequested`, `DatasetAnalyzed`, `ComparisonAnalysisRequested`, per-attempt `PlotCounts` and recoverable/fatal `Errors`. Expected analysis includes selected enabled families and, once eligible, Comparison if requested. Skipped analysis has no plot-count entry and does not affect status. Status is `running`, `completed`, `partial`, `failed` or `cancelled`. Partial executions have at least one completed family and an unsuccessful computation or requested analysis. An execution with no completed families is failed unless cancelled.
* Open saved FIG files with MATLAB. Interactive sequence figures require the SystemicRisk source directories on the MATLAB search path and the original compatible plotting functions. A FIG file does not embed the source code of its callbacks.
