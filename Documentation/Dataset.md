# DATASET

The dataset must be a MAT file containing a single variable named `dataset` (a scalar MATLAB structure).\
Its path is specified in the [configuration](Configuration.md).

Throughout this document:
* `T` denotes the number of observations;
* `N` denotes the number of firms;
* `K` denotes the number of state variables (if provided);
* `G` denotes the number of groups (if provided);
* `C` denotes the number of crises (if provided).

All applicable dimensions must be positive integers.\
`T` must be greater than or equal to `252`.\
`N` must be greater than or equal to `3`.

## 1. General Requirements

### Data Format

* Field names are case-sensitive.
* Unknown fields are invalid.
* Unavailable optional fields must be omitted rather than supplied as empty arrays.
* Numeric arrays must be dense, real-valued and of type `double`.
* Infinities are always invalid.
* Firm-specific financial matrices must be complete before default; `NaN` is permitted from default onwards.
* Date arrays must be unzoned `datetime` arrays; non-missing dates must be at midnight (`00:00:00`).
* Strings must be non-missing, non-empty and trimmed.

### Time Series

* Observations must have daily frequency; non-trading days may be omitted.
* Observations must be aligned to `Dates` (rows) and, where applicable, `FirmNames` (columns).
* Monetary values must use a common currency and base unit (e.g. USD, not millions of USD).

## 2. Fields

### Required

| Name            | Type       | Size   | Description                                              |
| --------------- | ---------- | ------ | -------------------------------------------------------- |
| `SchemaVersion` | `double`   | Scalar | Dataset schema version; must be equal to `1`.            |
| `Dates`         | `datetime` | T × 1  | Unique, strictly increasing observation dates; no `NaT`. |
| `FirmNames`     | `string`   | 1 × N  | Unique firm identifiers (case-insensitive).              |
| `Returns`       | `double`   | T × N  | Natural logarithmic returns in decimals.                 |
| `DefaultDates`  | `datetime` | 1 × N  | Default date of each firm; `NaT` otherwise.              |
| `IndexName`     | `string`   | Scalar | Benchmark identifier.                                    |
| `IndexReturns`  | `double`   | T × 1  | Finite benchmark log returns in decimals.                |

### Optional

| Name                 | Type       | Size   | Description                                                        |
| -------------------- | ---------- | ------ | ------------------------------------------------------------------ |
| `Prices`             | `double`   | T × N  | Share prices in currency units per share; positive.                |
| `Volumes`            | `double`   | T × N  | Daily monetary traded value, not share count; non-negative.        |
| `Capitalizations`    | `double`   | T × N  | Market value of equity; nonnegative.                               |
| `RiskFreeRate`       | `double`   | T × 1  | Finite annualized decimal interest rates; negative rates allowed.  |
| `CDS`                | `double`   | T × N  | Nonnegative CDS spreads in decimals (`100` basis points = `0.01`). |
| `Assets`             | `double`   | T × N  | Book assets; nonnegative.                                          |
| `Equity`             | `double`   | T × N  | Book equity; negative values allowed.                              |
| `Liabilities`        | `double`   | T × N  | Book liabilities; nonnegative.                                     |
| `SeparateAccounts`   | `double`   | T × N  | Separate account balances; nonnegative.                            |
| `StateVariableNames` | `string`   | 1 × K  | Unique state-variable identifiers (case-insensitive).              |
| `StateVariables`     | `double`   | T × K  | Finite explanatory variables.                                      |
| `InsolvencyDates`    | `datetime` | 1 × N  | Insolvency date of each firm; `NaT` otherwise.                     |
| `Currency`           | `string`   | Scalar | Common currency; uppercase ISO 4217 code.                          |
| `Groups`             | `struct`   | Scalar | Firm classifications (see below).                                  |
| `Crises`             | `struct`   | Scalar | Crisis definitions (see below).                                    |

### Field Dependencies

* `StateVariableNames` and `StateVariables` must be supplied together.
* `Currency` must be supplied if any of `Prices`, `Volumes`, `Capitalizations`, `Assets`, `Equity`, `Liabilities` or `SeparateAccounts` is supplied.
* `Currency` accepts both current and historical ISO 4217 monetary codes; `XXX` indicates an unknown currency.

### Compact Identifiers

`FirmNames`, `IndexName`, `StateVariableNames` and `Groups.ShortNames` must contain 1–16 ASCII characters. The first character must be a letter or digit; subsequent characters may also include `_`, `-` and `.`. Adjacent separators of any combination are prohibited. Identifiers are case-insensitively unique within each field and are preserved exactly as supplied. Spaces are prohibited. `Groups.Names` and `Crises.Names` remain descriptive labels and are not subject to these restrictions.

### Balance Sheet

The following table describes the behavior for each combination of supplied fields:

| Assets Supplied | Equity Supplied | Liabilities Supplied | Behavior                                |
| :-------------: | :-------------: | :------------------: | --------------------------------------- |
| YES             | YES             | YES                  | Validate and reconstruct observations.  |
| YES             | YES             | NO                   | Derive `Liabilities = Assets - Equity`. |
| YES             | NO              | YES                  | Derive `Equity = Assets - Liabilities`. |
| NO              | YES             | YES                  | Derive `Assets = Equity + Liabilities`. |
| YES             | NO              | NO                   | Retain assets.                          |
| NO              | YES             | NO                   | Retain equity.                          |
| NO              | NO              | YES                  | Retain liabilities.                     |
| NO              | NO              | NO                   | No balance-sheet information.           |

* All supplied amounts must share the same accounting basis.
* When all three fields are supplied, missing observations are reconstructed wherever the other two values are available.
* Complete observations must satisfy the accounting identity `Assets = Liabilities + Equity` within numerical tolerance.
* Derived and reconstructed values must comply with their respective field constraints.

### Distress Dates

* Non-missing default and insolvency dates must match entries in `Dates`.
* `NaT` must be used if no corresponding distress date is known within the sample.
* At least `60` observations must precede each default or insolvency date.
* The number of defaulted firms and the number of insolvent firms must each be at most `ceil(N * 0.25)`.

## 3. Groups (Optional)

| Field        | Type     | Size  | Description                                    |
| ------------ | -------- | ----- | ---------------------------------------------- |
| `Names`      | `string` | G × 1 | Unique group names (case-insensitive).         |
| `ShortNames` | `string` | G × 1 | Unique group abbreviations (case-insensitive). |
| `Membership` | `double` | 1 × N | Integer group indices from `1` through `G`.    |

* Every firm belongs to exactly one group, and every group must have at least one member.
* Membership is static; firms belonging to the same group need not occupy contiguous columns.

```matlab
dataset.Groups.Names = ["Commercial Banks"; "Investment Banks"; "Insurance"];
dataset.Groups.ShortNames = ["CB"; "IB"; "INS"];
dataset.Groups.Membership = [1 1 2 3 2 3];
```

## 4. Crises (Optional)

| Field        | Type       | Size   | Description                             |
| ------------ | ---------- | ------ | --------------------------------------- |
| `Type`       | `string`   | Scalar | Either `events` or `ranges`.            |
| `Names`      | `string`   | C × 1  | Unique crisis names (case-insensitive). |
| `StartDates` | `datetime` | C × 1  | Inclusive start dates.                  |
| `EndDates`   | `datetime` | C × 1  | Inclusive end dates.                    |

* Dates must not be `NaT`; each start date must precede or equal its end date.
* Events: start and end dates must be equal and match an observation date.
* Ranges: each range must include at least one observation date; overlapping ranges are permitted.

## 5. Example

Given prepared `dates`, `firm_names`, `returns`, `index_name` and `index_returns`, with no known defaults:

```matlab
dataset = struct();
dataset.SchemaVersion = 1;
dataset.Dates = dates;
dataset.FirmNames = firm_names;
dataset.Returns = returns;
dataset.DefaultDates = NaT(1,size(returns,2));
dataset.IndexName = index_name;
dataset.IndexReturns = index_returns;

save("Datasets/prepared_dataset.mat","dataset");
```