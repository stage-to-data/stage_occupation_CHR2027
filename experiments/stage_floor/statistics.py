"""Statistical models extracted from legacy stage_occupancy_analysis.

Formulas, sum coding, HC3/use_t, Type III tests, marginal weighting and
Holm correction families are preserved. No corpus loading or plots at import.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import t
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
from patsy import build_design_matrices
from itertools import combinations

def fit_location_period_hc3(
    perf_spread_df,
    metric_name=None,
    perf_actor_counts=None,
    actor_count_col="projected_n_actors",
    actor_transform="log1p",
):
    """
    Fit either:

        performance_spread ~ location * period

    or, when perf_actor_counts is provided:

        performance_spread ~ location * period + actor_count_c

    using OLS with HC3 standard errors and robust Type III tests.

    Parameters
    ----------
    perf_spread_df : pandas.DataFrame
        Performance-level dataframe containing:
        - performance_id
        - performance_spread
        - location
        - period

    metric_name : str, optional
        Name used to identify the metric in returned tables.

    perf_actor_counts : pandas.DataFrame, optional
        Performance-level dataframe containing:
        - performance_id
        - the actor-count column specified by actor_count_col

        There must be at most one row per performance_id.

        When omitted, the base model without actor count is fitted.

    actor_count_col : str, default="projected_n_actors"
        Name of the performance-level aggregated actor-count column in
        perf_actor_counts.

    actor_transform : {"log1p", "raw"}, default="log1p"
        Transformation applied to actor count before centring.

        "log1p":
            log(1 + actor count)

        "raw":
            untransformed actor count

        Ignored when perf_actor_counts is None.

    Returns
    -------
    dict
        Contains:
        - data
        - model_ols
        - model_hc3
        - anova_hc3
        - coefficients
        - cell_counts
        - formula
        - uses_actor_control
        - actor_count_col
        - actor_transform
        - actor_reference_value
    """

    required_columns = {
        "performance_id",
        "performance_spread",
        "location",
        "period",
    }

    missing_columns = required_columns.difference(
        perf_spread_df.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns in perf_spread_df: "
            f"{sorted(missing_columns)}"
        )

    if actor_transform not in {"log1p", "raw"}:
        raise ValueError(
            "actor_transform must be either 'log1p' or 'raw'."
        )

    # ---------------------------------------------------------
    # Prepare performance-level metric data
    # ---------------------------------------------------------

    df = (
        perf_spread_df[
            [
                "performance_id",
                "performance_spread",
                "location",
                "period",
            ]
        ]
        .copy()
    )

    df["performance_spread"] = pd.to_numeric(
        df["performance_spread"],
        errors="coerce",
    )

    uses_actor_control = perf_actor_counts is not None
    actor_reference_value = None

    # ---------------------------------------------------------
    # Optionally merge performance-level actor counts
    # ---------------------------------------------------------

    if uses_actor_control:
        actor_required_columns = {
            "performance_id",
            actor_count_col,
        }

        missing_actor_columns = (
            actor_required_columns.difference(
                perf_actor_counts.columns
            )
        )

        if missing_actor_columns:
            raise ValueError(
                f"Missing required columns in perf_actor_counts: "
                f"{sorted(missing_actor_columns)}"
            )

        actor_df = perf_actor_counts[
            [
                "performance_id",
                actor_count_col,
            ]
        ].copy()

        # The input is expected to already be aggregated to one row
        # per performance.
        duplicated_ids = actor_df[
            "performance_id"
        ].duplicated(keep=False)

        if duplicated_ids.any():
            duplicated_performances = (
                actor_df.loc[
                    duplicated_ids,
                    "performance_id",
                ]
                .drop_duplicates()
                .tolist()
            )

            raise ValueError(
                "perf_actor_counts must contain one row per "
                "performance_id. Duplicate IDs include: "
                f"{duplicated_performances[:10]}"
            )

        actor_df[actor_count_col] = pd.to_numeric(
            actor_df[actor_count_col],
            errors="coerce",
        )

        actor_df = actor_df.rename(
            columns={
                actor_count_col: "performance_actor_count"
            }
        )

        df = df.merge(
            actor_df,
            on="performance_id",
            how="left",
            validate="one_to_one",
        )

    # ---------------------------------------------------------
    # Drop incomplete observations
    # ---------------------------------------------------------

    required_model_columns = [
        "performance_spread",
        "location",
        "period",
    ]

    if uses_actor_control:
        required_model_columns.append(
            "performance_actor_count"
        )

    df = (
        df
        .dropna(subset=required_model_columns)
        .copy()
    )

    if df.empty:
        raise ValueError(
            "No complete observations remain after data cleaning."
        )

    # ---------------------------------------------------------
    # Prepare optional actor-count control
    # ---------------------------------------------------------

    if uses_actor_control:
        if (df["performance_actor_count"] < 0).any():
            raise ValueError(
                "Actor counts cannot be negative."
            )

        if actor_transform == "log1p":
            df["actor_count_transformed"] = np.log1p(
                df["performance_actor_count"]
            )
        else:
            df["actor_count_transformed"] = (
                df["performance_actor_count"]
            )

        # Centre within the actual analysis sample.
        actor_reference_value = (
            df["actor_count_transformed"].mean()
        )

        df["actor_count_c"] = (
            df["actor_count_transformed"]
            - actor_reference_value
        )

    # ---------------------------------------------------------
    # Prepare categorical predictors
    # ---------------------------------------------------------

    df["location"] = pd.Categorical(
        df["location"],
        categories=sorted(
            df["location"].unique()
        ),
    )

    df["period"] = pd.Categorical(
        df["period"],
        categories=sorted(
            df["period"].unique()
        ),
        ordered=True,
    )

    # ---------------------------------------------------------
    # Check the factorial design
    # ---------------------------------------------------------

    cell_counts = pd.crosstab(
        df["location"],
        df["period"],
    )

    missing_cells = cell_counts.eq(0)

    if missing_cells.any().any():
        missing_combinations = (
            missing_cells
            .stack()
            .loc[lambda x: x]
            .index
            .tolist()
        )

        raise ValueError(
            "Missing location × period cells: "
            f"{missing_combinations}"
        )

    # ---------------------------------------------------------
    # Define the model conditionally
    # ---------------------------------------------------------

    formula = (
        "performance_spread ~ "
        "C(location, Sum) * C(period, Sum)"
    )

    if uses_actor_control:
        formula += " + actor_count_c"

    # ---------------------------------------------------------
    # Fit OLS and HC3 models
    # ---------------------------------------------------------

    model_specification = smf.ols(
        formula=formula,
        data=df,
    )

    # Required for robust anova_lm
    model_ols = model_specification.fit()

    # Same coefficients, but HC3 inference
    model_hc3 = model_specification.fit(
        cov_type="HC3",
        use_t=True,
    )

    # ---------------------------------------------------------
    # Robust Type III omnibus tests
    # ---------------------------------------------------------

    anova_hc3 = (
        anova_lm(
            model_ols,
            typ=3,
            robust="hc3",
        )
        .drop(
            index="Intercept",
            errors="ignore",
        )
        .reset_index(names="term")
        .assign(metric=metric_name)
    )

    # ---------------------------------------------------------
    # HC3 coefficient table
    # ---------------------------------------------------------

    ci = np.asarray(
        model_hc3.conf_int(alpha=0.05)
    )

    coefficient_table = pd.DataFrame(
        {
            "metric": metric_name,
            "term": model_hc3.model.exog_names,
            "estimate": np.asarray(
                model_hc3.params
            ),
            "std_error_HC3": np.asarray(
                model_hc3.bse
            ),
            "t_value": np.asarray(
                model_hc3.tvalues
            ),
            "p_value": np.asarray(
                model_hc3.pvalues
            ),
            "CI_95_low": ci[:, 0],
            "CI_95_high": ci[:, 1],
        }
    )

    return {
        "data": df,
        "model_ols": model_ols,
        "model_hc3": model_hc3,
        "anova_hc3": anova_hc3,
        "coefficients": coefficient_table,
        "cell_counts": cell_counts,
        "formula": formula,
        "uses_actor_control": uses_actor_control,
        "actor_count_col": (
            actor_count_col
            if uses_actor_control
            else None
        ),
        "actor_transform": (
            actor_transform
            if uses_actor_control
            else None
        ),
        "actor_reference_value": (
            actor_reference_value
            if uses_actor_control
            else None
        ),
    }


def add_omnibus_p_adjustment(
    anova_df,
    correction="holm",
    alpha=0.05,
):
    """
    Adjust omnibus p-values across metrics separately for each
    model term.

    For example, with six metrics:
        - the six location tests form one family
        - the six period tests form one family
        - the six location × period tests form one family
        - the six actor-count tests form one family

    Residual rows are ignored.
    """

    df = anova_df.copy()

    df["p_value_adjusted"] = np.nan
    df["significant_adjusted"] = False

    # anova_lm names its p-value column PR(>F)
    if "PR(>F)" not in df.columns:
        raise ValueError(
            "Expected a 'PR(>F)' column in the ANOVA dataframe."
        )

    # Each model term is its own family across metrics
    for term, idx in df.groupby("term").groups.items():

        idx = list(idx)

        p_values = df.loc[idx, "PR(>F)"]

        valid = p_values.notna()

        if not valid.any():
            continue

        valid_idx = p_values.index[valid]

        reject, p_adjusted, _, _ = multipletests(
            p_values.loc[valid],
            alpha=alpha,
            method=correction,
        )

        df.loc[
            valid_idx,
            "p_value_adjusted"
        ] = p_adjusted

        df.loc[
            valid_idx,
            "significant_adjusted"
        ] = reject

    return df


def _design_matrix_for_new_data(model, new_data):
    """
    Build a design matrix for new observations using the exact
    formula coding used to fit the statsmodels model.
    """
    design_info = model.model.data.design_info

    design_matrix = build_design_matrices(
        [design_info],
        new_data,
        return_type="dataframe",
    )[0]

    return np.asarray(design_matrix, dtype=float)


def _linear_estimate(model, contrast_vector, alpha=0.05):
    """
    Estimate a linear combination of model coefficients using the
    model's covariance matrix, which is HC3 when model was fitted
    with cov_type='HC3'.
    """
    contrast_vector = np.asarray(
        contrast_vector,
        dtype=float,
    ).reshape(-1)

    beta = np.asarray(model.params, dtype=float)
    covariance = np.asarray(model.cov_params(), dtype=float)

    estimate = float(contrast_vector @ beta)

    variance = float(
        contrast_vector
        @ covariance
        @ contrast_vector
    )

    std_error = np.sqrt(max(variance, 0.0))

    if std_error > 0:
        statistic = estimate / std_error
        p_value = 2 * t.sf(
            np.abs(statistic),
            df=model.df_resid,
        )
    else:
        statistic = np.nan
        p_value = np.nan

    critical_value = t.ppf(
        1 - alpha / 2,
        df=model.df_resid,
    )

    ci_low = estimate - critical_value * std_error
    ci_high = estimate + critical_value * std_error

    return {
        "estimate": estimate,
        "std_error_HC3": std_error,
        "t_value": statistic,
        "df_resid": model.df_resid,
        "p_value": p_value,
        "CI_low": ci_low,
        "CI_high": ci_high,
    }


def pairwise_marginal_location_contrasts(
    model,
    data,
    alpha=0.05,
    correction="holm",
    at=None,
):
    """
    Pairwise marginal location contrasts.

    Locations are averaged equally across periods.
    Additional continuous covariates can be fixed using `at`.

    Example:
        at={"actor_count_c": 0.0}
    """
    if at is None:
        at = {}

    locations = list(data["location"].cat.categories)
    periods = list(data["period"].cat.categories)

    marginal_vectors = {}

    for location in locations:

        new_data = pd.DataFrame({
            "location": [location] * len(periods),
            "period": periods,
        })

        # Add adjustment variables
        for variable, value in at.items():
            new_data[variable] = value

        new_data["location"] = pd.Categorical(
            new_data["location"],
            categories=locations,
            ordered=data["location"].cat.ordered,
        )

        new_data["period"] = pd.Categorical(
            new_data["period"],
            categories=periods,
            ordered=data["period"].cat.ordered,
        )

        design_matrix = _design_matrix_for_new_data(
            model,
            new_data,
        )

        marginal_vectors[location] = design_matrix.mean(axis=0)

    rows = []

    for location_1, location_2 in itertools.combinations(
        locations,
        2,
    ):
        contrast_vector = (
            marginal_vectors[location_1]
            - marginal_vectors[location_2]
        )

        result = _linear_estimate(
            model=model,
            contrast_vector=contrast_vector,
            alpha=alpha,
        )

        rows.append({
            "location_1": location_1,
            "location_2": location_2,
            "contrast": f"{location_1} - {location_2}",
            **result,
        })

    contrasts = pd.DataFrame(rows)

    valid = contrasts["p_value"].notna()

    contrasts["p_value_adjusted"] = np.nan
    contrasts["significant_adjusted"] = False

    if valid.any():
        reject, p_adjusted, _, _ = multipletests(
            contrasts.loc[valid, "p_value"],
            alpha=alpha,
            method=correction,
        )

        contrasts.loc[valid, "p_value_adjusted"] = p_adjusted
        contrasts.loc[valid, "significant_adjusted"] = reject

    return contrasts


def fit_location_year_hc3(
    perf_spread_df,
    metric_name=None,
    perf_actor_counts=None,
    actor_count_col="projected_n_actors",
    actor_transform="log1p",
):
    """
    Fit either:

        performance_spread ~ location * year

    or, when perf_actor_counts is provided:

        performance_spread ~ location * year + actor_count_c

    Year is treated as a continuous variable and centred around
    the mean year of the analysis sample.

    Models are estimated using OLS with HC3 robust inference.

    Parameters
    ----------
    perf_spread_df : pandas.DataFrame
        Performance-level dataframe containing:
        - performance_id
        - performance_spread
        - location
        - year

    metric_name : str, optional
        Name used to identify the metric in returned tables.

    perf_actor_counts : pandas.DataFrame, optional
        Performance-level dataframe containing:
        - performance_id
        - actor_count_col

        There must be at most one row per performance_id.

        When omitted, the base model without actor count is fitted.

    actor_count_col : str, default="projected_n_actors"
        Name of the performance-level aggregated actor-count column.

    actor_transform : {"log1p", "raw"}, default="log1p"
        Transformation applied to actor count before centring.
        Ignored when perf_actor_counts is None.

    Returns
    -------
    dict
        Contains:
        - data
        - model_ols
        - model_hc3
        - anova_hc3
        - coefficients
        - formula
        - year_reference
        - location_year_counts
        - uses_actor_control
        - actor_count_col
        - actor_transform
        - actor_reference_value
    """

    required_columns = {
        "performance_id",
        "performance_spread",
        "location",
        "year",
    }

    missing_columns = required_columns.difference(
        perf_spread_df.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns in perf_spread_df: "
            f"{sorted(missing_columns)}"
        )

    if actor_transform not in {"log1p", "raw"}:
        raise ValueError(
            "actor_transform must be either 'log1p' or 'raw'."
        )

    # ---------------------------------------------------------
    # Prepare performance-level metric data
    # ---------------------------------------------------------

    df = (
        perf_spread_df[
            [
                "performance_id",
                "performance_spread",
                "location",
                "year",
            ]
        ]
        .copy()
    )

    df["performance_spread"] = pd.to_numeric(
        df["performance_spread"],
        errors="coerce",
    )

    df["year"] = pd.to_numeric(
        df["year"],
        errors="coerce",
    )

    uses_actor_control = perf_actor_counts is not None
    actor_reference_value = None

    # ---------------------------------------------------------
    # Optionally merge performance-level actor counts
    # ---------------------------------------------------------

    if uses_actor_control:

        actor_required_columns = {
            "performance_id",
            actor_count_col,
        }

        missing_actor_columns = (
            actor_required_columns.difference(
                perf_actor_counts.columns
            )
        )

        if missing_actor_columns:
            raise ValueError(
                f"Missing required columns in perf_actor_counts: "
                f"{sorted(missing_actor_columns)}"
            )

        actor_df = perf_actor_counts[
            [
                "performance_id",
                actor_count_col,
            ]
        ].copy()

        duplicated_ids = (
            actor_df["performance_id"]
            .duplicated(keep=False)
        )

        if duplicated_ids.any():
            duplicated_performances = (
                actor_df.loc[
                    duplicated_ids,
                    "performance_id",
                ]
                .drop_duplicates()
                .tolist()
            )

            raise ValueError(
                "perf_actor_counts must contain one row per "
                "performance_id. Duplicate IDs include: "
                f"{duplicated_performances[:10]}"
            )

        actor_df[actor_count_col] = pd.to_numeric(
            actor_df[actor_count_col],
            errors="coerce",
        )

        actor_df = actor_df.rename(
            columns={
                actor_count_col: "performance_actor_count"
            }
        )

        df = df.merge(
            actor_df,
            on="performance_id",
            how="left",
            validate="one_to_one",
        )

    # ---------------------------------------------------------
    # Drop incomplete observations
    # ---------------------------------------------------------

    required_model_columns = [
        "performance_spread",
        "location",
        "year",
    ]

    if uses_actor_control:
        required_model_columns.append(
            "performance_actor_count"
        )

    df = (
        df
        .dropna(subset=required_model_columns)
        .copy()
    )

    if df.empty:
        raise ValueError(
            "No complete observations remain after data cleaning."
        )

    # ---------------------------------------------------------
    # Centre year
    # ---------------------------------------------------------

    year_reference = df["year"].mean()

    df["year_c"] = (
        df["year"] - year_reference
    )

    # ---------------------------------------------------------
    # Optional actor-count control
    # ---------------------------------------------------------

    if uses_actor_control:

        if (df["performance_actor_count"] < 0).any():
            raise ValueError(
                "Actor counts cannot be negative."
            )

        if actor_transform == "log1p":
            df["actor_count_transformed"] = np.log1p(
                df["performance_actor_count"]
            )
        else:
            df["actor_count_transformed"] = (
                df["performance_actor_count"]
            )

        actor_reference_value = (
            df["actor_count_transformed"].mean()
        )

        df["actor_count_c"] = (
            df["actor_count_transformed"]
            - actor_reference_value
        )

    # ---------------------------------------------------------
    # Prepare location factor
    # ---------------------------------------------------------

    df["location"] = pd.Categorical(
        df["location"],
        categories=sorted(
            df["location"].unique()
        ),
    )

    # ---------------------------------------------------------
    # Descriptive information on temporal coverage
    # ---------------------------------------------------------

    location_year_counts = pd.crosstab(
        df["location"],
        df["year"],
    )

    location_year_summary = (
        df.groupby(
            "location",
            observed=True,
        )
        .agg(
            n_performances=(
                "performance_id",
                "count",
            ),
            n_years=(
                "year",
                "nunique",
            ),
            first_year=(
                "year",
                "min",
            ),
            last_year=(
                "year",
                "max",
            ),
        )
        .reset_index()
    )

    # ---------------------------------------------------------
    # Define temporal model
    # ---------------------------------------------------------

    formula = (
        "performance_spread ~ "
        "C(location, Sum) * year_c"
    )

    if uses_actor_control:
        formula += " + actor_count_c"

    # ---------------------------------------------------------
    # Fit OLS and HC3 models
    # ---------------------------------------------------------

    model_specification = smf.ols(
        formula=formula,
        data=df,
    )

    model_ols = model_specification.fit()

    model_hc3 = model_specification.fit(
        cov_type="HC3",
        use_t=True,
    )

    # ---------------------------------------------------------
    # HC3 Type III tests
    # ---------------------------------------------------------

    anova_hc3 = (
        anova_lm(
            model_ols,
            typ=3,
            robust="hc3",
        )
        .drop(
            index="Intercept",
            errors="ignore",
        )
        .reset_index(names="term")
        .assign(metric=metric_name)
    )

    # ---------------------------------------------------------
    # HC3 coefficient table
    # ---------------------------------------------------------

    ci = np.asarray(
        model_hc3.conf_int(alpha=0.05)
    )

    coefficient_table = pd.DataFrame(
        {
            "metric": metric_name,
            "term": model_hc3.model.exog_names,
            "estimate": np.asarray(
                model_hc3.params
            ),
            "std_error_HC3": np.asarray(
                model_hc3.bse
            ),
            "t_value": np.asarray(
                model_hc3.tvalues
            ),
            "p_value": np.asarray(
                model_hc3.pvalues
            ),
            "CI_95_low": ci[:, 0],
            "CI_95_high": ci[:, 1],
        }
    )

    return {
        "data": df,
        "model_ols": model_ols,
        "model_hc3": model_hc3,
        "anova_hc3": anova_hc3,
        "coefficients": coefficient_table,
        "formula": formula,
        "year_reference": year_reference,
        "location_year_counts": location_year_counts,
        "location_year_summary": location_year_summary,
        "uses_actor_control": uses_actor_control,
        "actor_count_col": (
            actor_count_col
            if uses_actor_control
            else None
        ),
        "actor_transform": (
            actor_transform
            if uses_actor_control
            else None
        ),
        "actor_reference_value": (
            actor_reference_value
            if uses_actor_control
            else None
        ),
    }


def get_adjusted_residual_df(result):
    """
    Return the exact observations used by the adjusted model,
    with residuals and Brown-Forsythe absolute deviations.
    """
    model = result["model_hc3"]

    # Important if statsmodels dropped rows with missing values
    used_idx = model.model.data.row_labels

    model_df = (
        model.model.data.frame
        .loc[used_idx]
        .copy()
    )

    model_df["adjusted_residual"] = np.asarray(model.resid)

    # Brown-Forsythe transformation:
    # absolute deviation from the median residual within each venue
    location_median = (
        model_df
        .groupby("location")["adjusted_residual"]
        .transform("median")
    )

    model_df["absolute_residual_deviation"] = (
        model_df["adjusted_residual"] - location_median
    ).abs()

    return model_df


def pairwise_location_dispersion_contrasts(
    model,
    df,
    alpha=0.05,
):
    """
    Pairwise contrasts between estimated mean absolute residual
    deviations for all locations.

    Positive estimate:
        location_1 has GREATER residual variability than location_2.

    Negative estimate:
        location_1 has LOWER residual variability than location_2.
    """

    locations = sorted(
        df["location"].dropna().unique()
    )

    design_info = model.model.data.design_info

    rows = []

    for location_1, location_2 in combinations(locations, 2):

        prediction_df = pd.DataFrame({
            "location": [location_1, location_2]
        })

        X = np.asarray(
            build_design_matrices(
                [design_info],
                prediction_df,
            )[0]
        )

        # Difference:
        # location_1 - location_2
        contrast = X[0] - X[1]

        test = model.t_test(contrast)

        estimate = float(
            np.asarray(test.effect).squeeze()
        )

        se = float(
            np.asarray(test.sd).squeeze()
        )

        p_value = float(
            np.asarray(test.pvalue).squeeze()
        )

        ci = np.asarray(
            test.conf_int(alpha=alpha)
        ).reshape(-1, 2)[0]

        rows.append({
            "location_1": location_1,
            "location_2": location_2,
            "estimate": estimate,
            "std_error": se,
            "CI_low": ci[0],
            "CI_high": ci[1],
            "p_value": p_value,
        })

    results = pd.DataFrame(rows)

    # Holm correction across the 78 venue comparisons
    results["p_value_adjusted"] = multipletests(
        results["p_value"],
        method="holm",
    )[1]

    results["significant_adjusted"] = (
        results["p_value_adjusted"] < alpha
    )

    return results
