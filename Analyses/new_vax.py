## January 2026
## Converting new vaccination data into rates

import jax
import numpy as np
import jax.numpy as jnp
import pandas as pd
from functools import cache
import matplotlib.pyplot as plt
from Parameters.census_population import (
    AGE_GROUPS,
    AGE_GROUP_NAMES,
    POP_SIZE,
    AGING_RATE,
)


############## Calculating effective vaccination rates ###############
def get_jax_arrays_from_vax_csv(file, age_group_names=AGE_GROUP_NAMES):
    vax_df = pd.read_csv(file, parse_dates=["month_start"])
    vax_df.loc[:, "time"] = (
        vax_df["month_start"] - pd.to_datetime("1970-01-01")
    ).dt.days
    if age_group_names is not None:
        vax_pivot = vax_df.pivot(index="time", columns="age_group", values="rate")
        # Reorder columns to match age_group_names order
        vax_pivot = vax_pivot.reindex(columns=age_group_names)
    else:
        vax_pivot = vax_df[["time", "cumulative_proportion_vaccinated"]].set_index(
            "time"
        )
    # These results are cached, so they must be concrete arrays even when first
    # requested inside a jit/vmap trace; otherwise a tracer leaks into the cache.
    with jax.ensure_compile_time_eval():
        vax_idx = jnp.array(vax_pivot.index.to_numpy())
        vax_np = jnp.array(vax_pivot.values)
    return vax_idx, vax_np


#### Influenza vax rates #####
# ratio of vaccination in the general population to vaccination in KPSC patients
KPSC_RATIO = 0.455 / 0.5793469238813651
# flu vaccine efficacy by year
EFF = (
    (1 / 100)
    * jnp.array([37, 61, 51, 44, 39, 53, 7, 52, 19, 33, 25, 34, 37, 32, 23, 35, 37, 37])
)  # VE in 18-49yo (or age group containing this range) from studies that went into Data/Raw/vaccine-effectiveness-chart-2024.xlsx, with missing data filled in with mean (37)
EFF_IDX = jnp.array(
    [
        (
            pd.to_datetime("2008-10-01")
            + pd.DateOffset(years=i)
            - pd.to_datetime("1970-01-01")
        ).days
        for i in range(18)
    ]
)


@cache
def flu_coverage_arrays():
    coverage_df = pd.read_csv(
        "Data/Processed/cumulative_proportion_vaccinated_by_date_flu.csv",
        parse_dates=["month_start"],
    )
    coverage_df.loc[:, "time"] = (
        coverage_df["month_start"] - pd.to_datetime("1970-01-01")
    ).dt.days
    coverage_pivot = coverage_df.pivot(
        index="time",
        columns="age_category",
        values="cumulative_proportion_vaccinated",
    ).reindex(columns=AGE_GROUP_NAMES)
    with jax.ensure_compile_time_eval():
        coverage_idx = jnp.array(coverage_pivot.index.to_numpy())
        coverage_values = jnp.array(coverage_pivot.values)
    return coverage_idx, coverage_values


def flu_eff_coverage(t_arr):
    coverage_idx, coverage_values = flu_coverage_arrays()
    t_arr = jnp.asarray(t_arr)

    coverage_lookup_time = jnp.where(
        t_arr < coverage_idx[0],
        coverage_idx[0] + (t_arr - coverage_idx[0]) % 365,
        t_arr,
    )
    coverage_lookup_time = jnp.where(
        t_arr > coverage_idx[-1],
        EFF_IDX[-2] + (t_arr - EFF_IDX[-2]) % 365,
        coverage_lookup_time,
    )
    coverage_indices = (
        jnp.searchsorted(coverage_idx, coverage_lookup_time, side="right") - 1
    )
    coverage_indices = jnp.clip(coverage_indices, 0, len(coverage_idx) - 1)
    eff_indices = jnp.searchsorted(EFF_IDX, t_arr, side="right") - 1
    eff_indices = jnp.clip(eff_indices, 0, len(EFF) - 1)

    return coverage_values[coverage_indices] * EFF[eff_indices][..., None]


# # rate of vaccination in the KPSC population by month and age group
# VAX_RATE_IDX, VAX_RATE_NP = get_jax_arrays_from_vax_csv('Data/Processed/Influenza_vaccination_rates_by_month_and_age_group.csv')
@cache
def flu_vax_arrays():
    return get_jax_arrays_from_vax_csv(
        "Data/Processed/Influenza_vaccination_rates_by_month_and_age_group.csv"
    )


# calculate effective rate for an array of time points given a maximum efficacy, with seasons before 2015 using VAX_RATE data from 2015-2016 and seasons after 2025 using data from 2024-2025
def flu_eff_vax_rate(t_arr, max_eff, lookup_correction=0):
    vax_idx, vax_rates = flu_vax_arrays()
    return _flu_eff_vax_rate_jit(
        t_arr, max_eff, vax_idx, vax_rates, lookup_correction=lookup_correction
    )


@jax.jit
def _flu_eff_vax_rate_jit(t_arr, max_eff, vax_idx, vax_rates, lookup_correction=0):
    # Vectorized lookup for raw efficacy using searchsorted
    # Find the index of the season for each time point in t_arr
    eff_indices = jnp.searchsorted(EFF_IDX, t_arr, side="right") - lookup_correction
    raw_eff = EFF[
        jnp.maximum(0, eff_indices)
    ]  # Use maximum to handle t before first season

    adj_eff = raw_eff / max_eff
    adj_eff = jnp.minimum(adj_eff, 1.0)

    # Define time boundaries
    time_2015_start = (
        16709  # Days from 1970-01-01 to 2015-10-01 (start of 2015-2016 season)
    )
    time_2024_start = (
        19997  # Days from 1970-01-01 to 2024-10-01 (start of 2024-2025 season)
    )
    time_2024_end = (
        20209  # Days from 1970-01-01 to 2025-05-01 (end of 2024-2025 season data)
    )

    # --- Logic for times before the main data range ---
    day_in_season_pre = (t_arr - time_2015_start) % 365
    time_in_2015_season = time_2015_start + day_in_season_pre
    vax_indices_pre = (
        jnp.searchsorted(vax_idx, time_in_2015_season, side="right") - lookup_correction
    )
    rate_pre = (
        adj_eff[:, None] * vax_rates[vax_indices_pre] * KPSC_RATIO
    )  # adjust for KPSC ratio

    # --- Logic for times after the main data range ---
    day_in_season_post = (t_arr - time_2024_start) % 365
    time_in_2024_season = time_2024_start + day_in_season_post
    vax_indices_post = (
        jnp.searchsorted(vax_idx, time_in_2024_season, side="right") - lookup_correction
    )
    rate_post = adj_eff[:, None] * vax_rates[vax_indices_post] * KPSC_RATIO

    # --- Logic for times within the main data range ---
    vax_indices_mid = jnp.searchsorted(vax_idx, t_arr, side="right") - lookup_correction
    rate_mid = adj_eff[:, None] * vax_rates[vax_indices_mid] * KPSC_RATIO

    # Combine results based on time conditions
    rate = jnp.where(
        t_arr[:, None] < time_2015_start,
        rate_pre,
        jnp.where(t_arr[:, None] > time_2024_end, rate_post, rate_mid),
    )
    return rate


#### RSV vax rates #####
# RSV_VAX_RATE_IDX, RSV_VAX_RATE_NP = get_jax_arrays_from_vax_csv('Data/Processed/RSV_vaccination_rates_by_month_and_age_group.csv')
@cache
def rsv_vax_arrays():
    return get_jax_arrays_from_vax_csv(
        "Data/Processed/RSV_vaccination_rates_by_month_and_age_group.csv"
    )


RSV_VAX_EFF = 0.73  # CDC website


# nirsevimab rates
# NIRSEVIMAB_RATE_IDX, NIRSEVIMAB_RATE_NP = get_jax_arrays_from_vax_csv('Data/Processed/Nirsevimab_rates_by_month_and_age_group.csv')
@cache
def nirsev_vax_arrays():
    return get_jax_arrays_from_vax_csv(
        "Data/Processed/Nirsevimab_rates_by_month_and_age_group.csv"
    )


NIRSEVIMAB_EFF = 0.98  # Hsiao et al., Pediatrics 2025


def rsv_eff_vax_rate(t_arr, max_eff0, max_eff1, lookup_correction=0):
    vax_idx, vax_rates = rsv_vax_arrays()
    nirsev_idx, nirsev_rates = nirsev_vax_arrays()
    # RSV vaccination rate
    vax_indices = jnp.searchsorted(vax_idx, t_arr, side="right") - lookup_correction
    rate_vax = vax_rates[vax_indices]
    # Nirsevimab administration rate
    nirsev_indices = (
        jnp.searchsorted(nirsev_idx, t_arr, side="right") - lookup_correction
    )
    rate_nirsev = nirsev_rates[nirsev_indices]
    # adjusted efficacy
    adj_eff_vax = jnp.minimum(RSV_VAX_EFF / max_eff1, 1.0)
    adj_eff_nirsev = jnp.minimum(NIRSEVIMAB_EFF / max_eff0, 1.0)
    # Effective rates
    eff_rate_vax = rate_vax * adj_eff_vax
    eff_rate_nirsev = rate_nirsev * adj_eff_nirsev
    total_rate = eff_rate_vax + eff_rate_nirsev
    return total_rate


#### RSV maternal immunity rates #####
@cache
def maternal_pvax_arrays():
    return get_jax_arrays_from_vax_csv(
        "Data/Processed/RSV_pregnant_vaccination_by_month.csv", age_group_names=None
    )


MATERNAL_VAX_EFF = 0.82  # Kampmann et al., NEJM 2023


def rsv_maternal_immunity(t_arr, lookup_correction=0):
    vax_idx, vax_rates = maternal_pvax_arrays()
    vax_indices = jnp.searchsorted(vax_idx, t_arr, side="right") - lookup_correction
    p = vax_rates[vax_indices].squeeze()
    eff_p = p * MATERNAL_VAX_EFF
    return eff_p


if __name__ == "__main__":
    # # Test the function and plot results
    FULL_POINTS = jnp.arange(0, 25000)  # Example time points
    import matplotlib.pyplot as plt
    eff_cov = flu_eff_coverage(FULL_POINTS)
    print(eff_cov.shape)
    hsv_colors = plt.cm.hsv(-0.02 + np.arange(7) / 7)
    hsv_colors[3] = plt.cm.hsv((3 / 7) + 0.04)
    for i in range(7):
        plt.plot(FULL_POINTS, eff_cov[:, i], color=hsv_colors[i])
    plt.savefig("Figures/flu_effective_coverage_test.png")

if False:
    print(flu_eff_vax_rate(FULL_POINTS, max_eff=0.5, lookup_correction=1).shape)
    # S_REL = jnp.array([1, 0.3, 0.3*0.25])
    # P_OBS = jnp.array([1, 0.46, 0.31])
    # protection_param = S_REL * P_OBS
    # max_eff0 = 1-protection_param[-1]
    # max_eff1 = (protection_param[-2]-protection_param[-1])/protection_param[-2]
    # rates = rsv_eff_vax_rate(FULL_POINTS, max_eff0, max_eff1)
    mat_imm = rsv_maternal_immunity(FULL_POINTS, lookup_correction=1)
    fig, ax = plt.subplots(figsize=(10, 6))
    # Convert time points to dates
    dates = pd.to_datetime(FULL_POINTS, unit="D", origin="1970-01-01")
    ax.plot(dates, mat_imm)
    ax.set_title("RSV Maternal Immunity")
    ax.set_ylabel("Proportion with Maternal Immunity")
    ax.set_xlabel("Date")
    ax.set_xlim(pd.to_datetime("2015-01-01"), pd.to_datetime("2026-01-01"))
    plt.tight_layout()
    plt.savefig("Figures/RSV_effective_maternal_immunity_test261208.png")

    S_REL = jnp.array([1, 0.98, 0.69])
    P_OBS = jnp.array([1, 0.98, 0.78])
    protection_param = S_REL * P_OBS
    max_eff_test = (protection_param[-2] - protection_param[-1]) / protection_param[-2]
    rates = flu_eff_vax_rate(FULL_POINTS, max_eff_test, lookup_correction=1)
    fig, ax = plt.subplots(figsize=(10, 6))
    hsv_colors = plt.cm.hsv(-0.02 + np.arange(7) / 7)
    hsv_colors[3] = plt.cm.hsv((3 / 7) + 0.04)
    # Convert time points to dates
    dates = pd.to_datetime(FULL_POINTS, unit="D", origin="1970-01-01")

    for i, age_group in enumerate(AGE_GROUP_NAMES):
        ax.plot(dates, rates[:, i], label=age_group, color=hsv_colors[i])
    ax.set_title("Effective Influenza Vaccination Rates by Age Group")
    ax.set_ylabel("Vaccination Rate Per Day")
    ax.set_xlabel("Date")
    ax.set_xlim(pd.to_datetime("2015-01-01"), pd.to_datetime("2026-01-01"))
    ax.legend()
    plt.tight_layout()
    plt.savefig("Figures/Influenza_effective_vaccination_rates_by_age_test261208.png")

# ############## Processing vaccine/demographic data ###############
# demographics = pd.read_sas("Data/Raw/KPSC/demographics_20260128.sas7bdat", format="sas7bdat", encoding="utf-8")

# age_category_names = AGE_GROUP_NAMES
# age_categories = AGE_GROUPS

# age_name_mapping = dict(zip(['<3mo', '3-12mo', '1-4y', '5-7y', '8-39y', '40-64y', '>=65y'], AGE_GROUP_NAMES))

# demographics.loc[:,"age_category"] = demographics["age_category"].map(age_name_mapping)

# # # Adjust for turnover in youngest age groups due to births and aging
# # # This ignores immunity carrying over as groups age, which is valid because infants don't get vaccinated for flu, nirsevimab immunity is short-lived, and the actual RSV vaccines are mostly for older adults and have only been approved recently.
# def adjust_cumulative_for_turnover(group):
#     age_cat = group['age_category'].iloc[0]
#     turnover_rate = AGING_RATE[age_category_names.index(age_cat)]*30.44 # turnover rate per month
#     cumulative_prop = 0
#     cumulative_props = []
#     for _, row in group.iterrows():
#         # Decay previous cumulative proportion due to turnover
#         cumulative_prop *= (1 - turnover_rate)
#         # Add new vaccinations this month
#         cumulative_prop += row['proportion_vaccinated']
#         cumulative_props.append(cumulative_prop)
#     return pd.Series(cumulative_props, index=group.index)

# ##### RSV VACCINATION RATES #####
# # pivot table to get number vaccinated each month by age category
# vax_by_month_age = pd.pivot_table(demographics, values="n_count", index=["month_start", "age_category"], columns="rsv_immune_fl", aggfunc="sum")
# # set nans to zero
# vax_by_month_age = vax_by_month_age.fillna(0)
# # calculate proportion vaccinated each month by age category
# vax_by_month_age.loc[:,"proportion_vaccinated"] = vax_by_month_age[1] / (vax_by_month_age[0] + vax_by_month_age[1])
# # reset index to make plotting easier
# vax_by_month_age = vax_by_month_age.reset_index()
# vax_by_month_age.loc[:,"month_start"] = pd.to_datetime(vax_by_month_age["month_start"], format="%Y-%m-%d")
# # Calculate the true vaccination rate for susceptibles
# vax_rate_by_month_age = vax_by_month_age.copy()
# vax_rate_by_month_age.loc[:,"days_in_month"] = vax_rate_by_month_age["month_start"].dt.daysinmonth
# # for RSV you only get vaccinated once, so sum the proportion vaccinated over time to get the cumulative proportion vaccinated
# # vax_rate_by_month_age.loc[:,"cumulative_proportion_vaccinated"] = vax_rate_by_month_age.groupby("age_category")["proportion_vaccinated"].cumsum()
# cumulative_result = vax_rate_by_month_age.groupby("age_category").apply(adjust_cumulative_for_turnover)
# vax_rate_by_month_age.loc[:,"cumulative_proportion_vaccinated"] = cumulative_result.droplevel(0).reindex(vax_rate_by_month_age.index)
# # adjusted proportion vaccinated to account for only vaccinating susceptibles
# vax_rate_by_month_age.loc[:,"adjusted_proportion_vaccinated"] = vax_rate_by_month_age["proportion_vaccinated"] / (1 - vax_rate_by_month_age["cumulative_proportion_vaccinated"] + vax_rate_by_month_age["proportion_vaccinated"])
# # calculate vaccination rate per day
# vax_rate_by_month_age.loc[:,"vaccination_rate_per_day"] = -np.log(1 - vax_rate_by_month_age["adjusted_proportion_vaccinated"]) / vax_rate_by_month_age["days_in_month"]
# # save vacination rate to csv
# # filter to just month_start, age_category, rate
# rate = vax_rate_by_month_age[["month_start", "age_category", "vaccination_rate_per_day"]]
# # change column names
# rate.columns = ["month_start", "age_group", "rate"]
# rate.to_csv("Data/Processed/RSV_vaccination_rates_by_month_and_age_group.csv")
# # plot proportion vaccinated by age category
# fig, ax = plt.subplots(figsize=(10, 6))
# for i, age_cat in enumerate(age_category_names):
#     data = vax_rate_by_month_age[vax_rate_by_month_age["age_category"] == age_cat]
#     print(data[1].sum())
#     ax.plot(data["month_start"], data["vaccination_rate_per_day"], label=age_cat, color=hsv_colors[i])
# ax.set_title("Rate of Vaccination for RSV Each Month by Age Category")
# ax.set_ylabel("Vaccination Rate Per Day")
# ax.set_xlabel("Month")
# ax.legend()
# plt.savefig("Figures/RSV_vaccination_rates_by_age.png")
# plt.close()

# ##### RATE OF NIRSEVIMAB ADMINISTRATION #####
# # calculate proportion protected by age category over time
# nirsev_by_month_age = pd.pivot_table(demographics, values="n_count", index=["month_start", "age_category"], columns="nirsevimab", aggfunc="sum")
# # set nans to zero
# nirsev_by_month_age = nirsev_by_month_age.fillna(0)
# # calculate proportion protected each month by age category
# nirsev_by_month_age.loc[:,"proportion_vaccinated"] = nirsev_by_month_age[1] / (nirsev_by_month_age[0] + nirsev_by_month_age[1])
# # reset index to make plotting easier
# nirsev_by_month_age = nirsev_by_month_age.reset_index()
# nirsev_by_month_age.loc[:,"month_start"] = pd.to_datetime(nirsev_by_month_age["month_start"], format="%Y-%m-%d")
# # calculate rate of protection given that individuals only get immunized once per season
# nirsev_by_month_age.loc[:,"days_in_month"] = nirsev_by_month_age["month_start"].dt.daysinmonth
# # for nirsevimab you only get immunized once, so sum the proportion protected over time to get the cumulative proportion protected
# cumulative_result = nirsev_by_month_age.groupby("age_category").apply(adjust_cumulative_for_turnover)
# nirsev_by_month_age.loc[:,"cumulative_proportion_vaccinated"] = cumulative_result.droplevel(0).reindex(nirsev_by_month_age.index)
# # adjusted proportion protected to account for only protecting susceptibles
# nirsev_by_month_age.loc[:,"adjusted_proportion_vaccinated"] = nirsev_by_month_age["proportion_vaccinated"] / (1 - nirsev_by_month_age["cumulative_proportion_vaccinated"] + nirsev_by_month_age["proportion_vaccinated"])
# nirsev_by_month_age.loc[:,"nirsev_rate_per_day"] = -np.log(1 - nirsev_by_month_age["adjusted_proportion_vaccinated"]) / nirsev_by_month_age["days_in_month"]
# # save rate to csv
# nirsev_rate = nirsev_by_month_age[["month_start", "age_category", "nirsev_rate_per_day"]]
# nirsev_rate.columns = ["month_start", "age_group", "rate"]
# nirsev_rate.to_csv("Data/Processed/Nirsevimab_rates_by_month_and_age_group.csv")
# # plot proportion protected by age category
# fig, ax = plt.subplots(figsize=(10, 6))
# for i, age_cat in enumerate(age_category_names):
#     data = nirsev_by_month_age[nirsev_by_month_age["age_category"] == age_cat]
#     ax.plot(data["month_start"], data["nirsev_rate_per_day"], label=age_cat, color=hsv_colors[i])
# ax.set_title("Rate of Nirsevimab Administration Each Month by Age Category")
# ax.set_ylabel("Rate of Administration Per Day")
# ax.set_xlabel("Month")
# ax.legend()
# plt.savefig("Figures/Nirsevimab_rate_of_administration_by_age.png")
# plt.close()

# ##### PROPORTION OF VACCINATION IN PREGNANT WOMEN #####
# # filter to pregnant women only
# preg_demographics = demographics[demographics["preg_fl"] == 1]
# # pivot table to get number of pregnant women vaccinated each month
# pregvax_by_month = pd.pivot_table(preg_demographics, values="n_count", index=["month_start"], columns="rsv_immune_fl", aggfunc="sum")
# print(pregvax_by_month)
# # set nans to zero
# pregvax_by_month = pregvax_by_month.fillna(0)
# # calculate proportion vaccinated each month
# pregvax_by_month.loc[:,"proportion_vaccinated"] = pregvax_by_month[1] / (pregvax_by_month[0] + pregvax_by_month[1])
# # reset index to make plotting easier
# pregvax_by_month = pregvax_by_month.reset_index()
# pregvax_by_month.loc[:,"month_start"] = pd.to_datetime(pregvax_by_month["month_start"], format="%Y-%m-%d")
# # cumulate over nine month window
# pregvax_by_month.loc[:,"cumulative_proportion_vaccinated"] = pregvax_by_month["proportion_vaccinated"].rolling(window=9, min_periods=1).sum()
# # save vaccination rate to csv
# pregvax_rate = pregvax_by_month[["month_start", "cumulative_proportion_vaccinated"]]
# pregvax_rate.columns = ["month_start", "cumulative_proportion_vaccinated"]
# pregvax_rate.to_csv("Data/Processed/RSV_pregnant_vaccination_by_month.csv")
# # plot vaccination rate over time
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.plot(pregvax_by_month["month_start"], pregvax_by_month["cumulative_proportion_vaccinated"], label="Vaccinated proportion", color="blue")
# ax.set_title("Proportion of Pregnant Women Vaccinated for RSV Each Month")
# ax.set_ylabel("Proportion Vaccinated")
# ax.set_xlabel("Month")
# ax.legend()
# plt.savefig("Figures/RSV_pregnant_vaccination_over_time.png")
# plt.close()

# # ##### INFLUENZA VACCINATION RATES #####
# # similar process for influenza vaccination rates
# vax_by_month_age_flu = pd.pivot_table(demographics, values="n_count", index=["month_start", "age_category"], columns="flu_immune_fl", aggfunc="sum")
# # set nans to zero
# vax_by_month_age_flu = vax_by_month_age_flu.fillna(0)
# # calculate proportion vaccinated each month by age category
# vax_by_month_age_flu.loc[:,"proportion_vaccinated"] = vax_by_month_age_flu[1] / (vax_by_month_age_flu[0] + vax_by_month_age_flu[1])
# # reset index to make plotting easier
# vax_by_month_age_flu = vax_by_month_age_flu.reset_index()
# vax_by_month_age_flu.loc[:,"month_start"] = pd.to_datetime(vax_by_month_age_flu["month_start"], format="%Y-%m-%d")
# # Calculate the true vaccination rate for susceptibles
# vax_rate_by_month_age_flu = vax_by_month_age_flu.copy()
# vax_rate_by_month_age_flu.loc[:,"days_in_month"] = vax_rate_by_month_age_flu["month_start"].dt.daysinmonth
# # for influenza you only get vaccinated once per season, so sum the proportion vaccinated over each season to get the cumulative proportion vaccinated. new vaccines are released in august
# vax_rate_by_month_age_flu.loc[:,"season"] = vax_rate_by_month_age_flu["month_start"].dt.year
# vax_rate_by_month_age_flu.loc[vax_rate_by_month_age_flu["month_start"].dt.month < 8, "season"] -= 1

# cumulative_result = vax_rate_by_month_age_flu.groupby(["age_category", "season"]).apply(adjust_cumulative_for_turnover)
# vax_rate_by_month_age_flu.loc[:,"cumulative_proportion_vaccinated"] = cumulative_result.droplevel([0,1]).reindex(vax_rate_by_month_age_flu.index)
# # save cumulative proportion vaccinated indexed by date to a CSV file
# vax_rate_by_month_age_flu[['month_start', "age_category", "cumulative_proportion_vaccinated"]].to_csv("Data/Processed/cumulative_proportion_vaccinated_by_date_flu.csv", index=False)
# print(vax_rate_by_month_age_flu[(vax_rate_by_month_age_flu["age_category"] == "1-4y") & (vax_rate_by_month_age_flu["season"] == 2016)])
# # plot to check cumulative proportions look reasonable
# fig, ax = plt.subplots(figsize=(10, 6))
# for i, age_cat in enumerate(age_category_names):
#     data = vax_rate_by_month_age_flu[vax_rate_by_month_age_flu["age_category"] == age_cat]
#     ax.plot(data["month_start"], data["cumulative_proportion_vaccinated"], label=age_cat, color=hsv_colors[i])
# ax.set_title("Cumulative Proportion Vaccinated for Influenza Each Month by Age Category")
# ax.set_ylabel("Cumulative Proportion Vaccinated")
# ax.set_xlabel("Month")
# ax.legend()
# plt.savefig("Figures/Influenza_cumulative_proportion_vaccinated_by_age.png")
# plt.close()
# # adjusted proportion vaccinated to account for only vaccinating susceptibles
# vax_rate_by_month_age_flu.loc[:,"adjusted_proportion_vaccinated"] = vax_rate_by_month_age_flu["proportion_vaccinated"] / (1 - vax_rate_by_month_age_flu["cumulative_proportion_vaccinated"] + vax_rate_by_month_age_flu["proportion_vaccinated"])
# # calculate vaccination rate per day
# vax_rate_by_month_age_flu.loc[:,"vaccination_rate_per_day"] = -np.log(1 - vax_rate_by_month_age_flu["adjusted_proportion_vaccinated"]) / vax_rate_by_month_age_flu["days_in_month"]
# # save vacination rate to csv
# # filter to just month_start, age_category, rate
# rate_flu = vax_rate_by_month_age_flu[["month_start", "age_category", "vaccination_rate_per_day"]]
# # change column names
# rate_flu.columns = ["month_start", "age_group", "rate"]
# rate_flu.to_csv("Data/Processed/Influenza_vaccination_rates_by_month_and_age_group.csv")
# # plot proportion vaccinated by age category
# fig, ax = plt.subplots(figsize=(10, 6))
# for i, age_cat in enumerate(age_category_names):
#     data = vax_rate_by_month_age_flu[vax_rate_by_month_age_flu["age_category"] == age_cat]
#     print(data[1].sum())
#     ax.plot(data["month_start"], data["vaccination_rate_per_day"], label=age_cat, color=hsv_colors[i])
# ax.set_title("Rate of Vaccination for Influenza Each Month by Age Category")
# ax.set_ylabel("Vaccination Rate Per Day")
# ax.set_xlabel("Month")
# ax.legend()
# plt.savefig("Figures/Influenza_vaccination_rates_by_age.png")
# plt.close()
