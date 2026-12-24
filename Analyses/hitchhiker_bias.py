"""Co-detection diagnostics for the hospitalized six-virus panel cohort."""

import argparse
import json
import os
from itertools import combinations, permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
from scipy import stats

from data_processing import (
    calculate_proportion_positive_incidence,
    filter_multiple_hospitalizations,
    filter_multiple_testing,
    filter_to_panel_tests,
    merge_tests,
    normalize_pathogens,
)

import pathogens


FOCAL = [
    pathogens.IAV,
    pathogens.IBV,
    pathogens.RSV,
    pathogens.MPV,
    pathogens.PIV3,
    pathogens.ADV,
]
LABELS = ["IAV", "IBV", "RSV", "hMPV", "PIV3", "AdV"]
AGE_LABELS = ["<3m", "3-11m", "1-4y", "5-17y", "18-39y", "40-64y", ">=65y"]
EPISODE = ["StudyID", "Hospitalization date"]


def read_filtered_sas(paths, columns, select):
    frames = []
    for path in paths:
        rows = kept = 0
        for chunk, _ in pyreadstat.read_file_in_chunks(
            pyreadstat.read_sas7bdat,
            str(path),
            chunksize=100_000,
            usecols=columns,
        ):
            rows += len(chunk)
            chunk = chunk.loc[select(chunk), columns].copy()
            kept += len(chunk)
            frames.append(chunk)
        print(f"{path.name}: retained {kept:,} / {rows:,} rows", flush=True)
    return pd.concat(frames, ignore_index=True)


def assign_date(frame, day_column, output_column):
    frame.loc[:, output_column] = (
        pd.to_datetime(frame["YEAR"].astype(int).astype(str) + "-10-01")
        + pd.to_timedelta(frame[day_column], unit="D")
    ).dt.normalize()
    return frame


def exclude_covid_admissions(clinical, pipeline_compatible=False):
    covid = clinical.loc[clinical["CODE"].eq("U07.1"), EPISODE].drop_duplicates()
    candidates = (
        clinical[EPISODE]
        .drop_duplicates()
        .merge(
            covid.rename(columns={"Hospitalization date": "covid_date"}),
            on="StudyID",
        )
    )
    close = (
        (candidates["Hospitalization date"] - candidates["covid_date"])
        .dt.days.abs()
        .le(14)
    )
    if pipeline_compatible:
        # Audit the existing loader's merge/filter behavior separately: a far
        # COVID record can retain an admission despite another nearby record.
        candidates.loc[:, "close"] = close
        all_close = candidates.groupby(EPISODE, observed=True)["close"].all()
        excluded = all_close[all_close].index
    else:
        excluded = pd.MultiIndex.from_frame(candidates.loc[close, EPISODE])
    return clinical.loc[
        ~pd.MultiIndex.from_frame(clinical[EPISODE]).isin(excluded)
    ].copy()


def load_linked_tests(raw):
    clinical = read_filtered_sas(
        [raw / "clinical_20241202.sas7bdat", raw / "clinical_20260203.sas7bdat"],
        ["StudyID", "YEAR", "dx_days", "age_in_mo", "CODE", "dxgroup", "setting"],
        lambda d: d["dxgroup"].eq("ARI") & d["setting"].eq("Hospital admission"),
    )
    clinical = assign_date(clinical, "dx_days", "Hospitalization date")
    before = len(clinical[EPISODE].drop_duplicates())
    pipeline_clinical = filter_multiple_hospitalizations(
        exclude_covid_admissions(clinical, pipeline_compatible=True)
    )
    clinical = exclude_covid_admissions(clinical)
    after = len(clinical[EPISODE].drop_duplicates())
    clinical = filter_multiple_hospitalizations(clinical)
    clinical.loc[:, "age_group"] = pd.cut(
        clinical["age_in_mo"],
        [0, 3, 12, 60, 216, 480, 780, 1200],
        labels=AGE_LABELS,
        right=False,
    )
    missing_age = int(clinical["age_group"].isna().sum())
    clinical = clinical.loc[clinical["age_group"].notna()].copy()
    pipeline_clinical.loc[:, "age_group"] = pd.cut(
        pipeline_clinical["age_in_mo"],
        [0, 3, 12, 60, 216, 480, 780, 1200],
        labels=AGE_LABELS,
        right=False,
    )
    pipeline_clinical = pipeline_clinical.loc[
        pipeline_clinical["age_group"].notna()
    ].copy()
    ids = set(clinical["StudyID"]) | set(pipeline_clinical["StudyID"])
    tests = read_filtered_sas(
        [raw / "testing.sas7bdat", raw / "testing_20250818.sas7bdat"],
        ["StudyID", "YEAR", "lab_days", "pathogen", "lab_type", "result_val"],
        lambda d: d["StudyID"].isin(ids),
    )
    tests = assign_date(tests, "lab_days", "Test date")
    # Keep raw names for the broader-virus outcome; the existing mapper drops
    # seasonal coronaviruses and maps the combined rhino/enterovirus assay.
    raw_tests = tests.copy()
    panel = filter_to_panel_tests(tests)
    panel_dates = panel[["StudyID", "Test date"]].drop_duplicates()
    raw_tests = raw_tests.merge(panel_dates, on=["StudyID", "Test date"], how="inner")
    panel = normalize_pathogens(panel, FOCAL)
    linked = merge_tests(panel, clinical)
    raw_linked = merge_tests(raw_tests, clinical)
    pipeline_linked = merge_tests(panel, pipeline_clinical)
    audit = {
        "ari_admissions_before_covid_exclusion": before,
        "ari_admissions_after_covid_exclusion": after,
        "admissions_excluded_for_missing_age": missing_age,
        "deduplicated_ari_admissions": len(clinical),
        "linked_panel_test_rows": len(linked),
        "result_values": linked["result_val"].value_counts(dropna=False).to_dict(),
        "lab_types": linked["lab_type"].value_counts(dropna=False).to_dict(),
        "salvage": "Included, matching calculate_proportion_positive_incidence(salvage=True).",
    }
    return linked, raw_linked, pipeline_linked, clinical, pipeline_clinical, audit


def hospitalization_counts(clinical):
    counts = (
        clinical.groupby(["Hospitalization date", "age_group"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=AGE_LABELS, fill_value=0)
    )
    counts.index.name = "Hospitalization date"
    return counts


def read_reference_test_counts(path, **kwargs):
    counts = pd.read_csv(path, **kwargs)
    counts["pathogen"] = counts["pathogen"].map(pathogens.TAXONOMY.parse)
    return counts


def daily_panel_counts(linked, first_day, last_day):
    selected = filter_multiple_testing(linked)
    focal = selected.loc[selected["pathogen"].isin(FOCAL)]
    keys = ["Hospitalization date", "pathogen", "age_group"]
    total = focal.groupby(keys, observed=True).size().rename("count").reset_index()
    positive = (
        focal.loc[focal["result_val"].eq("Positive")]
        .groupby(keys, observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    total["result_type"] = "Total"
    positive["result_type"] = "Positive"
    observed = pd.concat([total, positive], ignore_index=True).set_index(
        keys + ["result_type"]
    )["count"]
    full_index = pd.MultiIndex.from_product(
        [
            pd.date_range(first_day, last_day, freq="D"),
            FOCAL,
            AGE_LABELS,
            ["Total", "Positive"],
        ],
        names=keys + ["result_type"],
    )
    return observed.reindex(full_index, fill_value=0).rename("count").reset_index()


def compare_incidence_series(
    linked, pipeline_linked, clinical, pipeline_clinical, output
):
    """Recalculate legacy and corrected focal-virus incidence with matched inputs."""
    processed = Path("Data/Processed")
    legacy_hosp = pd.read_csv(
        processed / "KPSC_ARI_nonCOVID_hospitalizations_by_day_age_group_sac_dedup.csv",
        index_col=0,
        parse_dates=True,
    )
    reference_tests = read_reference_test_counts(
        processed / "KPSC_ARI_hospitalized_pathogen_panel_test_counts_by_hosp_day"
        "_pathogen_age_group_sac_dedup.csv",
        parse_dates=["Hospitalization date"],
    )
    corrected_hosp = hospitalization_counts(clinical)
    reconstructed_legacy_hosp = hospitalization_counts(pipeline_clinical)
    first_test_day = reference_tests["Hospitalization date"].min()
    last_test_day = reference_tests["Hospitalization date"].max()
    corrected_tests = daily_panel_counts(linked, first_test_day, last_test_day)
    reconstructed_legacy_tests = daily_panel_counts(
        pipeline_linked,
        first_test_day,
        last_test_day,
    )

    hosp_rebuild = reconstructed_legacy_hosp.reindex(
        legacy_hosp.index, fill_value=0
    ).subtract(legacy_hosp, fill_value=0)
    if hosp_rebuild.to_numpy().any():
        raise ValueError("Rebuilt original hospitalization counts do not match cache")

    reference_cells = (
        reference_tests.loc[reference_tests["pathogen"].isin(FOCAL)]
        .set_index(["Hospitalization date", "pathogen", "age_group", "result_type"])[
            "count"
        ]
        .sort_index()
    )
    rebuilt_cells = (
        reconstructed_legacy_tests.loc[
            reconstructed_legacy_tests["pathogen"].isin(FOCAL)
        ]
        .set_index(["Hospitalization date", "pathogen", "age_group", "result_type"])[
            "count"
        ]
        .sort_index()
    )
    test_cell_diff = rebuilt_cells.subtract(reference_cells, fill_value=0)
    test_cell_diff = test_cell_diff.loc[test_cell_diff.ne(0)]
    print(
        "Original test-count cell audit:",
        json.dumps(
            {
                "different_cells": len(test_cell_diff),
                "absolute_count_difference": int(test_cell_diff.abs().sum()),
                "differences_by_pathogen_result": {
                    f"{pathogen}/{result}": int(differences.abs().sum())
                    for (pathogen, result), differences in test_cell_diff.groupby(
                        level=["pathogen", "result_type"]
                    )
                },
            },
            indent=2,
        ),
        flush=True,
    )

    population = pd.read_csv(
        processed / "KPSC_population_by_age_group_monthly_sac.csv",
        index_col=0,
        parse_dates=["month_start"],
    )
    legacy_tests = reference_tests
    scenario_tests = {"original": legacy_tests, "corrected": corrected_tests}
    scenario_hosp = {
        "original": legacy_hosp,
        "corrected": corrected_hosp,
    }
    records = []
    yearly_cases = []
    daily_population = population.resample("D").ffill().reindex(columns=AGE_LABELS)
    incidence_series = []
    for pathogen in FOCAL:
        estimates = {}
        estimated_cases = {}
        for scenario in ("original", "corrected"):
            estimate = calculate_proportion_positive_incidence(
                pathogen,
                aggregation="D",
                window_size=100,
                weighting_factor=0.01,
                sum_age_groups=False,
                hosp=True,
                pop_by_age_group_month=population,
                daily_hospitalization_counts=scenario_hosp[scenario],
                daily_test_counts_complete=scenario_tests[scenario],
                dedup=True,
                sac=True,
                dpx=False,
                improved_covid_exclusion=False,
            )
            estimates[scenario] = estimate
            daily_pop = daily_population.reindex(estimate.index)
            cases = estimate.mul(daily_pop)
            estimated_cases[scenario] = cases.sum(axis=1)
            all_age = estimated_cases[scenario] / daily_pop.sum(axis=1)
            age_series = (
                estimate.rename_axis("date")
                .rename_axis("age_group", axis=1)
                .stack()
                .rename("incidence_per_person")
                .reset_index()
            )
            age_series.loc[:, "scenario"] = scenario
            age_series.loc[:, "pathogen"] = pathogen
            incidence_series.append(age_series)
            incidence_series.append(
                all_age.rename("incidence_per_person")
                .rename_axis("date")
                .reset_index()
                .assign(age_group="All ages", pathogen=pathogen, scenario=scenario)
            )
            yearly = cases.sum(axis=1).resample("YS").sum()
            yearly_cases.append(
                yearly.rename("estimated_cases")
                .rename_axis("year")
                .reset_index()
                .assign(pathogen=pathogen, scenario=scenario)
            )

        old, new = estimates["original"], estimates["corrected"]
        old_cases = estimated_cases["original"]
        new_cases = estimated_cases["corrected"]
        common = old.index.intersection(new.index)
        for period, start, end in [
            ("pre_covid", "2015-10-01", "2020-02-29"),
            ("covid_era", "2020-03-01", None),
        ]:
            dates = common[common >= pd.Timestamp(start)]
            if end is not None:
                dates = dates[dates <= pd.Timestamp(end)]
            old_period_cases = old_cases.reindex(dates, fill_value=0)
            new_period_cases = new_cases.reindex(dates, fill_value=0)
            old_monthly = old_period_cases.resample("MS").sum()
            new_monthly = new_period_cases.resample("MS").sum()
            monthly_nonzero = old_monthly.ne(0)
            old_all_age = old.loc[dates].mul(daily_population.reindex(dates)).sum(
                axis=1
            ) / daily_population.reindex(dates).sum(axis=1)
            new_all_age = new.loc[dates].mul(daily_population.reindex(dates)).sum(
                axis=1
            ) / daily_population.reindex(dates).sum(axis=1)
            records.append(
                {
                    "pathogen": pathogen,
                    "period": period,
                    "days": len(dates),
                    "original_estimated_cases": old_period_cases.sum(),
                    "corrected_estimated_cases": new_period_cases.sum(),
                    "total_estimated_cases_change_pct": (
                        100 * (new_period_cases.sum() / old_period_cases.sum() - 1)
                        if old_period_cases.sum()
                        else np.nan
                    ),
                    "mean_absolute_monthly_change_pct": (
                        100
                        * (
                            (
                                new_monthly[monthly_nonzero]
                                - old_monthly[monthly_nonzero]
                            )
                            / old_monthly[monthly_nonzero]
                        )
                        .abs()
                        .mean()
                        if monthly_nonzero.any()
                        else np.nan
                    ),
                    "daily_all_age_incidence_correlation": old_all_age.corr(
                        new_all_age
                    ),
                    "days_with_changed_estimate": int(
                        old_period_cases.ne(new_period_cases).sum()
                    ),
                }
            )

    pd.DataFrame(records).to_csv(
        output / "covid_exclusion_incidence_comparison.csv", index=False
    )
    pd.concat(yearly_cases, ignore_index=True).to_csv(
        output / "covid_exclusion_incidence_by_year.csv",
        index=False,
    )
    series = pd.concat(incidence_series, ignore_index=True)
    series.to_csv(output / "covid_exclusion_incidence_series.csv", index=False)

    count_comparison = []
    for scenario, counts in scenario_tests.items():
        counts = counts.loc[counts["pathogen"].isin(FOCAL)].copy()
        counts.loc[:, "year"] = pd.to_datetime(counts["Hospitalization date"]).dt.year
        summary = (
            counts.groupby(["pathogen", "year", "result_type"], observed=True)["count"]
            .sum()
            .unstack("result_type", fill_value=0)
        )
        for (pathogen, year), row in summary.iterrows():
            count_comparison.append(
                {
                    "pathogen": pathogen,
                    "year": year,
                    "scenario": scenario,
                    "positive_tests": int(row.get("Positive", 0)),
                    "total_tests": int(row.get("Total", 0)),
                    "positivity_pct": (
                        100 * row.get("Positive", 0) / row.get("Total", 0)
                        if row.get("Total", 0)
                        else np.nan
                    ),
                }
            )
    counts_by_year = pd.DataFrame(count_comparison)
    counts_by_year.to_csv(
        output / "covid_exclusion_panel_counts_by_year.csv",
        index=False,
    )

    # Check that the reconstructed original series is the same as the standard
    # saved 100-day, factor-0.01 smoothed output before interpreting differences.
    parity = []
    for pathogen in FOCAL:
        saved_path = processed / (
            f"KPSC_panel_proportion_positive_ARI_nonCOVID_{pathogen.full_name}"
            "_incidence_age_hosp_daily_smoothed.csv"
        )
        saved = pd.read_csv(saved_path, index_col=0, parse_dates=True)
        rebuilt = calculate_proportion_positive_incidence(
            pathogen,
            aggregation="D",
            window_size=100,
            weighting_factor=0.01,
            sum_age_groups=False,
            hosp=True,
            pop_by_age_group_month=population,
            daily_hospitalization_counts=legacy_hosp,
            daily_test_counts_complete=legacy_tests,
            dedup=True,
            sac=True,
            dpx=False,
            improved_covid_exclusion=False,
        )
        common_dates = saved.index.intersection(rebuilt.index)
        difference = (saved.loc[common_dates] - rebuilt.loc[common_dates]).abs()
        parity.append(
            {
                "pathogen": pathogen,
                "saved_days": len(common_dates),
                "max_absolute_age_specific_difference": float(
                    difference.to_numpy().max()
                ),
            }
        )
    pd.DataFrame(parity).to_csv(
        output / "covid_exclusion_series_parity.csv", index=False
    )


def build_cohort(linked, same_day=False):
    valid = linked.loc[
        linked["pathogen"].isin(FOCAL)
        & linked["result_val"].isin(["Positive", "Negative"])
    ].copy()
    valid.loc[:, "positive"] = valid["result_val"].eq("Positive")
    index = EPISODE + (["Test date"] if same_day else [])
    wide = valid[index].drop_duplicates()
    for pathogen in FOCAL:
        results = (
            valid.loc[valid["pathogen"].eq(pathogen)]
            .groupby(index, as_index=False, observed=True)["positive"]
            .max()
            .rename(columns={"positive": pathogen})
        )
        wide = wide.merge(results, on=index, how="inner", validate="one_to_one")
    if same_day:
        # A single complete test day per admission avoids weighting repeatedly
        # tested patients more heavily. Prefer the day closest to admission.
        wide.loc[:, "distance"] = (
            wide["Test date"] - wide["Hospitalization date"]
        ).dt.days.abs()
        wide = wide.sort_values(EPISODE + ["distance", "Test date"])
        wide = wide.drop_duplicates(EPISODE).drop(columns="distance")
    ages = linked[EPISODE + ["age_group"]].drop_duplicates()
    if ages.duplicated(EPISODE).any():
        raise ValueError("An admission has conflicting age groups")
    wide = wide.merge(ages, on=EPISODE, validate="one_to_one")
    if wide.duplicated(EPISODE).any():
        raise ValueError("Co-detection cohort contains duplicate admission keys")
    if wide.empty:
        raise ValueError("No complete six-virus panels with valid binary results")
    return wide


def add_broader_viruses(cohort, raw_linked, same_day=False):
    d = raw_linked.loc[raw_linked["result_val"].eq("Positive")].copy()
    names = d["pathogen"]
    nodes = names.map(pathogens.TAXONOMY.get)
    viral = nodes.map(
        lambda node: node is not None
        and node.is_a(pathogens.VIRUS)
        and not node.is_a(pathogens.RV)
    ) | (
        nodes.isna() & names.str.contains("VIRUS|SARS-COV", regex=True, na=False)
    )
    d = d.loc[viral]
    mapped = filter_to_panel_tests_mapping(d["pathogen"])
    d.loc[:, "virus"] = mapped
    keys = EPISODE + (["Test date"] if same_day else [])
    positives = d.groupby(keys, observed=True)["virus"].agg(set)
    lookup = pd.MultiIndex.from_frame(cohort[keys])
    sets = positives.reindex(lookup).apply(lambda x: x if isinstance(x, set) else set())
    for pathogen in FOCAL:
        cohort.loc[:, f"other_virus_{pathogen}"] = [
            bool(viruses - {pathogen}) for viruses in sets
        ]
    return cohort


def filter_to_panel_tests_mapping(names):
    """Collapse subtype assays without treating RSV/flu subtypes as co-infections."""
    def collapse(name):
        node = pathogens.TAXONOMY.get(name)
        if node is None:
            return name
        return next((ancestor for ancestor in node.lineage if ancestor in FOCAL), node)

    return names.map(collapse)


def wilson(successes, total):
    if total == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(0.975)
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
    half /= 1 + z * z / total
    return max(0, center - half), min(1, center + half)


def summarize(cohort, broader=False):
    records = []
    n_positive = cohort[FOCAL].sum(axis=1)
    for rank, pathogen in enumerate(FOCAL, 1):
        positive = cohort[pathogen]
        other = cohort[f"other_virus_{pathogen}"] if broader else n_positive.gt(1)
        total = int(positive.sum())
        co = int((positive & other).sum())
        low, high = wilson(co, total)
        records.append(
            {
                "pathogen": pathogen,
                "lower_pathogenicity_rank": rank,
                "positive_admissions": total,
                "codetected_admissions": co,
                "codetection_fraction": co / total if total else np.nan,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(records)


def rank_test(fractions):
    values = np.asarray(fractions, dtype=float)
    if len(values) != 6 or not np.isfinite(values).all() or np.ptp(values) == 0:
        return {"rho": None, "p_two_sided": None, "p_increasing": None}
    ranks = stats.rankdata(values)
    x = np.arange(1, 7)
    rho = float(stats.pearsonr(x, ranks).statistic)
    null = np.array([stats.pearsonr(x, p).statistic for p in permutations(ranks)])
    return {
        "rho": rho,
        "p_two_sided": float(np.mean(np.abs(null) >= abs(rho) - 1e-12)),
        "p_increasing": float(np.mean(null >= rho - 1e-12)),
    }


def background_adjustment(cohort):
    """Compare co-detection to focal-negative admissions of the same age/month."""
    cohort = cohort.copy()
    cohort.loc[:, "month"] = (
        cohort["Hospitalization date"].dt.to_period("M").astype(str)
    )
    records = []
    n_positive = cohort[FOCAL].sum(axis=1)
    for pathogen in FOCAL:
        d = cohort[["age_group", "month", pathogen]].copy()
        d.loc[:, "other"] = n_positive.sub(cohort[pathogen].astype(int)).gt(0)
        d.loc[:, "focal_positive"] = cohort[pathogen].astype(int)
        d.loc[:, "co"] = (cohort[pathogen] & d["other"]).astype(int)
        d.loc[:, "negative_other"] = (~cohort[pathogen] & d["other"]).astype(int)
        grouped = d.groupby(["age_group", "month"], observed=True).agg(
            n=("other", "size"),
            positives=("focal_positive", "sum"),
            co=("co", "sum"),
            negative_other=("negative_other", "sum"),
        )
        grouped.loc[:, "negatives"] = grouped["n"] - grouped["positives"]
        usable = grouped.loc[grouped["negatives"].ge(20)]
        expected = (
            usable["positives"] * usable["negative_other"] / usable["negatives"]
        ).sum()
        observed = int(usable["co"].sum())
        positives = int(usable["positives"].sum())
        records.append(
            {
                "pathogen": pathogen,
                "included_positive_admissions": positives,
                "fraction_positives_covered": (
                    positives / cohort[pathogen].sum()
                    if cohort[pathogen].any()
                    else np.nan
                ),
                "observed_codetections": observed,
                "expected_codetections": expected,
                "observed_fraction": observed / positives if positives else np.nan,
                "expected_fraction": expected / positives if positives else np.nan,
                "observed_expected_ratio": observed / expected if expected else np.nan,
            }
        )
    return pd.DataFrame(records)


def save_analysis(cohort, output, label):
    summary = summarize(cohort)
    broader = summarize(cohort, broader=True)
    background = background_adjustment(cohort)
    summary.to_csv(output / f"{label}_summary.csv", index=False)
    broader.to_csv(output / f"{label}_any_other_virus.csv", index=False)
    background.to_csv(output / f"{label}_background_adjusted.csv", index=False)
    age_tables = []
    broader_age_tables = []
    for age, d in cohort.groupby("age_group", observed=True):
        table = summarize(d)
        table.loc[:, "age_group"] = str(age)
        age_tables.append(table)
        table = summarize(d, broader=True)
        table.loc[:, "age_group"] = str(age)
        broader_age_tables.append(table)
    ages = pd.concat(age_tables, ignore_index=True)
    ages.to_csv(output / f"{label}_by_age.csv", index=False)
    broader_ages = pd.concat(broader_age_tables, ignore_index=True)
    broader_ages.to_csv(output / f"{label}_any_other_virus_by_age.csv", index=False)
    weights = cohort["age_group"].value_counts(normalize=True)
    age_fractions = ages.pivot(
        index="pathogen",
        columns="age_group",
        values="codetection_fraction",
    ).reindex(index=FOCAL, columns=weights.index)
    # Do not silently reweight away ages in which a pathogen has no positives.
    standardized = age_fractions.mul(weights, axis=1).sum(
        axis=1, min_count=len(weights)
    )
    standardized.rename("age_standardized_fraction").to_csv(
        output / f"{label}_age_standardized.csv",
    )
    broader_standardized = (
        broader_ages.pivot(
            index="pathogen",
            columns="age_group",
            values="codetection_fraction",
        )
        .reindex(index=FOCAL, columns=weights.index)
        .mul(weights, axis=1)
        .sum(
            axis=1,
            min_count=len(weights),
        )
    )
    broader_standardized.rename("age_standardized_fraction").to_csv(
        output / f"{label}_any_other_virus_age_standardized.csv",
    )
    positives = cohort[FOCAL].astype(int)
    pairs = positives.T @ positives
    pairs.to_csv(output / f"{label}_pair_counts.csv")
    pairs.div(positives.sum(), axis=0).to_csv(output / f"{label}_pair_fractions.csv")
    totals = positives.sum()
    pair_table = pd.DataFrame(
        [
            {
                "pathogen_1": first,
                "pathogen_2": second,
                "positive_1": int(totals[first]),
                "positive_2": int(totals[second]),
                "observed_codetections": int(pairs.loc[first, second]),
                "expected_codetections": totals[first] * totals[second] / len(cohort),
            }
            for first, second in combinations(FOCAL, 2)
        ]
    )
    probability = pair_table["expected_codetections"] / len(cohort)
    pair_table["binomial_95_lower"] = stats.binom.ppf(
        0.025, len(cohort), probability
    ).astype(int)
    pair_table["binomial_95_upper"] = stats.binom.ppf(
        0.975, len(cohort), probability
    ).astype(int)
    pair_table.to_csv(output / f"{label}_pair_observed_expected.csv", index=False)
    print(
        f"{label}: observed and naive expected pairwise co-detections "
        f"(independence; 95% binomial prediction interval; "
        f"{len(cohort):,} admissions)",
        flush=True,
    )
    print(pair_table.to_string(index=False, float_format="{:.2f}".format), flush=True)
    temporal = []
    for pathogen in FOCAL:
        d = cohort[["Hospitalization date", pathogen]].copy()
        d.loc[:, "codetected"] = cohort[pathogen] & cohort[FOCAL].sum(axis=1).gt(1)
        d.loc[:, "any_other_virus"] = (
            cohort[pathogen] & cohort[f"other_virus_{pathogen}"]
        )
        d.loc[:, "positive"] = d[pathogen].astype(int)
        d.loc[:, "n"] = 1
        monthly = (
            d.set_index("Hospitalization date")[
                ["n", "positive", "codetected", "any_other_virus"]
            ]
            .resample("MS")
            .sum()
        )
        monthly.loc[:, "pathogen"] = pathogen
        monthly.loc[:, "fraction_removed_if_all_codetections_incidental"] = monthly[
            "codetected"
        ] / monthly["positive"].replace(0, np.nan)
        monthly.loc[:, "positivity"] = monthly["positive"] / monthly["n"].replace(
            0, np.nan
        )
        monthly.loc[:, "single_detection_positivity"] = (
            monthly["positive"] - monthly["codetected"]
        ) / monthly["n"].replace(0, np.nan)
        monthly.loc[:, "no_other_virus_positivity"] = (
            monthly["positive"] - monthly["any_other_virus"]
        ) / monthly["n"].replace(0, np.nan)
        temporal.append(monthly)
    pd.concat(temporal).to_csv(output / f"{label}_monthly.csv")
    return {
        "admissions": len(cohort),
        "patients": int(cohort["StudyID"].nunique()),
        "date_min": str(cohort["Hospitalization date"].min().date()),
        "date_max": str(cohort["Hospitalization date"].max().date()),
        "focal_codetection_rank_test": rank_test(summary["codetection_fraction"]),
        "broader_virus_rank_test": rank_test(broader["codetection_fraction"]),
        "age_standardized_rank_test": rank_test(standardized),
        "broader_virus_age_standardized_rank_test": rank_test(broader_standardized),
        "background_ratio_rank_test": rank_test(background["observed_expected_ratio"]),
    }


def plot_results(output):
    primary = pd.read_csv(output / "hospitalization_window_summary.csv")
    broader = pd.read_csv(output / "hospitalization_window_any_other_virus.csv")
    same = pd.read_csv(output / "same_day_panel_summary.csv")
    background = pd.read_csv(output / "hospitalization_window_background_adjusted.csv")
    pairs = pd.read_csv(
        output / "hospitalization_window_pair_fractions.csv", index_col=0
    )
    age = pd.read_csv(output / "hospitalization_window_age_standardized.csv")
    broader_age = pd.read_csv(
        output / "hospitalization_window_any_other_virus_age_standardized.csv",
    )
    fig, grid = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    axes = grid.ravel()
    x = np.arange(6)
    for table, offset, label, color in [
        (primary, -0.12, "Other focal virus (admission window)", "#3274a1"),
        (same, 0, "Other focal virus (same test day)", "#36854b"),
        (broader, 0.12, "Any other measured virus (window)", "#b56b2c"),
    ]:
        y = table["codetection_fraction"].to_numpy()
        axes[0].errorbar(
            x + offset,
            100 * y,
            yerr=100 * np.vstack([y - table["ci_low"], table["ci_high"] - y]),
            fmt="o",
            capsize=3,
            color=color,
            label=label,
        )
    axes[0].set(
        xticks=x,
        xticklabels=LABELS,
        ylabel="Co-detected among positives (%)",
        xlabel="Decreasing assumed pathogenicity",
    )
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].plot(
        x,
        100 * age["age_standardized_fraction"],
        "o-",
        color="#3274a1",
        label="Other focal virus",
    )
    axes[1].plot(
        x,
        100 * broader_age["age_standardized_fraction"],
        "o-",
        color="#b56b2c",
        label="Any other measured virus",
    )
    axes[1].set(
        xticks=x,
        xticklabels=LABELS,
        ylabel="Age-standardized co-detection (%)",
        xlabel="Decreasing assumed pathogenicity",
        title="Common age mix of tested admissions",
        ylim=(0, None),
    )
    axes[1].legend(fontsize=8)
    image = axes[2].imshow(
        100 * pairs.mask(np.eye(6, dtype=bool)), cmap="Blues", vmin=0
    )
    axes[2].set(
        xticks=x,
        xticklabels=LABELS,
        yticks=x,
        yticklabels=LABELS,
        xlabel="Other detected virus",
        ylabel="Focal-positive virus",
    )
    for i in range(6):
        for j in range(6):
            if i != j:
                axes[2].text(
                    j,
                    i,
                    f"{100 * pairs.iloc[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
    fig.colorbar(image, ax=axes[2], label="% of row-virus positives", shrink=0.8)
    axes[3].plot(x, background["observed_expected_ratio"], "o-", color="#3274a1")
    axes[3].axhline(1, color="gray", linestyle="--")
    axes[3].set(
        xticks=x,
        xticklabels=LABELS,
        ylabel="Observed / background co-detections",
        xlabel="Decreasing assumed pathogenicity",
        title="Background matched on age + calendar month",
    )
    for extension in ("png", "pdf"):
        fig.savefig(output / f"codetection_pathogenicity.{extension}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("Figures/HitchhikerBias")
    )
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (
        linked,
        raw_linked,
        pipeline_linked,
        clinical,
        pipeline_clinical,
        audit,
    ) = load_linked_tests(Path("Data/Raw/KPSC"))
    # Audit the legacy selection separately: its marginal counts alone cannot
    # recover joint outcomes, and its repeat-test filter is pathogen-specific.
    legacy = filter_multiple_testing(pipeline_linked)
    observed = legacy.groupby(["pathogen", "result_val"], observed=True).size()
    reference = read_reference_test_counts(
        "Data/Processed/KPSC_ARI_hospitalized_pathogen_panel_test_counts_by_hosp_day"
        "_pathogen_age_group_sac_dedup.csv",
    )
    reference = reference.groupby(["pathogen", "result_type"])["count"].sum()
    checks = []
    for pathogen in FOCAL:
        for result in ["Positive", "Total"]:
            rebuilt = (
                int(observed.get((pathogen, "Positive"), 0))
                if result == "Positive"
                else int(legacy["pathogen"].eq(pathogen).sum())
            )
            target = int(reference.loc[(pathogen, result)])
            checks.append(
                {
                    "pathogen": pathogen,
                    "result_type": result,
                    "rebuilt": rebuilt,
                    "reference": target,
                    "difference": rebuilt - target,
                }
            )
    pd.DataFrame(checks).to_csv(
        args.output_dir / "pipeline_count_audit.csv", index=False
    )
    audit["pipeline_audit_all_counts_match"] = all(
        row["difference"] == 0 for row in checks
    )
    print("Pipeline count audit:", json.dumps(checks, indent=2), flush=True)
    pipeline_cohort = build_cohort(legacy)
    summarize(pipeline_cohort).to_csv(
        args.output_dir / "pipeline_selection_summary.csv",
        index=False,
    )
    audit["pipeline_selection"] = {
        "complete_admissions": len(pipeline_cohort),
        "rank_test": rank_test(summarize(pipeline_cohort)["codetection_fraction"]),
        "note": "Uses the original COVID exclusion and pathogen-specific repeat-test "
        "selection, then restricts to admissions retaining all six valid results.",
    }
    audit["definitions"] = {
        "primary": "One admission, any positive within +/-14 days, complete six-virus "
        "panel test days only; all six must have valid positive/negative results.",
        "same_day": "One complete valid panel day per admission, closest to admission "
        "(earlier day breaks ties); co-detection on that day only.",
        "broader": "Any other recorded positive respiratory virus on eligible panel "
        "days; includes rhino/enterovirus, seasonal coronaviruses, PIV1/2/4, "
        "SARS-CoV-2. Bacteria and rotavirus excluded. Testing is not uniform.",
        "covid": "Exclude an admission if ANY ARI hospital U07.1 record for that "
        "patient lies within +/-14 days, before the existing 14-day dedup. "
        "The original loader can retain an admission if a different COVID "
        "record is farther away; its exact behavior is audited separately.",
        "age_standardization": "Direct standardization to the age distribution of all "
        "admissions in the complete six-virus panel cohort. "
        "Sparse pathogen-positive age cells can be unstable.",
        "background": "Expected co-detections use other-focal-virus positivity among "
        "focal-negative admissions in the same age group and calendar "
        "month; require >=20 focal-negative admissions per stratum.",
        "inference": "Wilson intervals are descriptive admission-binomial intervals, "
        "not patient-cluster adjusted. Exact Spearman permutation tests "
        "use six pathogen-level observations, not patient-level evidence.",
        "interpretation": "Co-detection is not causal attribution. Dropping every "
        "co-detection is a sensitivity scenario, not estimated bias.",
    }
    for label, same_day in [
        ("hospitalization_window", False),
        ("same_day_panel", True),
    ]:
        cohort = build_cohort(linked, same_day=same_day)
        cohort = add_broader_viruses(cohort, raw_linked, same_day=same_day)
        audit[label] = save_analysis(cohort, args.output_dir, label)
        print(label, json.dumps(audit[label], indent=2), flush=True)
        print(summarize(cohort).to_string(index=False), flush=True)
    compare_incidence_series(
        linked,
        pipeline_linked,
        clinical,
        pipeline_clinical,
        args.output_dir,
    )
    plot_results(args.output_dir)
    with (args.output_dir / "analysis_details.json").open("w") as stream:
        json.dump(audit, stream, indent=2)
    print(f"Saved aggregate results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()