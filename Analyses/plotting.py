## SIR model with n susceptibility classes, for a single pathogen
## BJS September 2024

import os
import re
import warnings
from dataclasses import replace
from pathlib import Path

import corner
import emcee
import jax
import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
from diffrax import (
    ConstantStepSize,
    ControlTerm,
    Dopri5,
    Euler,
    MultiTerm,
    ODETerm,
    PIDController,
    RESULTS,
    SaveAt,
    VirtualBrownianTree,
    diffeqsolve,
)
from matplotlib import cm as colormaps
from matplotlib import ticker
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.dates import date2num
from control_parameters import ControlParameters, FitSource, FitSourceSet
from flunet_suppression_violin import evaluate_suppression_zhao
from utils import (
    calculate_population_size,
    calculate_R0_from_values,
    constrained_immunity,
    date_to_t,
    load_mcmc_chain,
    load_optimization_results,
    parameters_names_bounds,
    pathogen_parameters,
    sum_age_to,
    susceptibility,
    t_to_date,
    x_to_params,
)

N_C = 2
N_S = 3
# NAG = 7
from JAX_ODEs import deltas, stochastic_deltas

##### General plotting parameters #####
hsv_colors = colormaps.hsv(-0.02 + np.arange(7) / 7)
hsv_colors[3] = colormaps.hsv((3 / 7) + 0.095)
# '#ff0000', '#ffb700', '#6cff00', '#00ffc0', '#00bbff', '#1900ff', '#f300ff'


def _draw_test_positives(n_tests, p, overdispersion):
    if not 0 <= overdispersion < 1:
        raise ValueError("overdispersion must be in [0, 1).")
    if overdispersion > 0:
        p = p.copy()
        interior = (p > 0) & (p < 1)
        concentration = 1 / overdispersion - 1
        p[interior] = np.random.beta(
            p[interior] * concentration, (1 - p[interior]) * concentration
        )
    return np.random.binomial(n_tests, p)


def _load_source_chain(source: FitSource, *, betat=None, lhs=None, **kwargs):
    betat = source.betat if betat is None else betat
    lhs = source.lhs if lhs is None else lhs
    chain = load_mcmc_chain(
        source.controls,
        source.seed,
        prune=source.prune,
        just_chain=True,
        betat=betat,
        lhs=lhs,
        **kwargs,
    )
    if chain is None or chain.ndim != 2 or not len(chain):
        raise ValueError(
            f"No usable MCMC samples for {source.controls.pathogen.full_name} "
            f"(seed={source.seed}, prune={source.prune}, betat={betat}, lhs={lhs})."
        )
    return chain


def _fit_sample_path(source: FitSource, NAG, n_samples):
    pathogen, lockdown, option1, option2 = source.controls.legacy_options()
    return (
        f"Data/Processed/fit_samples_{pathogen}_{lockdown}_{option1}_{option2}_"
        f"{source.seed}_prune{source.prune}_betat{int(source.betat)}_"
        f"lhs{int(source.lhs)}_NAG{NAG}_n{n_samples}.npy"
    )


def lockdown_incidence_plot(
    ax,
    state0,
    params,
    points,
    T_LOCKDOWN,
    solution=None,
    label="Observed cases",
    color="#648FFF",
    linewidth=1,
    alpha=1,
    by_age=False,
    AGE_GROUP_NAMES=None,
    select_age_group=None,
    relative=False,
    deltas=deltas,
    obs=None,
    times=None,
    start_t=date_to_t("2015-10-01"),
    end_t=date_to_t("2025-05-01"),
    factor=1,
    p_time_to_obs=[1],
    NAG=7,
    AGE_GROUPS=None,
    max_month=None,
    test_data=None,
    daily_hospitalization_rates=None,
    aggregation=None,
    uncertainty="confidence",
    overdispersion=0,
):
    if solution is None:
        term = ODETerm(deltas)
        solver = Dopri5()
        saveat = SaveAt(ts=points)
        step_controller = PIDController(rtol=1e-5, atol=1e-5)
        solution = diffeqsolve(
            term,
            solver,
            t0=0,
            t1=int(points[-1]),
            dt0=None,
            stepsize_controller=step_controller,
            saveat=saveat,
            y0=state0.flatten(),
            args=params,
            max_steps=None,
        )

    if times is None:
        times = solution.ts

    values = solution.ys.T
    dates = [t_to_date(t) for t in times]
    start_index = np.argmin(times <= start_t)
    end_index = np.argmin(times <= end_t)
    if end_index <= start_index:
        end_index = len(times)

    trajectory = np.diff(values[-NAG:, :], axis=1).T
    expected_obs = np.sum(
        [
            np.roll(trajectory, i, axis=0) * p_time_to_obs[i]
            for i in range(len(p_time_to_obs))
        ],
        axis=0,
    )
    if (AGE_GROUPS is not None) and (max_month is not None):
        expected_obs = sum_age_to(expected_obs, max_month, AGE_GROUPS)

    # Resolve optional single-age-group selection
    selected_age_idx = None
    if select_age_group is not None:
        by_age = True
        if isinstance(select_age_group, str):
            if AGE_GROUP_NAMES is None:
                raise ValueError(
                    "AGE_GROUP_NAMES must be provided when select_age_group is a string."
                )
            selected_age_idx = AGE_GROUP_NAMES.index(select_age_group)
        else:
            selected_age_idx = int(select_age_group)
        if selected_age_idx < 0 or selected_age_idx >= NAG:
            raise ValueError(f"select_age_group index must be between 0 and {NAG - 1}.")

    if by_age:
        hsv_colors = colormaps.hsv(-0.02 + np.arange(NAG) / NAG)
        hsv_colors[3] = colormaps.hsv((3 / NAG) + 0.28 / NAG)
        pop_size_by_age = calculate_population_size(values, NAG=NAG)[1:]
        if (AGE_GROUPS is not None) and (max_month is not None):
            pop_size_by_age = sum_age_to(pop_size_by_age, max_month, AGE_GROUPS)
        obs = factor * expected_obs

        if relative:
            divisor = np.max(obs[start_index : np.argmin(times <= T_LOCKDOWN)], axis=0)
        else:
            divisor = pop_size_by_age[start_index:end_index].T

        if selected_age_idx is None:
            for i_age in range(NAG):
                if uncertainty != "draw":
                    ax.plot(
                        dates[(start_index + 1) : end_index],
                        obs[start_index:end_index, i_age] / divisor[i_age],
                        label=AGE_GROUP_NAMES[i_age]
                        if AGE_GROUP_NAMES is not None
                        else f"Age {i_age}",
                        color=hsv_colors[i_age],
                        linewidth=linewidth,
                        alpha=alpha,
                    )
            mx = 1.1 * np.max(
                np.max(obs / pop_size_by_age, axis=1)[start_index:end_index]
            )
        else:
            series = (
                obs[start_index:end_index, selected_age_idx] / divisor[selected_age_idx]
            )
            age_label = (
                AGE_GROUP_NAMES[selected_age_idx]
                if AGE_GROUP_NAMES is not None
                else f"Age {selected_age_idx}"
            )
            if uncertainty != "draw":
                ax.plot(
                    dates[(start_index + 1) : end_index],
                    series,
                    label=label if label != "Observed cases" else age_label,
                    color=color if color is not None else hsv_colors[selected_age_idx],
                    linewidth=linewidth,
                    alpha=alpha,
                )
            mx = 1.1 * np.max(series)
    else:
        obs = (
            factor * np.sum(expected_obs, axis=1) / np.sum(values[:-NAG, :], axis=0)[1:]
        )
        if relative:
            pre_mx = np.max(obs[start_index : np.argmin(times <= T_LOCKDOWN)])
            if uncertainty != "draw":
                ax.plot(
                    dates[(start_index + 1) : end_index],
                    obs[start_index:end_index] / pre_mx,
                    label=label,
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )
            mx = 1.1 * np.max(obs[start_index:end_index]) / pre_mx
        else:
            if uncertainty != "draw":
                ax.plot(
                    dates[(start_index + 1) : end_index],
                    obs[start_index:end_index],
                    label=label,
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )
            mx = 1.1 * np.max(np.array(obs[start_index:end_index]))

    # Plot 95% binomial CI or a drawn trajectory if test_data is provided.
    if test_data is not None:
        if by_age and selected_age_idx is not None:
            pop_size_by_age = calculate_population_size(values, NAG=NAG)
            overall_hosp = (
                daily_hospitalization_rates[:, selected_age_idx]
                * pop_size_by_age[start_index + 1 : end_index, selected_age_idx]
            )
            expected_obs_col = expected_obs[start_index:end_index, selected_age_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                expected_prop = expected_obs_col / overall_hosp
            n_tests = test_data[1:, selected_age_idx, 0]
            # Aggregate if needed
            if aggregation is not None:
                dates_agg = dates[(start_index + 1) : end_index]
                agg_freq_map = {"D": "D", "W": "W", "M": "MS"}
                agg_freq = agg_freq_map.get(aggregation[0], "D")

                pop_size_col = pop_size_by_age[
                    start_index + 1 : end_index, selected_age_idx
                ]
                df_agg = pd.DataFrame(
                    {
                        "date": dates_agg,
                        "expected_obs": expected_obs_col,
                        "overall_hosp": overall_hosp,
                        "expected_prop": expected_prop,
                        "pop_size": pop_size_col,
                        "n_tests": n_tests,
                    }
                )
                df_agg.loc[:, "date"] = pd.to_datetime(df_agg["date"])
                df_agg = df_agg.set_index("date")

                expected_obs_col = (
                    df_agg["expected_obs"].resample(agg_freq).sum().values
                )
                overall_hosp = df_agg["overall_hosp"].resample(agg_freq).sum().values
                pop_size_col = df_agg["pop_size"].resample(agg_freq).first().values
                with np.errstate(divide="ignore", invalid="ignore"):
                    expected_prop = expected_obs_col / overall_hosp
                dates_agg = (
                    df_agg["expected_obs"].resample(agg_freq).sum().index.to_list()
                )
                n_tests = df_agg["n_tests"].resample(agg_freq).sum().values
            else:
                dates_agg = dates[(start_index + 1) : end_index]
                pop_size_col = pop_size_by_age[start_index:end_index, selected_age_idx]
                overall_hosp = overall_hosp[start_index:end_index]

            ci_lower = np.zeros_like(expected_prop)
            ci_upper = np.zeros_like(expected_prop)
            drawn_path = np.zeros_like(expected_prop)

            if uncertainty == "draw":
                p = np.clip(expected_prop, 0, 1)
                p = np.nan_to_num(p, nan=0.0)
                n_int = np.maximum(n_tests.astype(int), 0)
                draw_k = _draw_test_positives(n_int, p, overdispersion)
                denom = n_tests * pop_size_col
                with np.errstate(divide="ignore", invalid="ignore"):
                    drawn_path = np.where(
                        n_tests > 0, overall_hosp * draw_k / denom, np.nan
                    )
            elif uncertainty == "confidence":
                for t_idx in range(len(expected_prop)):
                    if n_tests[t_idx] > 0:
                        p = np.clip(expected_prop[t_idx], 0, 1)
                        ci_lower[t_idx] = (
                            overall_hosp[t_idx]
                            * sp.stats.binom.ppf(0.025, n_tests[t_idx], p)
                            / (n_tests[t_idx] * pop_size_col[t_idx])
                        )
                        ci_upper[t_idx] = (
                            overall_hosp[t_idx]
                            * sp.stats.binom.ppf(0.975, n_tests[t_idx], p)
                            / (n_tests[t_idx] * pop_size_col[t_idx])
                        )

            agg_factor_map = {"D": 1, "W": 7, "M": 30.44}
            agg_factor = (
                agg_factor_map.get(aggregation[0], 1) if aggregation is not None else 1
            )

            if uncertainty == "confidence":
                ax.fill_between(
                    dates_agg,
                    factor * ci_lower / agg_factor,
                    factor * ci_upper / agg_factor,
                    alpha=0.2,
                    color=color,
                )
            elif uncertainty == "draw":
                age_label = (
                    AGE_GROUP_NAMES[selected_age_idx]
                    if AGE_GROUP_NAMES is not None
                    else f"Age {selected_age_idx}"
                )
                plot_label = label if label != "Observed cases" else age_label
                plot_color = (
                    color if color is not None else hsv_colors[selected_age_idx]
                )

                ax.plot(
                    dates_agg,
                    factor * drawn_path / agg_factor,
                    label=plot_label,
                    color=plot_color,
                    linewidth=linewidth,
                    alpha=alpha,
                )
                mx = np.nanmax(factor * drawn_path / agg_factor)

        elif not by_age:
            pop_size_by_age = calculate_population_size(values, NAG=NAG)
            overall_hosp = np.sum(
                (
                    daily_hospitalization_rates
                    * pop_size_by_age[start_index + 1 : end_index, :]
                ),
                axis=1,
            )
            expected_obs_agg = np.sum(expected_obs[start_index:end_index], axis=1)
            expected_prop = expected_obs_agg / overall_hosp
            n_tests = (
                np.sum(test_data[1:, :, 0], axis=1)
                if test_data.ndim == 3
                else test_data[:, 0]
            )
            # Aggregate if needed
            if aggregation is not None:
                dates_agg = dates[(start_index + 1) : end_index]
                agg_freq_map = {"D": "D", "W": "W", "M": "MS"}
                agg_freq = agg_freq_map.get(aggregation[0], "D")

                pop_size_agg = np.sum(
                    pop_size_by_age[start_index + 1 : end_index, :], axis=1
                )
                df_agg = pd.DataFrame(
                    {
                        "date": dates_agg,
                        "expected_obs": expected_obs_agg,
                        "overall_hosp": overall_hosp,
                        "expected_prop": expected_prop,
                        "pop_size": pop_size_agg,
                        "n_tests": n_tests,
                    }
                )
                df_agg.loc[:, "date"] = pd.to_datetime(df_agg["date"])
                df_agg = df_agg.set_index("date")

                expected_obs_agg = (
                    df_agg["expected_obs"].resample(agg_freq).sum().values
                )
                overall_hosp = df_agg["overall_hosp"].resample(agg_freq).sum().values
                pop_size_agg = df_agg["pop_size"].resample(agg_freq).first().values
                with np.errstate(divide="ignore", invalid="ignore"):
                    expected_prop = expected_obs_agg / overall_hosp
                n_tests = df_agg["n_tests"].resample(agg_freq).sum().values
                dates_agg = (
                    df_agg["expected_obs"].resample(agg_freq).sum().index.to_list()
                )
            else:
                dates_agg = dates[(start_index + 1) : end_index]
                pop_size_agg = np.sum(pop_size_by_age[start_index:end_index, :], axis=1)

            ci_lower = np.zeros_like(expected_prop)
            ci_upper = np.zeros_like(expected_prop)
            drawn_path = np.zeros_like(expected_prop)

            if uncertainty == "draw":
                p = np.clip(expected_prop, 0, 1)
                n_int = np.maximum(n_tests.astype(int), 0)
                draw_k = _draw_test_positives(n_int, p, overdispersion)
                denom = n_tests * pop_size_agg
                with np.errstate(divide="ignore", invalid="ignore"):
                    drawn_path = np.where(
                        n_tests > 0, overall_hosp * draw_k / denom, np.nan
                    )
            elif uncertainty == "confidence":
                for t_idx in range(len(expected_prop)):
                    if n_tests[t_idx] > 0:
                        p = np.clip(expected_prop[t_idx], 0, 1)
                        ci_lower[t_idx] = (
                            overall_hosp[t_idx]
                            * sp.stats.binom.ppf(0.025, n_tests[t_idx], p)
                            / (n_tests[t_idx] * pop_size_agg[t_idx])
                        )
                        ci_upper[t_idx] = (
                            overall_hosp[t_idx]
                            * sp.stats.binom.ppf(0.975, n_tests[t_idx], p)
                            / (n_tests[t_idx] * pop_size_agg[t_idx])
                        )

            agg_factor_map = {"D": 1, "W": 7, "M": 30.44}
            agg_factor = (
                agg_factor_map.get(aggregation[0], 1) if aggregation is not None else 1
            )

            if uncertainty == "confidence":
                ax.fill_between(
                    dates_agg,
                    factor * ci_lower / agg_factor,
                    factor * ci_upper / agg_factor,
                    alpha=0.2,
                    color=color,
                )
            elif uncertainty == "draw":
                ax.plot(
                    dates_agg,
                    factor * drawn_path / agg_factor,
                    label=label,
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )
                mx = np.nanmax(factor * drawn_path / agg_factor)

    return mx


def plot_rsv_exponential_lockdown_median(
    source: FitSource,
    output_path="Figures/RSV_ExponentialODipp25_median_2020-2023.png",
):
    from pathlib import Path

    import matplotlib.dates as mdates

    nag = 7

    chain = _load_source_chain(source)
    median = np.median(chain, axis=0)
    model_params, contact_multiplier = x_to_params(
        jnp.asarray(median),
        source.controls,
        NAG=nag,
        import_multiplier=1e-9,
        coupling_scale=1.0,
        end_date="2023-12-31",
        return_contact=True,
    )
    dates = pd.to_datetime([t_to_date(t) for t in np.asarray(model_params.full_points)])

    figure, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    axis.plot(dates, np.asarray(contact_multiplier), color="black")
    axis.set(
        xlabel="Date",
        ylabel="Contact-rate multiplier",
        xlim=(pd.Timestamp("2020-01-01"), pd.Timestamp("2023-12-31")),
    )
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.spines[["top", "right"]].set_visible(False)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output


def lockdown_incidence_format(
    ax,
    T_LOCKDOWN,
    LOCKDOWN_DURATION,
    mx,
    year_window=5,
    year_skip=1,
    title="Incidence of disease",
):
    # ax.set_xlim(T_LOCKDOWN-year_window*365,T_LOCKDOWN+LOCKDOWN_DURATION+year_window*365)
    # ax.set_ylim(0,mx)
    ax.set_ylabel("Incidence per 10k")
    # ax.fill_between([T_LOCKDOWN,T_LOCKDOWN+LOCKDOWN_DURATION],0,mx,color='gray',alpha=0.2)
    # ax.set_xticks(np.arange(T_LOCKDOWN-year_window*365,T_LOCKDOWN+LOCKDOWN_DURATION+year_window*365+365,365*year_skip),[str(int(x)-year_window-1) for x in np.arange(0,year_window*2+2,year_skip)])
    ax.set_xlabel("Time (years)")
    ax.set_title(title)


def prevalence_plot(
    ax,
    state0,
    params,
    points,
    obs_age=None,
    solution=None,
    label="Observed cases",
    color="#648FFF",
    linewidth=1,
    alpha=1,
    by_age=False,
    AGE_GROUP_NAMES=None,
    deltas=deltas,
    times=None,
    start_t=date_to_t("2015-10-01"),
    end_t=date_to_t("2025-05-01"),
    NAG=7,
):
    if solution is None:
        term = ODETerm(deltas)
        solver = Dopri5()
        saveat = SaveAt(ts=points)
        step_controller = PIDController(rtol=1e-5, atol=1e-5)
        solution = diffeqsolve(
            term,
            solver,
            t0=0,
            t1=int(points[-1]),
            dt0=None,
            stepsize_controller=step_controller,
            saveat=saveat,
            y0=state0.flatten(),
            args=params,
            max_steps=None,
        )
    if times is None:
        times = solution.ts
    values = solution.ys.T
    dates = [t_to_date(t) for t in times]
    start_index = np.argmin(times <= start_t)
    end_index = np.argmin(times <= end_t)
    if end_index <= start_index:
        end_index = len(times)

    if obs_age is None:
        obs_age = np.ones(NAG)

    population_size = calculate_population_size(values, N_S=N_S, NAG=NAG)
    infectious = jnp.sum(
        values[1:].reshape((2 * N_S + 1, NAG, -1))[1 : 2 * N_S : 2], axis=0
    ).T
    if by_age:
        expected_infectious = (
            jax.nn.softplus(infectious[start_index:end_index] * 100) / 100
        )
        expected_prevalence = jnp.divide(
            expected_infectious, population_size[start_index:end_index] * obs_age
        )
        for i_age in range(NAG):
            ax.plot(
                dates[start_index:end_index],
                expected_prevalence[:, i_age],
                label=AGE_GROUP_NAMES[i_age],
                color=hsv_colors[i_age],
                linewidth=linewidth,
                alpha=alpha,
            )
        mx = 1.1 * np.max(np.max(expected_prevalence, axis=1))
    else:
        expected_infectious = (
            jax.nn.softplus(
                (infectious[start_index:end_index] / obs_age).sum(axis=1) * 100
            )
            / 100
        )
        expected_prevalence = jnp.divide(
            expected_infectious, population_size[start_index:end_index].sum(axis=1)
        )
        ax.plot(
            dates[start_index:end_index],
            expected_prevalence,
            label=label,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )
        mx = 1.1 * np.max(expected_prevalence)
    return mx


def lockdown_susceptibility_plot(
    ax,
    state0,
    params,
    period,
    points,
    T_LOCKDOWN,
    solution=None,
    label="Susceptible_population",
    color="#648FFF",
    relative=True,
    proportion=False,
    by_age=False,
    AGE_GROUP_NAMES=None,
    style="-",
    delta=deltas,
    NAG=7,
    NAG_eff=7,
    AGE_GROUPS=None,
    max_month=None,
    linewidth=1,
    alpha=1,
):
    N_S = 3
    if solution is None:
        term = ODETerm(deltas)
        solver = Dopri5()
        saveat = SaveAt(ts=points)
        step_controller = PIDController(rtol=1e-5, atol=1e-5)
        solution = diffeqsolve(
            term,
            solver,
            t0=0,
            t1=int(points[-1]),
            dt0=None,
            stepsize_controller=step_controller,
            saveat=saveat,
            y0=state0.flatten(),
            args=params,
            max_steps=None,
        )
    times = solution.ts
    values = solution.ys.T
    dates = [t_to_date(t) for t in times]
    ## Calculate susceptibility
    sus = susceptibility(solution, params, NAG=NAG)
    if (AGE_GROUPS is not None) and (max_month is not None):
        sus = sum_age_to(sus, max_month, AGE_GROUPS)
    if by_age:
        hsv_colors = colormaps.hsv(-0.02 + np.arange(NAG_eff) / NAG_eff)
        hsv_colors[3] = colormaps.hsv((3 / NAG_eff) + 0.28 / NAG_eff)
        if proportion:
            pop_by_age = calculate_population_size(values, NAG=NAG)
            if (AGE_GROUPS is not None) and (max_month is not None):
                pop_by_age = sum_age_to(pop_by_age, max_month, AGE_GROUPS)
            sus = sus / pop_by_age
        if relative:
            pre_mx_sus = np.max(
                sus[
                    np.argmax(times > T_LOCKDOWN - 5 * 365) : np.argmax(
                        times > T_LOCKDOWN
                    )
                ],
                axis=0,
            )
            sus = sus / pre_mx_sus
        for i in range(NAG_eff):
            ax.plot(
                dates,
                sus[:, i],
                label=AGE_GROUP_NAMES[i],
                color=hsv_colors[i],
                linestyle=style,
                linewidth=linewidth,
                alpha=alpha,
            )
    else:
        total_sus = np.sum(sus, axis=1)
        if relative:
            pre_mx_sus = np.mean(
                total_sus[
                    np.argmax(times > T_LOCKDOWN - 5 * 365) : np.argmax(
                        times > T_LOCKDOWN
                    )
                ]
            )
            rel_sus = total_sus / pre_mx_sus
            ax.plot(
                dates,
                rel_sus,
                label=label,
                color=color,
                linestyle=style,
                linewidth=linewidth,
                alpha=alpha,
            )
        else:
            ax.plot(
                dates,
                total_sus,
                label=label,
                color=color,
                linestyle=style,
                linewidth=linewidth,
                alpha=alpha,
            )


def lockdown_susceptibility_format(
    ax, T_LOCKDOWN, LOCKDOWN_DURATION, ymin=0.875, ymax=1.1, year_window=5
):
    # ax.set_xlim(T_LOCKDOWN-year_window*365,T_LOCKDOWN+LOCKDOWN_DURATION+year_window*365)
    # ax.set_xticks(np.arange(T_LOCKDOWN-year_window*365,T_LOCKDOWN+LOCKDOWN_DURATION+year_window*365,365),[str(int(x)-year_window) for x in np.arange(0,2*year_window+1,1)])
    ax.set_xlabel("Time (years)")
    ax.set_title("Population susceptibility")
    yin, yax = ax.get_ylim()
    ax.set_ylabel("Effective susceptibles")
    if not (ymax is None or ymin is None):
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Relative susceptibility")
    #     ax.fill_between([T_LOCKDOWN,T_LOCKDOWN+LOCKDOWN_DURATION],ymin,ymax,color='gray',alpha=0.2)
    # else:
    #     ax.fill_between([T_LOCKDOWN,T_LOCKDOWN+LOCKDOWN_DURATION],yin,yax,color='gray',alpha=0.2)


##### Fitting plots #####
def mcmc_trajectory_plot(axes, trajectory, param_names):
    for i in range(trajectory.shape[1]):
        axes[i].plot(trajectory[:, i])
        axes[i].set_ylabel(param_names[i])


def mcmc_corner_plot(trajectory, param_names, burn_in):
    fig = corner.corner(
        trajectory[burn_in:, :],
        labels=param_names,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
    )


##### KPSC data plots #####
import numpy as np


def kpsc_positive_test_plot(
    ax,
    pathogen="RSV",
    AGE_GROUPS=None,
    AGE_GROUP_NAMES=None,
    select_age_group=None,
    color=hsv_colors,
    legend=True,
    aggregation=None,
    factor=10000,
    label=None,
    linewidth=1,
    orig=False,
):
    pop_by_age_group_month = pd.read_csv(
        "Data/Processed/KPSC_population_by_age_group_monthly.csv",
        index_col=0,
        parse_dates=["month_start"],
    )
    pop_by_age_group_month = pop_by_age_group_month.reindex(columns=AGE_GROUP_NAMES)
    pop_by_age_group_daily = pop_by_age_group_month.resample("D").ffill()

    if orig:
        pathogen_data = pd.read_csv(
            f"Data/Processed/KPSC_ARI_{pathogen}_cases_age_daily.csv",
            parse_dates=["Date"],
        )
        datename = "Date"
    else:
        pathogen_data = pd.read_csv(
            f"Data/Processed/KPSC_unsalvage_panel_positive_{pathogen}_matched_noncovid_ARI_hospitalizations.csv",
            parse_dates=["Hospitalization date"],
        )
        datename = "Hospitalization date"
    pathogen_data.loc[:, datename] = pd.to_datetime(pathogen_data[datename])
    pathogen_data = pathogen_data.set_index(datename)

    # Calculate daily incidence per population
    daily_pop = pop_by_age_group_daily.reindex(pathogen_data.index).ffill()

    # Set aggregation frequency
    if aggregation is None:
        aggregation = "D"
    agg_freq_map = {"D": "D", "W": "W", "M": "MS"}
    agg_freq = agg_freq_map.get(aggregation[0], "D")

    if AGE_GROUPS is not None:
        # Plot separately by age group
        mx = 0
        if select_age_group is not None:
            age_group = AGE_GROUP_NAMES[select_age_group]
            if label is None:
                label = age_group
            daily_incidence = (pathogen_data[age_group] / daily_pop[age_group]) * factor
            agg_incidence = daily_incidence.resample(agg_freq).sum()
            ax.plot(
                agg_incidence.index,
                agg_incidence.values,
                color=color,
                label=label,
                linewidth=linewidth,
            )
            mx = max(mx, np.max(agg_incidence.values))
        else:
            for i, age_group in enumerate(AGE_GROUP_NAMES):
                if age_group in pathogen_data.columns:
                    daily_incidence = (
                        pathogen_data[age_group] / daily_pop[age_group]
                    ) * factor
                    agg_incidence = daily_incidence.resample(agg_freq).sum()
                    ax.plot(
                        agg_incidence.index,
                        agg_incidence.values,
                        color=color[i],
                        label=age_group,
                        linewidth=linewidth,
                    )
                    mx = max(mx, np.max(agg_incidence.values))
        if legend:
            ax.legend()
        return mx
    else:
        # Plot total across all age groups
        daily_incidence = (
            pathogen_data[AGE_GROUP_NAMES].sum(axis=1)
            / daily_pop[AGE_GROUP_NAMES].sum(axis=1)
        ) * factor
        agg_incidence = daily_incidence.resample(agg_freq).sum()
        if label is None:
            label = "Total"
        ax.plot(agg_incidence.index, agg_incidence.values, color=color, label=label)
        return np.max(agg_incidence.values)


nice_names = {
    "RSV": "RSV",
    "InfluenzaA": "Influenza A",
    "InfluenzaB": "Influenza B",
    "Metapneumovirus": "Metapneumovirus",
    "Adenovirus": "Adenovirus",
    "Parainfluenza3": "Parainfluenza 3",
    "Rhinovirus": "Rhinovirus",
    "Pertussis": "Pertussis",
    "M.pneumoniae": "M. pneumoniae",
    "C.pneumoniae": "C. pneumoniae",
    "SARS-CoV-2": "SARS-CoV-2",
    "Enterovirus": "Enterovirus",
}
short_names = {
    "RSV": "RSV",
    "InfluenzaA": "IAV",
    "InfluenzaB": "IBV",
    "Metapneumovirus": "hMPV",
    "Adenovirus": "AdV",
    "Parainfluenza": "PIV",
    "Parainfluenza3": "PIV3",
    "Rhinovirus": "RhV",
    "Pertussis": "Pertussis",
    "M.pneumoniae": "M. pneumo",
    "C.pneumoniae": "C. pneumo",
    "SARS-CoV-2": "COVID-19",
    "Enterovirus": "EV",
}
from data_processing import calculate_proportion_positive_incidence

# Days after the start of the fitted period between which KPSC data are masked.
KPSC_MASK = (3135, 3288)


def _mask_kpsc_incidence(incidence, mask=KPSC_MASK):
    """Set the masked interval of a KPSC incidence frame to NaN, in place."""
    if mask is not None and len(mask) == 2:
        gap_start = t_to_date(date_to_t("2015-07-04") + mask[0] + 89)
        gap_end = t_to_date(date_to_t("2015-07-04") + mask[1] + 89)
        incidence.loc[
            (incidence.index >= gap_start) & (incidence.index < gap_end), :
        ] = np.nan


def _threshold_suppression_period(total):
    """Threshold-definition suppression period of a KPSC total incidence series."""
    start = pd.to_datetime("2020-01-01")
    threshold = total[total.index < start].max() / 20
    dip_time = total[(total.index > start) & (total < threshold)].index.min()
    dip_idx = total.index.get_loc(dip_time)
    # Use the previous observed time point so this works for daily, weekly, or monthly aggregation.
    last_pre_time = total.index[max(dip_idx - 1, 0)]
    rebound_time = total[
        (total.index > last_pre_time) & (total > threshold)
    ].index.min()
    return threshold, last_pre_time, rebound_time


def kpsc_proportion_positive_incidence_plot(
    ax,
    pathogen="RSV",
    AGE_GROUPS=None,
    AGE_GROUP_NAMES=None,
    select_age_group=None,
    title=None,
    color=hsv_colors,
    linewidth=1,
    legend=True,
    aggregation="D",
    window_size=28,
    weighting_factor=0.5,
    label=None,
    factor=1000000,
    annotations=False,
    definition="50% median",
    pp_only=False,
    hosp=False,
    detrend=False,
    dedup=False,
    dpx=False,
    sac=True,
    mask=KPSC_MASK,
    zorder=3,
    improved_covid_exclusion=False,
):
    from control_parameters import ControlParameters

    if isinstance(pathogen, ControlParameters):
        controls = pathogen
        pathogen = controls.pathogen.full_name
        dedup = controls.deduplicate
        sac = controls.school_age_children
        dpx = controls.exclude_duplicates
        improved_covid_exclusion = controls.improved_covid_exclusion
        if improved_covid_exclusion:
            hosp = True
    NAG = len(AGE_GROUP_NAMES) if AGE_GROUP_NAMES is not None else 7
    incidence = calculate_proportion_positive_incidence(
        pathogen,
        aggregation=aggregation,
        window_size=window_size,
        weighting_factor=weighting_factor,
        sum_age_groups=AGE_GROUPS is None,
        save_counts=False,
        pp_only=pp_only,
        hosp=hosp,
        NAG=NAG,
        detrend=detrend,
        dedup=dedup,
        dpx=dpx,
        sac=sac,
        improved_covid_exclusion=improved_covid_exclusion,
    )
    incidence *= factor

    # mask interval as NA to create a visible gap in the plot
    _mask_kpsc_incidence(incidence, mask)

    if AGE_GROUPS is not None:
        if select_age_group is None:
            color = colormaps.hsv(-0.02 + np.arange(NAG) / NAG)
            color[3] = colormaps.hsv((3 / NAG) + 0.28 / NAG)
            for i in range(len(AGE_GROUP_NAMES)):
                ax.plot(
                    incidence.index,
                    incidence[AGE_GROUP_NAMES[i]],
                    label=AGE_GROUP_NAMES[i],
                    color=color[i],
                    linewidth=linewidth,
                    zorder=zorder,
                )
        else:
            # print(AGE_GROUP_NAMES[select_age_group], "incidence:")
            # print(list(incidence[AGE_GROUP_NAMES[select_age_group]]))
            if label is None:
                label = AGE_GROUP_NAMES[select_age_group]
            ax.plot(
                incidence.index,
                incidence[AGE_GROUP_NAMES[select_age_group]],
                label=label,
                color=color,
                linewidth=linewidth,
                zorder=zorder,
            )
    else:
        if label is None:
            label = nice_names.get(pathogen, pathogen)
        ax.plot(
            incidence.index,
            incidence["Total"],
            color=color,
            label=label,
            linewidth=linewidth,
            zorder=zorder,
        )

    if title is None:
        title = f"{nice_names.get(pathogen, pathogen)} estimated incidence of hospitalizations"
    ax.set_title(title)
    if factor >= 1000000:
        factor_label = f"{factor // 1000000}M"
    elif factor >= 1000:
        factor_label = f"{factor // 1000}k"
    else:
        factor_label = str(factor)
    ax.set_ylabel(f"Estimated incidence of hospitalizations per {factor_label} members")
    if legend:
        if AGE_GROUPS is not None:
            ax.legend(ncol=2, title="Age group")
    if annotations:
        # if aggregation != "D":
        #     incidence = incidence.resample("D").interpolate()
        # # take only first 9*365 values of incidence
        # obs_per_season = calculate_observations_per_season(incidence)
        # print(obs_per_season)
        # peak_times = incidence["Total"].groupby(incidence.index.map(get_season_start)).idxmax()
        # last_peak_time = peak_times[peak_times.index < pd.to_datetime("2020-03-19")].max()
        # # find the rebound season - the first season after 2020-03-19 to read 50% of the total number of observations in the median season before 2020-03-19
        # rebound_season = calculate_rebound_season(obs_per_season, definition=definition)
        # print(rebound_season)
        # if rebound_season is None:
        #     # plot a line at 2020-03-19 and annotate that there was no rebound season by the end of the data, then quit
        #     ax.plot([last_peak_time, pd.to_datetime("2025-05-01")], [incidence.loc[last_peak_time, "Total"], incidence.loc[last_peak_time, "Total"]], color="black", linestyle="--")
        #     time_diff = pd.to_datetime("2025-05-01") - last_peak_time
        #     ax.annotate(f"{time_diff.days}+ days", xy=(last_peak_time + time_diff/2, incidence.loc[last_peak_time, "Total"]), xytext=(0,2), textcoords='offset points', ha='center', va="bottom", color="black",
        #             path_effects=[pe.Stroke(linewidth=1, foreground='white'), pe.Normal()])
        #     return
        # rebound_peak_time = peak_times.iloc[rebound_season]
        # print(rebound_peak_time)
        threshold, last_pre_time, rebound_time = _threshold_suppression_period(
            incidence["Total"]
        )
        time_diff = rebound_time - last_pre_time
        if aggregation[0] == "D":
            time_amount = int(time_diff.days)
            time_label = f"{time_diff.days} days"
        elif aggregation[0] == "W":
            time_amount = int(np.floor(time_diff.days / 7))
            time_label = f"{time_amount} weeks"
        else:
            time_amount = int(np.floor(time_diff.days / 30.44))
            time_label = f"{time_amount} months"
        if color == "black" or color == "k":
            annotatecolor = "red"
        else:
            annotatecolor = "black"
        ax.plot(
            [last_pre_time, rebound_time], [threshold, threshold], color=annotatecolor
        )
        if annotations == "simple":
            ax.annotate(
                time_amount,
                xy=(last_pre_time + time_diff / 2, threshold),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=annotatecolor,
            )
        else:
            ax.annotate(
                time_label,
                xy=(last_pre_time + time_diff / 2, threshold),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=annotatecolor,
                path_effects=[pe.Stroke(linewidth=1, foreground="white"), pe.Normal()],
            )
        # return the beginning and end of the suppression period
        return last_pre_time, rebound_time
        # # annotate the relative size of the rebound season compared to the median pre-covid season
        # rebound_size = obs_per_season[5:].max()
        # size_rebound = obs_per_season[5:].argmax() + 5
        # size_rebound_time = peak_times.iloc[size_rebound]
        # ax.annotate(f"{rebound_size/repr_pre_covid_obs:.0%}", xy=(size_rebound_time, incidence.loc[size_rebound_time, "Total"]), xytext=(0,0), textcoords='offset points', ha='left', va='top', color="black",
        #             path_effects=[pe.Stroke(linewidth=1, foreground='white'), pe.Normal()])
    return np.max(incidence)


def get_season_start(date):
    # two weeks buffer because of strange behaviour in rebound
    if isinstance(date, pd.Timestamp):
        if date >= pd.to_datetime(f"{date.year}-09-17"):
            return pd.to_datetime(f"{date.year}-09-17")
        else:
            return pd.to_datetime(f"{date.year - 1}-09-17")


def get_season_start_jax(date):
    threshold = (date // 365) * 365 + 259
    return threshold + jnp.where(date >= threshold, 0, -365)


def calculate_observations_per_season(incidence, age_groups=False, aggregation="D"):
    if aggregation != "D":
        # resample to daily and interpolate
        scale = 1 if aggregation == "D" else (7 if aggregation == "W" else 30.44)
        incidence = incidence.resample("D").interpolate() / scale
    # pad with two weeks's worth of zeros at the start
    incidence = pd.concat(
        [
            pd.DataFrame(
                0,
                index=pd.date_range(
                    end=incidence.index[0] - pd.Timedelta(days=1), periods=14, freq="D"
                ),
                columns=incidence.columns,
            ),
            incidence,
        ]
    )
    if age_groups:
        obs_per_season = incidence.values[: 9 * 365].reshape((9, 365, -1)).sum(axis=1)
        # include last incomplete season (2024/25) up to 2025-05-01
        last_season_start = pd.to_datetime("2024-09-17")
        last_season_data = incidence[last_season_start:].values.sum(axis=0)
        obs_per_season = np.vstack([obs_per_season, last_season_data])
    else:
        obs_per_season = (
            incidence.values[: 9 * 365].reshape((9, 365, -1)).sum(axis=1).sum(axis=1)
        )
        # include last incomplete season (2024/25) up to 2025-05-01
        last_season_start = pd.to_datetime("2024-09-17")
        last_season_data = incidence[last_season_start:].values.sum()
        obs_per_season = np.append(obs_per_season, last_season_data)
    return obs_per_season


def calculate_observations_per_season_jax(
    incidence, age_groups=False, pad_days=14, n_full_seasons=9, season_len=365, NAG=7
):
    """
    JAX-compatible version for traced arrays.
    Expects daily incidence starting at 2015-10-01 (or equivalent offset).
    Uses fixed-size seasonal blocks and appends one final incomplete season.
    """
    x = jnp.asarray(incidence)

    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim != 2:
        raise ValueError("incidence must have shape (time,) or (time, n_age_groups).")

    pad = jnp.zeros((pad_days, NAG), dtype=x.dtype)
    x = jnp.concatenate([pad, x], axis=0)

    full_days = n_full_seasons * season_len
    full = (
        x[:full_days].reshape(n_full_seasons, season_len, NAG).sum(axis=1)
    )  # (n_full_seasons, n_age)
    last = x[full_days:].sum(axis=0, keepdims=True)  # (1, n_age)
    out = jnp.concatenate([full, last], axis=0)  # (n_full_seasons+1, n_age)

    if age_groups:
        return out
    return out.sum(axis=1)


def calculate_rebound_season(obs_per_season, definition="40% median"):
    if isinstance(definition, str):
        definition = definition.strip().lower()

    if (
        isinstance(definition, str)
        and definition.endswith("median")
        and "%" in definition
    ):
        pct_str = definition.split("%", 1)[0].strip()
        try:
            pct = float(pct_str) / 100.0
        except ValueError as exc:
            raise ValueError(
                f"Invalid definition '{definition}'. Use format like '40% median'."
            ) from exc
        repr_pre_covid_obs = np.median(obs_per_season[:5]) * pct
    elif definition == "third median":
        repr_pre_covid_obs = np.median(obs_per_season[:5]) * (1 / 3)
    elif definition == "min":
        repr_pre_covid_obs = np.min(obs_per_season[:5])
    elif definition == "second min":
        repr_pre_covid_obs = np.partition(obs_per_season[:5], 1)[1]
    elif definition == "mean minus std":
        repr_pre_covid_obs = np.mean(obs_per_season[:5]) - np.std(obs_per_season[:5])
    rebound_season = np.where(obs_per_season[5:] >= repr_pre_covid_obs)[0]
    if len(rebound_season) == 0:
        return None
    rebound_season = rebound_season[0] + 5
    return rebound_season


def age_group_incidence_plot(
    ax,
    pathogen,
    color="k",
    season=0,
    AGE_GROUPS=None,
    AGE_GROUP_NAMES=None,
    factor=100000,
    label=None,
    NAG=7,
    sac=True,
):
    incidence = calculate_proportion_positive_incidence(
        pathogen,
        aggregation="D",
        window_size=1,
        weighting_factor=0,
        sum_age_groups=False,
        save_counts=False,
        hosp=True,
        dedup=False,
        dpx=True,
        sac=sac,
        NAG=NAG,
    )
    incidence = incidence[AGE_GROUP_NAMES]
    pop_by_age_group_month = pd.read_csv(
        "Data/Processed/KPSC_population_by_age_group_monthly"
        + ["", "_split"][NAG == 8]
        + ["", "_sac"][sac]
        + ".csv",
        index_col=0,
        parse_dates=["month_start"],
    )
    pop_by_age_group_day = pop_by_age_group_month.resample("D").ffill()[
        : incidence.shape[0]
    ]
    pop_by_age_group_year = pop_by_age_group_month.resample("YE").ffill()[:10]
    incidence = incidence.multiply(pop_by_age_group_day[AGE_GROUP_NAMES].values, axis=0)

    # are any incidence values nan?
    incidence = incidence.fillna(0)
    # take only first 9*365 values of incidence
    obs_per_season = calculate_observations_per_season(incidence, age_groups=True)
    if season == "pre_median":
        season_obs = obs_per_season.sum(axis=1)[:5]
        # index of median season
        season_idx = np.argsort(season_obs)[2]
    elif season == "rebound":
        season_idx = calculate_rebound_season(obs_per_season.sum(axis=1))
        if season_idx is None:
            return
    else:
        season_idx = season
    obs_per_season = (
        obs_per_season / pop_by_age_group_year[AGE_GROUP_NAMES].values * factor
    )
    # plot simple line of incidence in each age group in the season_idx season
    ax.bar(np.arange(NAG), obs_per_season[season_idx, :], color=color, label=label)
    # label with age group names
    ax.set_xticks(np.arange(NAG))
    ax.set_xticklabels(AGE_GROUP_NAMES, fontsize=6)


## plot cumulative cases in each age group in each season
def season_sizes(cases):
    seasons = [pd.to_datetime("20" + str(x) + "-10-01") for x in range(15, 26)]
    season_cumulative = np.zeros((len(seasons) - 1, 7))
    for seas in range(len(seasons) - 1):
        season_cumulative[seas, :] = cases[
            (cases.index > seasons[seas]) & (cases.index < seasons[seas + 1])
        ].sum(axis=0)
    return pd.DataFrame(season_cumulative)


def season_plot(ax, pathogen, incidence=True, relative=False, filter=True, NAG=7):
    proportional_incidence = calculate_proportion_positive_incidence(
        pathogen,
        aggregation="YS-OCT",
        window_size=1,
        weighting_factor=0,
        sum_age_groups=False,
        save_counts=False,
        pp_only=False,
        hosp=True,
        NAG=NAG,
        detrend=False,
        dedup=False,
        dpx=True,
        sac=True,
    )
    pop_by_age_group_month = pd.read_csv(
        "Data/Processed/KPSC_population_by_age_group_monthly_sac.csv",
        index_col=0,
        parse_dates=["month_start"],
    )
    pop_size = pop_by_age_group_month.resample("YS-OCT").ffill()[
        : proportional_incidence.shape[0]
    ]
    pop_size.index = pd.to_datetime(pop_size.index)
    cases = proportional_incidence.multiply(pop_size.values, axis=0)
    if relative and not incidence:
        season_relative = cases.div(cases.sum(axis=1), axis=0)
    if relative and incidence:
        incidence_data = pd.read_csv(
            "Data/Processed/KPSC_ARI_" + pathogen + "_incidence_age_daily.csv",
            index_col=0,
        )
        incidence_data.index = pd.to_datetime(incidence_data.index)
        season_incidence = season_sizes(incidence_data)
        season_relative = season_incidence.div(season_incidence.sum(axis=1), axis=0)
    if incidence or relative:
        filtered_mask = np.ones(cases.shape[0], dtype=bool)
        for i in range(cases.shape[0]):
            if filter and np.sum(cases.iloc[i, :]) <= np.max(
                np.sum(cases.iloc[:5, :].values, axis=1) * 0.1
            ):
                season_relative.iloc[i, :] = 0
                filtered_mask[i] = False
        season_relative.plot(
            ax=ax, kind="bar", stacked=True, color=hsv_colors, legend=False, width=1.0
        )
        # plot grey hash bar for filtered seasons
        for i in range(cases.shape[0]):
            if not filtered_mask[i]:
                ax.bar(i, 1, color="grey", alpha=0.5, width=1.0)
    else:
        cases.plot(
            ax=ax, kind="bar", stacked=True, color=hsv_colors, legend=False, width=1.0
        )
    ax.set_xlabel("")
    ax.set_yticks([])
    ax.set_xlim(-0.5, cases.shape[0] - 0.5)
    ax.set_ylim(0, 1)


def plot_relative_age_incidence(
    ax, pathogen, group_names=None, aggregation="YS-OCT", NAG=7
):
    proportional_incidence, lower_ci, upper_ci = (
        calculate_proportion_positive_incidence(
            pathogen,
            aggregation=aggregation,
            window_size=1,
            weighting_factor=0,
            sum_age_groups=False,
            save_counts=False,
            pp_only=False,
            hosp=True,
            NAG=NAG,
            detrend=False,
            dedup=False,
            dpx=True,
            sac=True,
            return_ci=True,
            cum_sum=False,
        )
    )
    pop_by_age_group_month = pd.read_csv(
        "Data/Processed/KPSC_population_by_age_group_monthly_sac.csv",
        index_col=0,
        parse_dates=["month_start"],
    )
    pop_size = pop_by_age_group_month.resample(aggregation).ffill()[
        : proportional_incidence.shape[0]
    ]
    pop_size.index = pd.to_datetime(pop_size.index)
    incidence = proportional_incidence.multiply(pop_size.values, axis=0)
    lower_ci = lower_ci.multiply(pop_size.values, axis=0)
    upper_ci = upper_ci.multiply(pop_size.values, axis=0)
    if "<1y" in group_names or "<5y" in group_names:
        cum_proportional_incidence, cum_lower_ci, cum_upper_ci = (
            calculate_proportion_positive_incidence(
                pathogen,
                aggregation=aggregation,
                window_size=1,
                weighting_factor=0,
                sum_age_groups=False,
                save_counts=False,
                pp_only=False,
                hosp=True,
                NAG=NAG,
                detrend=False,
                dedup=False,
                dpx=True,
                sac=True,
                return_ci=True,
                cum_sum=True,
            )
        )
        cum_pop_size = pop_size.cumsum(axis=1)
        cum_incidence = cum_proportional_incidence.multiply(cum_pop_size.values, axis=0)
        cum_lower_ci = cum_lower_ci.multiply(cum_pop_size.values, axis=0)
        cum_upper_ci = cum_upper_ci.multiply(cum_pop_size.values, axis=0)
    age_incidence = {}
    for group in group_names:
        if group in incidence.columns:
            age_incidence[group] = incidence[group] / incidence.sum(axis=1)
            lower_ci[group] = lower_ci[group] / incidence.sum(axis=1)
            upper_ci[group] = upper_ci[group] / incidence.sum(axis=1)
        elif group == "<1y":
            age_incidence[group] = cum_incidence["3-11m"] / incidence.sum(axis=1)
            lower_ci[group] = cum_lower_ci["3-11m"] / incidence.sum(axis=1)
            upper_ci[group] = cum_upper_ci["3-11m"] / incidence.sum(axis=1)
        elif group == "<5y":
            age_incidence[group] = cum_incidence["1-4y"] / incidence.sum(axis=1)
            lower_ci[group] = cum_lower_ci["1-4y"] / incidence.sum(axis=1)
            upper_ci[group] = cum_upper_ci["1-4y"] / incidence.sum(axis=1)
    age_incidence = pd.DataFrame(age_incidence)
    # set to NA for 2020/21
    if "Parainfluenza" not in pathogen:
        age_incidence.loc[
            (age_incidence.index >= pd.to_datetime("2020-10-01"))
            & (age_incidence.index < pd.to_datetime("2021-10-01")),
            :,
        ] = np.nan
        if "Influenza" in pathogen:
            age_incidence.loc[
                (age_incidence.index >= pd.to_datetime("2020-10-01"))
                & (age_incidence.index < pd.to_datetime("2022-10-01")),
                :,
            ] = np.nan
            if "B" in pathogen:
                age_incidence.loc[
                    (age_incidence.index >= pd.to_datetime("2018-10-01"))
                    & (age_incidence.index < pd.to_datetime("2019-10-01")),
                    :,
                ] = np.nan
                age_incidence.loc[
                    (age_incidence.index >= pd.to_datetime("2022-10-01"))
                    & (age_incidence.index < pd.to_datetime("2025-10-01")),
                    :,
                ] = np.nan
    else:
        age_incidence.loc[
            (age_incidence.index >= pd.to_datetime("2019-10-01"))
            & (age_incidence.index < pd.to_datetime("2021-10-01")),
            :,
        ] = np.nan
    # set to NA when incidence is zero for that age group
    for group in group_names:
        age_incidence.loc[age_incidence[group] == 0, group] = np.nan
    colors = ["silver", "k"]
    days_in_agg = {"YS-OCT": 365, "MS": 30.44, "W": 7, "D": 1}[aggregation]
    offset = (1 / 5) * len(group_names)
    for i, group in enumerate(group_names):
        x_offset = (i - len(group_names) / 2 + 0.5) * offset * days_in_agg
        ax.scatter(
            age_incidence.index + pd.Timedelta(days=x_offset),
            age_incidence[group],
            color=colors[i],
            label=group,
            marker="s",
            s=3,
        )
        for idx in age_incidence.index:
            if not np.isnan(age_incidence.loc[idx, group]):
                ax.plot(
                    [
                        idx + pd.Timedelta(days=x_offset),
                        idx + pd.Timedelta(days=x_offset),
                    ],
                    [lower_ci.loc[idx, group], upper_ci.loc[idx, group]],
                    color=colors[i],
                    linewidth=0.7,
                )
    # ax x ticks as years
    print(
        pd.date_range(
            start=age_incidence.index.min(),
            end=age_incidence.index.max(),
            freq="YS-OCT",
        )
    )
    ax.set_xticks(
        pd.date_range(
            start=age_incidence.index.min(),
            end=age_incidence.index.max(),
            freq="YS-OCT",
        )
    )
    ax.set_xticklabels(
        [
            str(x.year)
            for x in pd.date_range(
                start=age_incidence.index.min(),
                end=age_incidence.index.max(),
                freq="YS-OCT",
            )
        ]
    )
    return cum_incidence


def calculate_infection_matrices_from_solution(
    solution, params, NAG=7, hospitalizations=False, start_idx=0, end_idx=None
):
    """Average transmission over the selected time indices (all times by default)."""
    # find total observed infections each season in each age group
    values = solution.ys.T
    shaped_values = values[1:, :].reshape((1 + 2 * N_S, NAG, -1))
    infectious = shaped_values[1 : 2 * N_S : 2, :, :]
    susceptible = shaped_values[0 : 2 * N_S : 2, :, :]
    all_infectious = (params.i_rel[:, :, None] * infectious).sum(axis=0)
    population_size = calculate_population_size(values, NAG=NAG)
    foi_matrix = (
        params.beta
        * params.contact_matrix[:, :, None]
        * all_infectious[None, :, :]
        / jnp.sum(population_size, axis=1)[None, None, :]
    )
    infections_matrix = (
        params.s_rel[:, None, None, None]
        * foi_matrix[None, :, :, :]
        * susceptible[:, :, None, :]
    )
    hospital_infections_matrix = (
        infections_matrix
        * params.p_obs[:, None, None, None]
        * params.obs_age[None, :, None, None]
    )
    age_hospital_matrix = hospital_infections_matrix.sum(axis=0)[
        ..., start_idx:end_idx
    ].mean(axis=-1)
    age_infections_matrix = infections_matrix.sum(axis=0)[..., start_idx:end_idx].mean(
        axis=-1
    )
    return jnp.stack([age_infections_matrix, age_hospital_matrix], axis=-1)


def get_infection_matrix(
    source: FitSource,
    NAG,
    census_age_pop,
    samples=None,
    hospitalizations=False,
    prefix="",
    *,
    start_date=None,
    end_date=None,
):
    """Get transmission matrices, optionally averaged over [start_date, end_date)."""
    from likelihood import run_simulation

    PERIOD = pd.date_range(
        start=pd.to_datetime("2015-10-01"), end=pd.to_datetime("2025-10-01"), freq="D"
    )
    POINTS = np.array(date_to_t(PERIOD))
    start = PERIOD[0] if start_date is None else pd.Timestamp(start_date)
    end = (
        PERIOD[-1] + pd.Timedelta(days=1)
        if end_date is None
        else pd.Timestamp(end_date)
    )
    if not PERIOD[0] <= start < end <= PERIOD[-1] + pd.Timedelta(days=1):
        raise ValueError("Transmission dates must be within 2015-10-01 to 2025-10-02.")
    start_idx, end_idx = PERIOD.searchsorted([start, end])
    ## Initial conditions
    STATE0 = jnp.zeros((2 * N_S + 1, NAG))
    STATE0 = STATE0.at[0, :].set(census_age_pop - 1)
    STATE0 = STATE0.at[1, :].set(1)
    # # flatten initial state and add maternal immunity compartment
    STATE0 = STATE0.flatten()
    STATE0 = jnp.concatenate((jnp.array([0]), STATE0))

    if samples is None:
        _, x, _ = load_optimization_results(prefix, source.controls, source.seed)
        params = x_to_params(x, source.controls, NAG=NAG)
        solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
        if solution.result != RESULTS.successful:
            raise RuntimeError(
                f"Simulation failed for {source.controls.pathogen.full_name}."
            )
        age_matrices = calculate_infection_matrices_from_solution(
            solution,
            params,
            NAG=NAG,
            hospitalizations=hospitalizations,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        return age_matrices[..., 0], age_matrices[..., 1]
    else:
        chain = _load_source_chain(source, prefix=prefix)
        random_indices = np.random.choice(chain.shape[0], size=samples, replace=False)
        random_samples = chain[random_indices, :]

        def get_matrix(x):
            params = x_to_params(x, source.controls, NAG=NAG)
            solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
            matrices = calculate_infection_matrices_from_solution(
                solution,
                params,
                NAG=NAG,
                hospitalizations=hospitalizations,
                start_idx=start_idx,
                end_idx=end_idx,
            )
            return matrices, solution.result == RESULTS.successful

        age_matrices, successful = jax.vmap(get_matrix)(random_samples)
        if not np.all(successful):
            raise RuntimeError(
                f"Simulation failed for {source.controls.pathogen.full_name}."
            )
        return age_matrices[..., 0], age_matrices[..., 1]


def plot_infection_matrix(
    ax,
    source: FitSource | None = None,
    NAG=None,
    age_group_names=None,
    census_age_pop=None,
    hospitalizations=False,
    prefix="",
    matrix=None,
):
    if matrix is None:
        if source is None:
            raise ValueError("source is required when matrix is not provided")
        age_infections_matrix, _ = get_infection_matrix(
            source,
            NAG,
            census_age_pop,
            hospitalizations=hospitalizations,
            prefix=prefix,
        )
        normalized_age_infections_matrix = (
            age_infections_matrix / census_age_pop[:, None]
        )
    else:
        normalized_age_infections_matrix = matrix
    # imshow of age_infections_matrix with age group names as x and y ticks
    print(
        np.min(normalized_age_infections_matrix),
        np.max(normalized_age_infections_matrix),
    )
    im = ax.imshow(normalized_age_infections_matrix, cmap="viridis")
    ax.set_xticks(np.arange(NAG))
    ax.set_xticklabels(age_group_names, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(np.arange(NAG))
    ax.set_yticklabels(age_group_names, fontsize=6)
    ax.invert_yaxis()
    return im


def plot_same_age_infection(
    ax, matrices, age_group_idx, pathogens, colors, census_age_pop=None
):
    values = []
    credible_intervals = []

    for i, matrix in enumerate(matrices):
        # Handle both single matrix and multiple matrices per pathogen
        if matrix.ndim == 2:
            matrix_list = [matrix]
        else:
            matrix_list = matrix

        pathogen_values = jnp.array(
            [
                m[age_group_idx, age_group_idx] / m[age_group_idx, :].sum()
                for m in matrix_list
            ]
        )
        if census_age_pop is not None:
            pathogen_values *= census_age_pop.sum() / census_age_pop[age_group_idx]

        median_val = jnp.median(pathogen_values)
        ci_lower = jnp.percentile(pathogen_values, 2.5)
        ci_upper = jnp.percentile(pathogen_values, 97.5)

        values.append(median_val)
        credible_intervals.append((ci_lower, ci_upper))

    # if credible intervals overlap, add -0.1 to one of them and +0.1 to the other to separate them visually
    separation = jnp.zeros(len(matrices))
    needs_separation = jnp.zeros(len(matrices), dtype=bool)
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            ci_i_lower, ci_i_upper = credible_intervals[i]
            ci_j_lower, ci_j_upper = credible_intervals[j]
            # Check if credible intervals overlap or if values are within 10% of each other
            intervals_overlap = not (ci_i_upper < ci_j_lower or ci_j_upper < ci_i_lower)
            values_close = (
                jnp.abs(values[i] - values[j]) / jnp.maximum(values[i], values[j])
                < 0.12
            )
            if intervals_overlap or values_close:
                needs_separation = needs_separation.at[i].set(True)
                needs_separation = needs_separation.at[j].set(True)
                separation = separation.at[i].set(separation[i] - 0.15)
                separation = separation.at[j].set(separation[j] + 0.15)
    separation = jnp.clip(separation, -0.35, 0.35)

    # If all pathogens need separation, plot them in order: -0.3, -0.2, -0.1, 0, 0.1, 0.2
    if jnp.all(needs_separation):
        positions = jnp.array([-0.3, -0.18, -0.06, 0.06, 0.18, 0.3])
        separation = positions[: len(matrices)]
    for i in range(len(matrices)):
        print(values[3])
        ci_lower, ci_upper = credible_intervals[i]
        ax.scatter(
            separation[i],
            values[i],
            label=pathogens[i],
            color=colors[i],
            marker="o",
            s=4,
        )
        ax.plot(
            [separation[i], separation[i]],
            [ci_lower, ci_upper],
            color=colors[i],
            linewidth=1,
        )

    ax.set_xlim(-0.5, 0.5)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)


def plot_infections_versus(
    ax, matrices, age_group_indices, pathogens, colors, census_age_pop
):
    for i, matrix in enumerate(matrices):
        # Handle both single matrix and multiple matrices per pathogen
        if matrix.ndim == 2:
            matrix_list = [matrix]
        else:
            matrix_list = matrix

        x_values = []
        y_values = []
        for m in matrix_list:
            x_value = (
                m[:, age_group_indices[0]].sum()
                / census_age_pop[age_group_indices[0]].sum()
            )
            y_value = (
                m[:, age_group_indices[1]].sum()
                / census_age_pop[age_group_indices[1]].sum()
            )
            x_values.append(x_value)
            y_values.append(y_value)

        x_median = jnp.median(jnp.array(x_values))
        y_median = jnp.median(jnp.array(y_values))
        x_ci_lower = jnp.percentile(jnp.array(x_values), 2.5)
        x_ci_upper = jnp.percentile(jnp.array(x_values), 97.5)
        y_ci_lower = jnp.percentile(jnp.array(y_values), 2.5)
        y_ci_upper = jnp.percentile(jnp.array(y_values), 97.5)

        # ax.scatter(x_median, y_median, label=pathogens[i], color=colors[i], marker="o")
        ax.plot(
            [x_ci_lower, x_ci_upper], [y_median, y_median], color=colors[i], linewidth=2
        )
        ax.plot(
            [x_median, x_median], [y_ci_lower, y_ci_upper], color=colors[i], linewidth=2
        )
    # find minimum of x and y limits and set equal, find maximum of x and y limits and set equal
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    min_limit = min(x_min, y_min)
    max_limit = max(x_max, y_max)
    ax.set_xlim(min_limit, max_limit)
    ax.set_ylim(min_limit, max_limit)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def get_age_susceptibility_over_time(
    sources: FitSourceSet, points, state0, NAG, n_samples=400
):
    POINTS, STATE0 = points, state0
    age_sus = np.zeros((len(sources), NAG, 3, n_samples))

    for i, source in enumerate(sources):
        pathogen = source.controls.pathogen.full_name
        print(pathogen)
        chain = _load_source_chain(source, prefix="")
        sampled_indices = np.random.choice(len(chain), n_samples, replace=False)
        sampled_xs = chain[sampled_indices, :]
        from likelihood import run_simulation

        def get_sus(x):
            params = x_to_params(x, source.controls, NAG=NAG)
            solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
            values = solution.ys.T[1:].reshape((2 * N_S + 1, NAG, -1))
            age_pop = jnp.sum(values[: 2 * N_S], axis=0)
            age_pop = age_pop.at[0, :].set(age_pop[0, :] + solution.ys.T[0, :])
            sus = susceptibility(solution, params=params) / age_pop.T
            # pre_sus = sus[(POINTS >= date_to_t('2015-10-01')) & (POINTS < date_to_t('2019-10-01'))].mean(axis=0)
            # mid_sus = sus[(POINTS >= date_to_t('2020-10-01')) & (POINTS < date_to_t('2021-10-01'))].mean(axis=0)
            # post_sus = sus[(POINTS >= date_to_t('2024-05-01')) & (POINTS < date_to_t('2025-05-01'))].mean(axis=0)
            pre_sus = sus[(POINTS == date_to_t("2017-07-01"))]
            mid_sus = sus[(POINTS == date_to_t("2021-07-01"))]
            post_sus = sus[(POINTS == date_to_t("2024-07-01"))]
            return jnp.stack([pre_sus, mid_sus, post_sus], axis=0)

        mapped_sus = jax.jit(jax.vmap(get_sus))
        suses = mapped_sus(sampled_xs)

        for j in range(n_samples):
            age_sus[i, :, 0, j] = suses[j, 0]
            age_sus[i, :, 1, j] = suses[j, 1]
            age_sus[i, :, 2, j] = suses[j, 2]

    # pre_median, pre_lower, pre_upper = np.percentile(age_sus[:, :, 0, :], [50, 2.5, 97.5], axis=-1)
    # mid_median, mid_lower, mid_upper = np.percentile(age_sus[:, :, 1, :], [50, 2.5, 97.5], axis=-1)
    # post_median, post_lower, post_upper = np.percentile(age_sus[:, :, 2, :], [50, 2.5, 97.5], axis=-1)
    medians_and_cis = np.percentile(age_sus, [50, 2.5, 97.5], axis=-1)
    return medians_and_cis


def plot_age_susceptibilty(ax, medians_and_cis, AGE_GROUP_NAMES):
    pre_median, pre_lower, pre_upper = medians_and_cis[:, :, 0]
    mid_median, mid_lower, mid_upper = medians_and_cis[:, :, 1]
    post_median, post_lower, post_upper = medians_and_cis[:, :, 2]
    offset = 0.2
    ax.scatter(
        np.arange(len(AGE_GROUP_NAMES)) - offset,
        pre_median,
        color="k",
        label="2017-07-01",
        marker="s",
        s=3,
    )
    ax.scatter(
        np.arange(len(AGE_GROUP_NAMES)),
        mid_median,
        color="hotpink",
        label="2021-07-01",
        marker="s",
        s=3,
    )
    ax.scatter(
        np.arange(len(AGE_GROUP_NAMES)) + offset,
        post_median,
        color="silver",
        label="2024-07-01",
        marker="s",
        s=3,
    )
    for ag in range(len(AGE_GROUP_NAMES)):
        ax.plot(
            [ag - offset, ag - offset],
            [pre_lower[ag], pre_upper[ag]],
            color="k",
            linewidth=0.7,
        )
        ax.plot(
            [ag, ag], [mid_lower[ag], mid_upper[ag]], color="hotpink", linewidth=0.7
        )
        ax.plot(
            [ag + offset, ag + offset],
            [post_lower[ag], post_upper[ag]],
            color="silver",
            linewidth=0.7,
        )
    ax.set_xticks(np.arange(len(AGE_GROUP_NAMES)))
    ax.set_xticklabels(AGE_GROUP_NAMES, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.3)
    ax.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.3)
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", labelsize=6)


import matplotlib.transforms as mtransforms


def add_panel_label(ax, text, fig, x_fig=0.01, y_ax=1.1):
    """Adds a panel label aligned in Figure X-coords and Axis Y-coords."""
    trans = mtransforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    ax.text(
        x_fig,
        y_ax,
        text,
        transform=trans,
        fontsize=16,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def plot_age_figure(
    fig,
    sources: FitSourceSet,
    colors,
    NAG,
    CENSUS_AGE_POP,
    AGE_GROUP_NAMES,
    points,
    state0,
    logD=False,
    age_adjusted=False,
    samples=100,
    prefix="",
    save_data=False,
    load_data=False,
):
    sources.validate_distinct_pathogens()
    pathogens = [source.controls.pathogen.full_name for source in sources]
    gs_main = fig.add_gridspec(3, 1, height_ratios=[2.3, 1.75, 1.0], hspace=0.05)
    # 1. Add a 4-column container: [Left Spacer, Heatmap Grid, Colorbar Column, Right Spacer]
    gs_top_container = gs_main[0].subgridspec(
        1, 4, width_ratios=[0.01, 0.9, 0.02, 0.01], wspace=0.12
    )
    # 2. Heatmaps grid in column 1, Colorbar axis in column 2
    gs_top = gs_top_container[0, 1].subgridspec(2, 3, wspace=0.08, hspace=0.01)
    cax = fig.add_subplot(gs_top_container[0, 2])
    # 3. Section B spans the full figure width independently
    gs_mid = gs_main[1].subgridspec(2, 3, wspace=0.1, hspace=0.01)
    gs_bottom = gs_main[2].subgridspec(1, 8)
    import numpy as np

    ax_top = np.empty((2, 3), dtype=object)
    ax_mid = np.empty((2, 3), dtype=object)
    ax_mid[0, 0] = fig.add_subplot(gs_mid[0, 0])
    for r in range(2):
        for c in range(3):
            if r != 0:
                ax_top[r, c] = fig.add_subplot(gs_top[r, c], sharex=ax_top[0, c])
            else:
                ax_top[r, c] = fig.add_subplot(gs_top[r, c])
            ax_top[r, c].label_outer()
            if not (r == 0 and c == 0):
                ax_mid[r, c] = fig.add_subplot(
                    gs_mid[r, c], sharex=ax_mid[0, 0], sharey=ax_mid[0, 0]
                )
            ax_mid[r, c].label_outer()
    ax_bottom = np.empty((1, 8), dtype=object)
    for c in range(8):
        ax_bottom[0, c] = fig.add_subplot(gs_bottom[c])
    if not load_data:
        matrices = {}
        hosp_matrices = {}
        sampled_matrices = {}
        sampled_hosp_matrices = {}
        for source, pathogen in zip(sources, pathogens):
            matrices[pathogen], hosp_matrices[pathogen] = get_infection_matrix(
                source,
                NAG,
                CENSUS_AGE_POP,
                hospitalizations=False,
                prefix="emcee_",
            )
            sampled_matrices[pathogen], sampled_hosp_matrices[pathogen] = (
                get_infection_matrix(
                    source,
                    NAG,
                    CENSUS_AGE_POP,
                    hospitalizations=False,
                    samples=samples,
                    prefix=prefix,
                )
            )
        if save_data:
            np.savez_compressed(
                "age_figure_data.npz",
                matrices=matrices,
                hosp_matrices=hosp_matrices,
                sampled_matrices=sampled_matrices,
                sampled_hosp_matrices=sampled_hosp_matrices,
            )
    else:
        data = np.load("age_figure_data.npz", allow_pickle=True)
        matrices = data["matrices"].item()
        sampled_matrices = data["sampled_matrices"].item()
    full_medians_and_cis = get_age_susceptibility_over_time(
        sources, points, state0, NAG, n_samples=samples
    )
    for pi, pathogen in enumerate(pathogens):
        normalized_age_infections_matrix = matrices[pathogen] / CENSUS_AGE_POP[:, None]
        plot_infection_matrix(
            ax_top[pi // 3, pi % 3],
            age_group_names=AGE_GROUP_NAMES,
            NAG=NAG,
            matrix=normalized_age_infections_matrix,
        )
        ax_top[pi // 3, pi % 3].set_title(nice_names.get(pathogen, pathogen))
        ax_top[1, 1].set_xlabel("Transmitting age group", fontsize=9)
        plot_age_susceptibilty(
            ax_mid[pi // 3, pi % 3], full_medians_and_cis[:, pi], AGE_GROUP_NAMES
        )
        ax_mid[pi // 3, pi % 3].set_title(nice_names.get(pathogen, pathogen))
    ax_mid[0, 0].set_ylim([-0.1, 1.1])
    ax_mid[0, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    legend = ax_mid[0, -1].legend(
        fontsize=6,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1)
    legend.get_frame().set_linewidth(0.5)
    legend.get_frame().set_boxstyle("square,pad=0")

    # Create a standalone mappable with Viridis scaled from 0 to 1
    norm = mcolors.Normalize(vmin=0, vmax=1)
    sm = colormaps.ScalarMappable(cmap="viridis", norm=norm)

    # Draw colorbar in cax
    cbar = fig.colorbar(sm, cax=cax)

    # Customization
    cbar.set_label("Population-weighted transmission", fontsize=9, labelpad=8)
    cbar.ax.tick_params(labelsize=8)

    for age_group_idx in range(NAG):
        if age_adjusted:
            pop_arg = CENSUS_AGE_POP
        else:
            pop_arg = None
        plot_same_age_infection(
            ax_bottom[0, age_group_idx],
            [sampled_matrices[pathogen] for pathogen in pathogens],
            age_group_idx,
            pathogens,
            colors,
            pop_arg,
        )
        if logD:
            ax_bottom[0, age_group_idx].set_yscale("log")
            ax_bottom[0, age_group_idx].set_ylim([5e-5, 1])
            if age_group_idx == 0:
                ax_bottom[0, 0].yaxis.set_minor_locator(
                    ticker.LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100)
                )
                ax_bottom[0, 0].tick_params(axis="y", which="minor", left=True)
            if age_group_idx > 0:
                ax_bottom[0, age_group_idx].spines["left"].set_visible(False)
                ax_bottom[0, age_group_idx].set_yticks([])
        ax_bottom[0, age_group_idx].set_xlabel(AGE_GROUP_NAMES[age_group_idx])

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=5,
            markerfacecolor=colors[i],
            markeredgecolor=colors[i],
            label=nice_names.get(pathogen, pathogen),
        )
        for i, pathogen in enumerate(pathogens)
    ]
    ax_bottom[0, NAG].axis("off")
    ax_bottom[0, NAG].legend(
        handles=legend_handles, loc="center", frameon=False, title="Pathogen"
    )
    ax_bottom[0, 0].set_ylabel("Within-group\ntransmission", fontsize=9)

    fig.text(
        0.07,
        0.785,
        "Contracting age group",
        fontsize=9,
        rotation=90,
        va="center",
        ha="center",
    )
    fig.text(
        0.05,
        0.39,
        "Population susceptibility",
        fontsize=9,
        rotation=90,
        va="center",
        ha="center",
    )

    add_panel_label(ax_top[0, 0], "A", fig)
    add_panel_label(ax_mid[0, 0], "B", fig)
    add_panel_label(ax_bottom[0, 0], "C", fig)


def plot_reemergent_transmission_figure(
    sources: FitSourceSet,
    NAG,
    census_age_pop,
    age_group_names,
    *,
    prefix="emcee_",
):
    """Return a standalone Figure 3A and its axes for re-emergent seasons.

    Seasons run from October 1 (inclusive) to October 1 (exclusive):
    AdV 2020/21; RSV, HMPV and PIV 2021/22; IAV 2022/23; IBV 2024/25.
    Source order and the point-estimate heatmap formatting of Figure 3A
    are retained, without a panel label. Subsets of pathogens are supported.
    """
    sources.validate_distinct_pathogens()
    season_years = {
        "Adenovirus": 2020,
        "RSV": 2021,
        "Metapneumovirus": 2021,
        "Parainfluenza": 2021,
        "Parainfluenza3": 2021,
        "InfluenzaA": 2022,
        "InfluenzaB": 2024,
    }
    matrices = []
    for source in sources:
        pathogen = source.controls.pathogen.full_name
        if pathogen not in season_years:
            raise ValueError(f"No re-emergent season specified for {pathogen}.")
        year = season_years[pathogen]
        matrix, _ = get_infection_matrix(
            source,
            NAG,
            census_age_pop,
            prefix=prefix,
            start_date=f"{year}-10-01",
            end_date=f"{year + 1}-10-01",
        )
        matrices.append(matrix / census_age_pop[:, None])

    ncols = min(3, len(sources))
    nrows = (len(sources) + ncols - 1) // ncols
    fig = plt.figure(figsize=(5, 1.6 * nrows), layout="constrained")
    container = fig.add_gridspec(
        1, 4, width_ratios=[0.01, 0.9, 0.02, 0.01], wspace=0.12
    )
    grid = container[0, 1].subgridspec(nrows, ncols, wspace=0.08, hspace=0.01)
    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows * ncols):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(grid[row, col], sharex=axes[0, col] if row else None)
        axes[row, col] = ax
        if i >= len(sources):
            ax.axis("off")
            continue
        plot_infection_matrix(
            ax, NAG=NAG, age_group_names=age_group_names, matrix=matrices[i]
        )
        pathogen = sources[i].controls.pathogen.full_name
        ax.set_title(nice_names.get(pathogen, pathogen))
        ax.label_outer()
    last_row_count = len(sources) - (nrows - 1) * ncols
    axes[-1, (last_row_count - 1) // 2].set_xlabel("Transmitting age group", fontsize=9)
    fig.supylabel("Contracting age group", fontsize=9)
    cax = fig.add_subplot(container[0, 2])
    sm = colormaps.ScalarMappable(
        cmap="viridis", norm=mcolors.Normalize(vmin=0, vmax=1)
    )
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Population-weighted transmission", fontsize=9, labelpad=8)
    cbar.ax.tick_params(labelsize=8)
    return fig, axes


def plot_age_profiles(ax, pathogens):
    return None


def plot_single_pathogen_violin(
    ax, pathogen_data, color, pathogen_name, left_annotation=None
):
    """Plot violin for a single pathogen."""
    data_clean = pathogen_data.dropna()
    parts = ax.violinplot(data_clean, positions=[0], vert=True, showmedians=True)

    # Add scattered individual points with random vertical offset
    np.random.seed(260603)
    jitter = np.random.normal(0, 0.04, size=len(data_clean))
    print(f"Plotting {len(data_clean)} points for {pathogen_name}")
    ax.scatter(
        np.full(len(data_clean), 0) + jitter,
        data_clean,
        color=color,
        s=20,
        alpha=min(1, 4 / np.sqrt(len(data_clean))),
        edgecolors="none",
    )

    # Style violin body with a light grey fill and no outline
    for pc in parts["bodies"]:
        pc.set_facecolor("lightgrey")
        pc.set_edgecolor("none")
        pc.set_alpha(0.6)

    # Reduce linewidth for range bar and caps
    for partname in ("cmedians", "cbars", "cmaxes", "cmins"):
        if partname in parts:
            parts[partname].set_color("black")
            parts[partname].set_linewidth(0.8)

    # Reduce horizontal width of the caps and median bar
    cap_scale = 0.35
    for partname in ("cmedians", "cmaxes", "cmins"):
        if partname in parts:
            segments = parts[partname].get_segments()
            new_segments = []
            for seg in segments:
                center_x = (seg[0][0] + seg[1][0]) / 2.0
                seg[:, 0] = center_x + (seg[:, 0] - center_x) * cap_scale
                new_segments.append(seg)
            parts[partname].set_segments(new_segments)

    # Annotate median value on the right side
    median_val = data_clean.median()
    ax.text(
        0.25,
        median_val,
        f"{median_val:.1f}",
        va="center",
        ha="center",
        fontsize=7,
        color="black",
    )

    # Annotate second value on the left side in bold
    if left_annotation is not None:
        y_pos = (
            left_annotation if isinstance(left_annotation, (int, float)) else median_val
        )
        text_str = (
            f"{left_annotation}"
            if isinstance(left_annotation, (int, float))
            else str(left_annotation)
        )
        ax.text(
            -0.15,
            y_pos,
            f"$\\mathbf{{{text_str}}}$",
            va="center",
            ha="center",
            fontsize=7,
            color="black",
        )
        # add a segment line on the central line of the violin, same size as the median annotation
        ax.scatter(0, y_pos, color="black", marker="D", s=5, zorder=5)

    # Turn off borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    ax.set_xticks([])
    ax.set_xlabel(short_names.get(pathogen_name, pathogen_name))

    return data_clean.max() * 1.05


def flunet_suppression_path(zhao_definition=False):
    """Per country-pathogen results written by flunet_suppression_violin.py."""
    suffix = "_zhao" if zhao_definition else ""
    return f"Data/Processed/FluNet_suppression_duration_by_country_pathogen{suffix}.csv"


KPSC_PATHOGEN_BY_FLUNET_PATHOGEN = {"Parainfluenza": "Parainfluenza3"}


def kpsc_suppression_durations(pathogens, zhao_definition=False, controls=None):
    """Suppression duration in whole months of each pathogen's KPSC time series.

    The series are built with the data settings of ``controls`` (by default
    ``ControlParameters()``): monthly for the threshold definition and weekly for
    the Zhao definition, whose pre-pandemic onset must fall in 2019. Entries are
    None where no qualifying pre-pandemic onset or rebound is observed.
    """
    controls = ControlParameters() if controls is None else controls
    durations = []
    for pathogen in pathogens:
        incidence = calculate_proportion_positive_incidence(
            KPSC_PATHOGEN_BY_FLUNET_PATHOGEN.get(pathogen, pathogen),
            aggregation="W" if zhao_definition else "MS",
            sum_age_groups=True,
            hosp=True,
            dedup=controls.deduplicate,
            dpx=controls.exclude_duplicates,
            sac=controls.school_age_children,
            improved_covid_exclusion=controls.improved_covid_exclusion,
        )
        _mask_kpsc_incidence(incidence)
        total = incidence["Total"]
        duration = None
        if zhao_definition:
            period = evaluate_suppression_zhao(total, pd.Timestamp("2020-03-01"))
            if period["status"] == "ok" and not period["is_right_censored"]:
                duration = round(float(period["suppression_duration_months"]))
        else:
            _, last_pre_time, rebound_time = _threshold_suppression_period(total)
            if pd.notna(rebound_time):
                duration = int(np.floor((rebound_time - last_pre_time).days / 30.44))
        durations.append(duration)
    return durations


def suppression_violin(
    axes, pathogens, colors, left_annotations=None, zhao_definition=False
):
    """Plot violin plots for multiple pathogens in a grid."""
    suppression_data = pd.read_csv(flunet_suppression_path(zhao_definition))
    nice_names = {"InfluenzaA": "Influenza A", "InfluenzaB": "Influenza B"}
    xmax = 0
    for i, pathogen in enumerate(pathogens):
        pathogen_data = suppression_data[
            (suppression_data["pathogen"] == pathogen)
            & (suppression_data["status"] == "ok")
        ]["suppression_duration_months"]
        # pathogen_name = nice_names.get(pathogen, pathogen)
        left_annotation = None if left_annotations is None else left_annotations[i]
        max_val = plot_single_pathogen_violin(
            axes[i], pathogen_data, colors[i], pathogen, left_annotation=left_annotation
        )
        xmax = max(xmax, max_val)
        # Only show y-axis label on leftmost plot
        if i > 0:
            axes[i].spines["left"].set_visible(False)
            axes[i].set_yticks([])
    for ax in axes:
        ax.set_ylim(0, xmax)
    axes[0].set_ylabel("Suppression duration (months)", fontsize=9)
    axes[0].set_yticks(np.arange(0, xmax + 1, 12))


@jax.jit
def compute_kendall_w_single(data):
    """Computes Kendall's W for a single m x n matrix with NaNs."""
    m, n = data.shape
    valid = ~jnp.isnan(data)

    # Pairwise overlap mask: shape (m, m, n)
    M = valid[:, None, :] & valid[None, :, :]

    # Element-wise comparisons per rater: shape (m, n, n)
    diffs = data[:, :, None] - data[:, None, :]
    G = diffs > 0
    E = diffs == 0

    # Compute relative ranks using pairwise mask
    greater_count = jnp.sum(G[:, None, :, :] * M[:, :, None, :], axis=-1)
    equal_count = jnp.sum(E[:, None, :, :] * M[:, :, None, :], axis=-1)

    rank_x = greater_count + 0.5 * (equal_count - 1.0)
    rank_x = jnp.where(M, rank_x, 0.0)
    rank_y = jnp.swapaxes(rank_x, 0, 1)

    # Pairwise sample sizes and rank means
    N = jnp.sum(M, axis=-1)
    N_safe = jnp.where(N > 1, N, 1.0)

    mean_x = jnp.sum(rank_x, axis=-1) / N_safe
    mean_y = jnp.sum(rank_y, axis=-1) / N_safe

    # Mean-centered ranks and Pearson correlation
    dx = jnp.where(M, rank_x - mean_x[:, :, None], 0.0)
    dy = jnp.where(M, rank_y - mean_y[:, :, None], 0.0)

    cov = jnp.sum(dx * dy, axis=-1)
    var_x = jnp.sum(dx * dx, axis=-1)
    var_y = jnp.sum(dy * dy, axis=-1)

    denom = jnp.sqrt(var_x * var_y)
    denom_safe = jnp.where(denom > 0, denom, 1.0)
    corr = cov / denom_safe

    # Mean upper-triangle correlation
    triu_mask = jnp.triu(jnp.ones((m, m), dtype=bool), k=1)
    valid_pair = triu_mask & (N > 1) & (denom > 0)

    mean_r = jnp.nanmean(jnp.where(valid_pair, corr, jnp.nan))
    return (mean_r * (m - 1) + 1.0) / m


from functools import partial


@partial(jax.jit, static_argnames=("n_permutations",))
def run_permutation_test(key, data, n_permutations):
    m, n = data.shape
    valid_mask = ~jnp.isnan(data)

    # 1. Observed statistic
    obs_w = compute_kendall_w_single(data)

    # 2. Vectorized Permutation Generation across all K permutations
    keys = jax.random.uniform(key, shape=(n_permutations, m, n))
    keys = jnp.where(valid_mask[None, :, :], keys, 1e9)
    shuffle_idx = jnp.argsort(keys, axis=-1)

    valid_pos = jnp.argsort(~valid_mask, axis=-1)
    N_valid = jnp.sum(valid_mask, axis=-1, keepdims=True)
    col_idx = jnp.arange(n)
    valid_pos_safe = jnp.where(col_idx < N_valid, valid_pos, n)

    shuffled_vals = jnp.take_along_axis(data[None, :, :], shuffle_idx, axis=-1)

    out = jnp.full((n_permutations, m, n + 1), jnp.nan)
    out = out.at[:, jnp.arange(m)[:, None], valid_pos_safe].set(shuffled_vals)
    perm_data = out[:, :, :n]

    # 3. Parallel statistic calculation across all permutations via vmap
    perm_ws = jax.vmap(compute_kendall_w_single)(perm_data)

    p_value = jnp.mean(perm_ws >= obs_w)
    return obs_w, p_value


def test_concordance_with_nans(data, n_permutations=5000, seed=260728):
    """Fast JAX permutation test for Kendall's W with NaNs."""
    data_arr = jnp.array(data, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)
    obs_w, p_val = run_permutation_test(key, data_arr, n_permutations)
    return float(obs_w), float(p_val)


def plot_suppression_rank_heatmap(
    ax, pathogens, hemisphere="All", tropical="All", pvals=False, zhao_definition=False
):
    suppression_data = pd.read_csv(flunet_suppression_path(zhao_definition))
    if hemisphere != "All":
        country_hemisphere = pd.read_csv(
            "Data/Processed/CountryHemisphere.csv", sep=";"
        )
        hemisphere_countries = country_hemisphere[
            country_hemisphere["Hemisphere"] == hemisphere
        ]["Country"].values
        suppression_data = suppression_data[
            suppression_data["country"].isin(hemisphere_countries)
        ]
    if tropical != "All":
        country_tropical = pd.read_csv("Data/Processed/CountryHemisphere.csv", sep=";")
        tropical_countries = country_tropical[country_tropical["Tropical"] == tropical][
            "Country"
        ].values
        suppression_data = suppression_data[
            suppression_data["country"].isin(tropical_countries)
        ]
    suppression_data = suppression_data[suppression_data["status"] == "ok"].copy()
    # for each country, find the rank of each pathogen by suppression_duration_months
    suppression_data["rank"] = suppression_data.groupby("country")[
        "suppression_duration_months"
    ].rank(method="min", ascending=False)
    # create a pivot table with index country, columns pathogen, values rank
    pivot = suppression_data.pivot(index="country", columns="pathogen", values="rank")
    n_permutations = 10000
    w_stat, p_val = test_concordance_with_nans(
        pivot.values, n_permutations=n_permutations
    )

    print(f"Kendall's W (Concordance): {w_stat:.4f}")
    if p_val == 0.0:
        print(
            f"Permutation p-value:       < {1 / n_permutations:.0e} (based on {n_permutations} permutations)"
        )
    else:
        print(f"Permutation p-value:       {p_val}")
    # plot heatmap of how often one pathogen is ranked higher than the other
    image = np.zeros((len(pathogens), len(pathogens)))
    p_values = np.zeros((len(pathogens), len(pathogens)))
    for i in range(len(pathogens)):
        for j in range(i + 1, len(pathogens)):
            pathogen_i = pathogens[i]
            pathogen_j = pathogens[j]
            count_i_higher = (pivot[pathogen_i] < pivot[pathogen_j]).sum()
            count_j_higher = (pivot[pathogen_j] < pivot[pathogen_i]).sum()
            total_count = count_i_higher + count_j_higher
            if total_count > 0:
                image[i, j] = count_i_higher / total_count
                image[j, i] = count_j_higher / total_count
                # find p-value using binomial test
                p_values[i, j] = sp.stats.binomtest(
                    count_i_higher, total_count, p=0.5, alternative="two-sided"
                ).pvalue
                p_values[j, i] = sp.stats.binomtest(
                    count_j_higher, total_count, p=0.5, alternative="two-sided"
                ).pvalue
            else:
                image[i, j] = np.nan
                image[j, i] = np.nan
                p_values[i, j] = np.nan
                p_values[j, i] = np.nan
    # reorder the pathogens by average rank
    order = [
        "Adenovirus",
        "Parainfluenza",
        "RSV",
        "Metapneumovirus",
        "InfluenzaA",
        "InfluenzaB",
    ]
    image = image[[pathogens.index(p) for p in order], :][
        :, [pathogens.index(p) for p in order]
    ]
    # only plot lower triangle
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            image[i, j] = np.nan
            p_values[i, j] = np.nan
    np.fill_diagonal(image, np.nan)
    image = image[1:, :-1]
    np.fill_diagonal(p_values, np.nan)
    p_values = p_values[1:, :-1]
    print(image)
    # annotate with percentages
    if pvals:
        # annotate with p-values
        for i in range(len(order) - 1):
            for j in range(i, len(order) - 1):
                if not np.isnan(image[j, i]):
                    ax.text(
                        i,
                        j,
                        f"{p_values[j, i]:.2e}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=5,
                    )
    else:
        for i in range(len(order) - 1):
            for j in range(i, len(order) - 1):
                if not np.isnan(image[j, i]):
                    ax.text(
                        i,
                        j,
                        f"{image[j, i] * 100:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=6,
                        fontweight="bold",
                    )
    # diagonal is NaN
    im = ax.imshow(image, vmin=0.5, vmax=1)
    # set ticks and labels
    ax.set_xticks(np.arange(len(pathogens) - 1))
    ax.set_yticks(np.arange(len(pathogens) - 1))
    ax.set_xticklabels(
        [short_names.get(p, p) for p in order[:-1]], rotation=45, ha="right"
    )
    ax.set_yticklabels([short_names.get(p, p) for p in order[1:]])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return im


short_reasons = {
    "low_activity_all_months_below_threshold": "low_activity",
    "insufficient_post_nonzero_months": "low_activity_post",
    "zero_testing_explains_excess_gap": "testing_gap",
    "insufficient_pre2020_baseline": "insufficient_baseline",
    "no_excess_gap_vs_pre2020_country_level": "no_excess_gap",
    "no_dip_after_anchor": "no_suppression",
    "no_epidemic_onset_before_anchor": "no_prior_onset",
    "no_epidemic_onset_in_2019": "no_2019_onset",
}
short_country_names = {
    "occupied_Palestinian_territory_including_east_Jerusalem": "Palestine",
    "Venezuela_Bolivarian_Republic_of": "Venezuela",
    "Serbia_and_Montenegro_2003-2006": "Serbia_and_Montenegro",
    "Kosovo_in_accordance_with_UN_Security_Council_resolution_1244_1999": "Kosovo",
    "Bolivia_Plurinational_State_of": "Bolivia",
    "Democratic_People_s_Republic_of_Korea": "North_Korea",
    "Iran_Islamic_Republic_of": "Iran",
    "Lao_People_s_Democratic_Republic": "Laos",
    "Netherlands_Kingdom_of_the": "Netherlands",
    "Democratic_Republic_of_the_Congo": "DRC",
    "United_Republic_of_Tanzania": "Tanzania",
    "United_States_of_America": "USA",
    "United_Kingdom_England": "England",
    "United_Kingdom_Scotland": "Scotland",
    "United_Kingdom_Wales": "Wales",
    "United_Kingdom_Northern_Ireland": "Northern_Ireland",
}


def plot_FluNet(
    ax,
    pathogen,
    country,
    color="k",
    linewidth=1,
    flag_exclusions=False,
    zhao_definition=False,
):
    data = pd.read_csv(
        f"Data/Processed/FluNetTimeseries/{country}__{pathogen}.csv",
        parse_dates=["month_start"],
    )
    suppression_data = pd.read_csv(flunet_suppression_path(zhao_definition))

    def sanitize_filename_token(value: str) -> str:
        token = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
        token = token.strip("._-")
        return token or "unknown"

    # apply to country names
    suppression_data.loc[:, "country"] = suppression_data["country"].apply(
        sanitize_filename_token
    )
    # restrict to month_start >= 2015-10-01
    data = data[
        (data["month_start"] >= pd.to_datetime("2015-10-01"))
        & (data["month_start"] < pd.to_datetime("2026-05-01"))
    ]
    if (len(data) > 0) and (data["count"].sum() > 0):
        ax.plot(
            data["month_start"],
            data["count"],
            label=country,
            color=color,
            linewidth=linewidth,
        )
    else:
        years = pd.date_range(
            start=pd.to_datetime("2015-10-01"),
            end=pd.to_datetime("2026-05-01"),
            freq="MS",
        )
        ax.plot(
            years, [0] * len(years), label=country, color=color, linewidth=linewidth
        )
        if flag_exclusions:
            ax.annotate(
                "all_zero",
                xy=(0.01, 0.99),
                xycoords="axes fraction",
                fontsize=6,
                color="magenta",
                ha="left",
                va="top",
            )
    if (
        flag_exclusions
        and (
            (suppression_data["pathogen"] == pathogen)
            & (suppression_data["country"] == country)
            & (suppression_data["status"] == "excluded")
        ).any()
    ):
        reason = suppression_data[
            (suppression_data["pathogen"] == pathogen)
            & (suppression_data["country"] == country)
            & (suppression_data["status"] == "excluded")
        ]["reason"].iloc[0]
        short_reason = short_reasons.get(reason, reason)
        ax.annotate(
            short_reason,
            xy=(0.01, 0.99),
            xycoords="axes fraction",
            fontsize=6,
            color="magenta",
            ha="left",
            va="top",
        )

    # Add suppression period indicator
    pre_2020_data = data[data["month_start"] < pd.to_datetime("2020-03-01")]
    if zhao_definition:
        # Onsets are defined on weekly counts, so take the period from the results file.
        included = suppression_data[
            (suppression_data["pathogen"] == pathogen)
            & (suppression_data["country"] == country)
            & (suppression_data["status"] == "ok")
        ]
        if len(included) > 0 and len(data) > 0:
            row = included.iloc[0]
            is_censored = pd.isna(row["rebound_time"])
            supp_end = pd.to_datetime(
                row["series_end" if is_censored else "rebound_time"]
            )
            # Keep the indicator within the plotted months.
            supp_start = max(
                pd.to_datetime(row["last_pre_time"]), data["month_start"].min()
            )
            supp_end = min(supp_end, data["month_start"].max())
            y_pos = pre_2020_data["count"].max() / 20 if len(pre_2020_data) > 0 else 0
            ax.plot(
                [supp_start, supp_end], [y_pos, y_pos], color="red", linewidth=linewidth
            )
            ax.annotate(
                f"{row['suppression_duration_months']:.0f}{'+' if is_censored else ''}",
                xy=(supp_start + (supp_end - supp_start) / 2, y_pos),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="red",
            )
        return
    if (
        len(pre_2020_data) > 0
        and not (
            (suppression_data["pathogen"] == pathogen)
            & (suppression_data["country"] == country)
            & (suppression_data["status"] == "excluded")
        ).any()
    ):
        pre_2020_max = pre_2020_data["count"].max()
        threshold = pre_2020_max / 20
        post_2020_data = data[data["month_start"] >= pd.to_datetime("2020-03-01")]
        suppressed = post_2020_data[post_2020_data["count"] < threshold]
        if len(suppressed) > 0:
            supp_start = suppressed.iloc[0]["month_start"]
            not_suppressed = post_2020_data[
                (post_2020_data["month_start"] > supp_start)
                & (post_2020_data["count"] >= threshold)
            ]
            supp_end = (
                not_suppressed.iloc[0]["month_start"]
                if len(not_suppressed) > 0
                else suppressed.iloc[-1]["month_start"]
            )
            y_pos = threshold
            ax.plot(
                [supp_start, supp_end], [y_pos, y_pos], color="red", linewidth=linewidth
            )
            time_diff = supp_end - supp_start
            time_amount = f"{time_diff.days // 30}"
            last_pre_time = data[data["month_start"] < pd.to_datetime("2020-03-01")][
                "month_start"
            ].iloc[-1]
            ax.annotate(
                time_amount,
                xy=(last_pre_time + time_diff / 2, threshold),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="red",
            )


def plot_FluNet_chunk(axes, countries_chunk, flunet_pathogens, zhao_definition=False):
    fig = axes.flat[0].figure
    for ci, country in enumerate(countries_chunk):
        for pi, pathogen in enumerate(flunet_pathogens):
            plot_FluNet(
                axes[ci, pi],
                pathogen,
                country,
                flag_exclusions=True,
                zhao_definition=zhao_definition,
            )
            axes[ci, pi].set_yticklabels([])
            axes[ci, pi].set_xticklabels([])
            # Remove all spines except bottom
            axes[ci, pi].spines["top"].set_visible(False)
            axes[ci, pi].spines["right"].set_visible(False)
            axes[ci, pi].spines["left"].set_visible(False)
            axes[ci, pi].set_yticks([])
            # Add x tick labels only for middle column
            axes[ci, pi].set_xticks(
                pd.to_datetime(
                    [
                        "2016-01-01",
                        "2017-01-01",
                        "2018-01-01",
                        "2019-01-01",
                        "2020-01-01",
                        "2021-01-01",
                        "2022-01-01",
                        "2023-01-01",
                        "2024-01-01",
                        "2025-01-01",
                        "2026-01-01",
                    ]
                )
            )
            if ci == len(countries_chunk) - 1:
                axes[ci, pi].set_xticklabels(
                    [
                        "",
                        "2017",
                        "",
                        "2019",
                        "",
                        "2021",
                        "",
                        "2023",
                        "",
                        "2025",
                        "",
                    ],
                    fontsize=6,
                )
                for label in axes[ci, pi].get_xticklabels():
                    label.set_rotation(45)
                    label.set_horizontalalignment("right")
                    label.set_transform(
                        label.get_transform()
                        + mtransforms.ScaledTranslation(
                            5 / 72.0, 3 / 72.0, fig.dpi_scale_trans
                        )
                    )
            else:
                axes[ci, pi].set_xticklabels([])
            if ci == 0:
                axes[ci, pi].set_title(short_names.get(pathogen, pathogen))
            if pi == 0:
                axes[ci, pi].set_ylabel(
                    short_country_names.get(country, country), rotation=0, ha="right"
                )
                ax2 = axes[ci, pi].twinx()
                # ax2.set_ylabel("Detected cases", rotation=90, va='center', fontsize=6)
                ax2.set_yticks([])
                ax2.spines["right"].set_visible(False)
                ax2.spines["left"].set_visible(True)
                ax2.spines["top"].set_visible(False)
                ax2.yaxis.set_label_position("left")
                ax2.yaxis.tick_left()


def save_FluNet_timeseries_figures(
    flunet_pathogens, zhao_definition=False, countries_per_figure=15
):
    """Save the FluNet time series of every country to Figures/FluNetTimeseries[_zhao]/."""
    suffix = "_zhao" if zhao_definition else ""
    output_dir = f"Figures/FluNetTimeseries{suffix}"
    os.makedirs(output_dir, exist_ok=True)
    countries = sorted(
        {
            filename.split("__")[0]
            for filename in os.listdir("Data/Processed/FluNetTimeseries")
            if filename.endswith(".csv")
        }
    )
    for i in range(0, len(countries), countries_per_figure):
        countries_chunk = countries[i : i + countries_per_figure]
        with plt.rc_context({"font.size": 8}):
            fig, axes = plt.subplots(
                len(countries_chunk),
                len(flunet_pathogens),
                figsize=(6.5, 9),
                squeeze=False,
            )
            plot_FluNet_chunk(
                axes, countries_chunk, flunet_pathogens, zhao_definition=zhao_definition
            )
            fig.tight_layout()
            fig.savefig(
                f"{output_dir}/FluNetTimeseries_{countries_chunk[0]}_to_{countries_chunk[-1]}{suffix}.png",
                dpi=300,
            )
        plt.close(fig)


def plot_toy_model(ax, colors, flulike=False):
    from sim_grid import suppression_duration_single_series

    PERIOD = pd.date_range(
        start=pd.to_datetime("2015-07-04"), end=pd.to_datetime("2025-05-01"), freq="W"
    )
    if flulike:
        traj = np.genfromtxt(
            "Data/Processed/favourite_fluonly_clustered_trajectories_scaled2.csv"
        )
    else:
        traj = np.genfromtxt(
            "Data/Processed/favourite_nonflulike_samefr_clustered_trajectories.csv"
        )
    for i in range(traj.shape[0]):
        duration = str(
            int(suppression_duration_single_series(traj[i, :], anchor_idx=260) / 4.35)
        )
        ax.plot(PERIOD[:-1], traj[i, :], color=colors[i], label=f"{duration} months")
    ax.set_yticks([])
    ax.set_xticks(
        pd.to_datetime(
            [
                "2016-01-01",
                "2017-01-01",
                "2018-01-01",
                "2019-01-01",
                "2020-01-01",
                "2021-01-01",
                "2022-01-01",
                "2023-01-01",
                "2024-01-01",
                "2025-01-01",
            ]
        )
    )
    ax.set_xticklabels(
        [
            "",
            "2017",
            "",
            "2019",
            "",
            "2021",
            "",
            "2023",
            "",
            "2025",
        ],
        fontsize=8,
    )
    if flulike:
        ax.legend(
            fontsize=6, title="Suppression duration", title_fontsize=7, frameon=False
        )
    if not flulike:
        ax.legend(
            fontsize=6,
            title="Suppression duration",
            title_fontsize=7,
            frameon=False,
            loc=(0.1, 0.6),
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# toy model in top row, then violins and suppression heatmap in lower row
# violins need more horizontal space than suppression heatmap, so need unevengrid
def plot_alternative_suppression(fig, pathogens, colors, zhao_definition=False):
    # Main grid for top and bottom rows
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 0.13, 0.9])

    # Top row: 2 perfectly symmetric subplots
    gs_top = gs[0].subgridspec(1, 2)
    toy_ax1 = fig.add_subplot(gs_top[0])
    toy_ax2 = fig.add_subplot(gs_top[1])

    plot_toy_model(toy_ax2, ["#DC267F", "#FFB000", "#648FFF", "#785EF0"], flulike=False)
    plot_toy_model(toy_ax1, ["#DC267F", "#FFB000", "#648FFF"], flulike=True)
    toy_ax1.set_ylabel("Incidence")
    # toy_ax2.set_title(" ")

    _plot_flunet_figure_panels(fig, gs[2], pathogens, colors, zhao_definition)

    # # Panel labels A B C
    fig.text(0.035, 0.98, "A", fontsize=16, fontweight="bold", va="top", ha="left")
    fig.text(0.525, 0.98, "B", fontsize=16, fontweight="bold", va="top", ha="left")
    fig.text(0.01, 0.5, "C", fontsize=16, fontweight="bold", va="top", ha="left")
    fig.text(0.64, 0.5, "D", fontsize=16, fontweight="bold", va="top", ha="left")


def plot_FluNet_figure(fig, pathogens, colors, zhao_definition=False):
    """Plot Figure 1's violins and rank heatmap without the toy-model panels."""
    gs = fig.add_gridspec(1, 1)
    _plot_flunet_figure_panels(fig, gs[0], pathogens, colors, zhao_definition)
    fig.text(0.001, 0.98, "A", fontsize=16, fontweight="bold", va="top", ha="left")
    fig.text(0.64, 0.98, "B", fontsize=16, fontweight="bold", va="top", ha="left")


def _plot_flunet_figure_panels(fig, subplot_spec, pathogens, colors, zhao_definition):
    n_pathogens = len(pathogens)
    gs_bottom = subplot_spec.subgridspec(1, 2, width_ratios=[1.5, 1], wspace=2)

    # Left figure: violin axes span full vertical height of bottom row
    gs_violins = gs_bottom[0].subgridspec(1, n_pathogens)
    violin_axes = np.empty(n_pathogens, dtype=object)
    for i in range(n_pathogens):
        violin_axes[i] = fig.add_subplot(gs_violins[i])
    suppression_violin(
        violin_axes,
        pathogens,
        colors,
        left_annotations=kpsc_suppression_durations(
            pathogens, zhao_definition=zhao_definition
        ),
        zhao_definition=zhao_definition,
    )

    gs_heatmap = gs_bottom[1].subgridspec(1, 1)
    heatmap_ax = fig.add_subplot(gs_heatmap[0])
    im = plot_suppression_rank_heatmap(
        heatmap_ax, pathogens, zhao_definition=zhao_definition
    )
    heatmap_ax.set_ylabel("Re-emerging after")
    heatmap_ax.set_xlabel("Re-emerging before")
    cbar = fig.colorbar(im, ax=heatmap_ax)
    cbar.set_label("Frequency", fontsize=8)


nice_age_group_names = ["<3m", "3–11m", "1–4y", "5–17y", "18–49y", "50–64y", "≥65y"]


def _fit_incidence_drawer(
    points,
    p_time_to_obs,
    test_data,
    daily_hospitalization_rates,
    NAG,
    *,
    by_age,
):
    """Prepare calendar bins once; aggregate and draw each fit inside JIT."""
    times = np.asarray(points)
    start_index = np.argmin(times <= date_to_t("2015-10-01"))
    end_index = np.argmin(times <= date_to_t("2025-05-01"))
    if end_index <= start_index:
        end_index = len(times)
    dates = pd.DatetimeIndex([t_to_date(t) for t in times[start_index + 1 : end_index]])
    months = dates.to_period("M")
    monthly_dates = pd.date_range(
        months[0].start_time, months[-1].start_time, freq="MS"
    )
    bin_ids = jnp.asarray(months.asi8 - months.asi8[0])
    first_indices = jnp.asarray(
        np.flatnonzero(np.r_[True, months.asi8[1:] != months.asi8[:-1]])
    )
    n_months = len(monthly_dates)
    tests = np.asarray(test_data)
    tests = tests[1:, :, 0] if tests.ndim == 3 else tests[:, 0]
    rates = jnp.asarray(daily_hospitalization_rates)
    n_days = len(dates)
    if len(tests) != n_days or rates.shape != (n_days, NAG):
        raise ValueError(
            "Fit test data and hospitalization rates must match plotted days."
        )
    if by_age and tests.shape != (n_days, NAG):
        raise ValueError("Age-specific fits require age-specific test counts.")
    if not by_age and tests.ndim == 2:
        tests = tests.sum(axis=1)
    n_tests = jax.ops.segment_sum(jnp.asarray(tests), bin_ids, n_months)
    n_int = jnp.maximum(n_tests.astype(int), 0)

    def draw(ys, key, overdispersion):
        values = ys.T
        trajectory = jnp.diff(values[-NAG:], axis=1).T
        expected = sum(
            jnp.roll(trajectory, i, axis=0) * weight
            for i, weight in enumerate(p_time_to_obs)
        )[start_index:end_index]
        population = calculate_population_size(values, NAG=NAG)[
            start_index + 1 : end_index
        ]
        hospitalizations = rates * population
        if not by_age:
            expected = expected.sum(axis=1)
            hospitalizations = hospitalizations.sum(axis=1)
            population = population.sum(axis=1)
        expected = jax.ops.segment_sum(expected, bin_ids, n_months)
        hospitalizations = jax.ops.segment_sum(hospitalizations, bin_ids, n_months)
        # Empty calendar bins have no tests and are rendered as gaps.
        monthly_population = (
            jnp.zeros_like(expected)
            .at[bin_ids[first_indices]]
            .set(population[first_indices])
        )
        p = jnp.nan_to_num(jnp.clip(expected / hospitalizations, 0, 1), nan=0.0)
        beta_key, binomial_key = jax.random.split(key)
        interior = (p > 0) & (p < 1)
        concentration = 1 / jnp.where(overdispersion > 0, overdispersion, 0.5) - 1
        beta_p = jax.random.beta(
            beta_key,
            jnp.where(interior, p * concentration, 1),
            jnp.where(interior, (1 - p) * concentration, 1),
        )
        p = jnp.where((overdispersion > 0) & interior, beta_p, p)
        positives = jax.random.binomial(binomial_key, n=n_int, p=p)
        return jnp.where(
            n_tests > 0,
            100000 * hospitalizations * positives / (n_tests * monthly_population),
            jnp.nan,
        )

    return monthly_dates, draw


def _all_age_model_incidence(ys, points, p_time_to_obs, NAG):
    """Aggregate expected observed incidence to monthly all-age rates."""
    times = np.asarray(points)
    start_index = np.argmin(times <= date_to_t("2015-10-01"))
    end_index = np.argmin(times <= date_to_t("2025-05-01"))
    if end_index <= start_index:
        end_index = len(times)

    daily_dates = pd.DatetimeIndex(
        [t_to_date(t) for t in times[start_index + 1 : end_index]]
    )
    if not len(daily_dates):
        raise ValueError("The supplied points do not overlap the plotting interval.")

    months = daily_dates.to_period("M")
    monthly_dates = pd.date_range(
        months[0].start_time, months[-1].start_time, freq="MS"
    )
    bin_ids = months.asi8 - months.asi8[0]
    first_indices = np.flatnonzero(np.r_[True, months.asi8[1:] != months.asi8[:-1]])

    ys = np.asarray(ys)
    if ys.ndim != 2:
        raise ValueError("A single trajectory must have shape (time, state).")
    if ys.shape[1] == NAG + 1:
        observed_counts = ys[:, :NAG]
        population = ys[:, NAG]
    else:
        observed_counts = ys[:, -NAG:]
        population = np.asarray(calculate_population_size(ys.T, NAG=NAG)).sum(axis=1)

    daily_incidence = np.diff(observed_counts, axis=0)
    expected = np.zeros_like(daily_incidence, dtype=float)
    for delay, weight in enumerate(np.asarray(p_time_to_obs)):
        expected += np.roll(daily_incidence, delay, axis=0) * weight
    expected = expected[start_index : end_index - 1].sum(axis=1)
    population = population[start_index + 1 : end_index]
    if len(expected) != len(bin_ids) or len(population) != len(bin_ids):
        raise ValueError("Trajectory points must span the plotting interval exactly.")

    monthly_expected = np.bincount(
        bin_ids, weights=expected, minlength=len(monthly_dates)
    )
    monthly_population = population[first_indices]
    incidence_per_100k = 100_000 * monthly_expected / monthly_population
    return monthly_dates, incidence_per_100k


def _fit_draw_keys(overdispersions):
    if np.any(~np.isfinite(overdispersions)) or np.any(
        (overdispersions < 0) | (overdispersions >= 1)
    ):
        raise ValueError("overdispersion must be in [0, 1).")
    return jax.random.split(jax.random.key(260604), len(overdispersions))


def _add_fit_collection(ax, dates, series, *, color, alpha, label=None):
    series = np.asarray(series)
    segments = np.stack(
        (np.broadcast_to(date2num(dates), series.shape), series), axis=-1
    )
    ax.add_collection(
        LineCollection(
            segments,
            colors=color,
            linewidths=0.5,
            alpha=alpha,
            label=label,
        )
    )
    ax.xaxis_date()
    ax.autoscale_view()


def _load_fit_solutions(source, NAG, n_samples):
    cached = np.load(_fit_sample_path(source, NAG, n_samples), allow_pickle=True)
    if cached.ndim == 0:
        return cached.item()
    return jax.tree_util.tree_map(lambda *values: np.stack(values), *cached)


def _simulate_fit_samples(
    source: FitSource,
    points,
    state0,
    NAG,
    n_samples,
    outputs,
    *,
    save_data=False,
    load_data=False,
    betat=None,
    lhs=None,
):
    """Return ``outputs(solution, params, key, overdispersion)`` for posterior draws.

    Each draw is simulated (or loaded from cache) once inside a jitted vmap.
    """
    # Apply overrides to the source so chain loading and cache paths agree.
    source = replace(
        source,
        betat=source.betat if betat is None else betat,
        lhs=source.lhs if lhs is None else lhs,
    )
    controls = source.controls
    chain = _load_source_chain(source, prefix="")
    np.random.seed(260604)
    # choose n_samples random rows from chain
    random_indices = np.random.choice(chain.shape[0], size=n_samples, replace=False)
    random_samples = chain[random_indices, :]
    overdispersions = (
        random_samples[:, -1] if "bb" in controls.option1 else np.zeros(n_samples)
    )
    keys = _fit_draw_keys(overdispersions)
    if load_data:
        solutions = _load_fit_solutions(source, NAG, n_samples)

        def get_cached_outputs(x, solution, key, overdispersion):
            params = x_to_params(x, controls, NAG=NAG)
            return outputs(solution, params, key, overdispersion)

        results = jax.jit(jax.vmap(get_cached_outputs))(
            random_samples, solutions, keys, overdispersions
        )
    else:
        from likelihood import run_simulation

        def get_outputs(x, key, overdispersion):
            params = x_to_params(x, controls, NAG=NAG)
            solution = run_simulation(params, state0, int(points[-1]), points, NAG=NAG)
            return (
                solution if save_data else None,
                outputs(solution, params, key, overdispersion),
            )

        solutions, results = jax.jit(jax.vmap(get_outputs))(
            random_samples, keys, overdispersions
        )
        if save_data:
            np.save(
                _fit_sample_path(source, NAG, n_samples),
                jax.tree_util.tree_map(np.array, solutions),
            )
    return jax.tree_util.tree_map(np.asarray, results)


def _fit_pathogen_data(controls, NAG):
    option1 = controls.option1
    _, _, _, p_time_to_obs, data_full = pathogen_parameters(
        controls.pathogen.full_name,
        import_multiplier=1e-9,
        incidence_data=False,
        hosp=True,
        NAG=NAG,
        dedup=("dedup" in option1),
        dpx=("dpx" in option1),
        sac=("sac" in option1),
        improved_covid_exclusion=("cvx" in option1),
    )
    return p_time_to_obs, data_full


def _fit_alpha(n_samples):
    return (4 / 3) / (1 + (1 / 3) * n_samples)


def _draw_age_fits(
    ax,
    controls,
    pathogen_idx,
    dates,
    drawn_paths,
    AGE_GROUP_NAMES,
    AGE_GROUPS,
    NAG,
    colors=None,
):
    fig = ax[0].figure
    pathogen, option1 = controls.pathogen.full_name, controls.option1
    cs = [colors[pathogen_idx]] * NAG if colors is not None else hsv_colors
    for age_group_idx, age_group_name in enumerate(AGE_GROUP_NAMES):
        _add_fit_collection(
            ax[age_group_idx],
            dates,
            drawn_paths[:, :, age_group_idx],
            color=cs[age_group_idx],
            alpha=_fit_alpha(len(drawn_paths)),
            label="Simulation",
        )
        kpsc_proportion_positive_incidence_plot(
            ax[age_group_idx],
            pathogen=pathogen,
            AGE_GROUPS=AGE_GROUPS,
            AGE_GROUP_NAMES=AGE_GROUP_NAMES,
            select_age_group=age_group_idx,
            aggregation="MS",
            factor=100000,
            annotations=False,
            definition="",
            label="Data",
            hosp=True,
            dedup=("dedup" in option1),
            dpx=("dpx" in option1),
            sac=("sac" in option1),
            improved_covid_exclusion=("cvx" in option1),
            title="",
            color="k",
            linewidth=0.5,
        )
        if pathogen_idx == 0:
            ax[age_group_idx].set_ylabel(nice_age_group_names[age_group_idx])
        else:
            ax[age_group_idx].set_ylabel("")
        if age_group_idx == 0:
            ax[age_group_idx].set_title(short_names.get(pathogen, pathogen))
        ax[age_group_idx].set_xticks(
            pd.to_datetime(
                [
                    "2016-01-01",
                    "2017-01-01",
                    "2018-01-01",
                    "2019-01-01",
                    "2020-01-01",
                    "2021-01-01",
                    "2022-01-01",
                    "2023-01-01",
                    "2024-01-01",
                    "2025-01-01",
                ]
            )
        )
        if age_group_idx == len(AGE_GROUP_NAMES) - 1:
            ax[age_group_idx].set_xticklabels(
                [
                    "",
                    "2017",
                    "",
                    "2019",
                    "",
                    "2021",
                    "",
                    "2023",
                    "",
                    "2025",
                ],
                fontsize=6,
            )
            for label in ax[age_group_idx].get_xticklabels():
                label.set_rotation(45)
                label.set_horizontalalignment("right")
                label.set_transform(
                    label.get_transform()
                    + mtransforms.ScaledTranslation(
                        5 / 72.0, 3 / 72.0, fig.dpi_scale_trans
                    )
                )
        else:
            ax[age_group_idx].set_xticklabels([])
        ax[age_group_idx].legend().set_visible(False)
        ax[age_group_idx].tick_params(axis="y", labelsize=6)


def plot_fits(
    axes,
    sources: FitSourceSet,
    points,
    state0,
    daily_hospitalization_rates,
    AGE_GROUP_NAMES,
    AGE_GROUPS,
    NAG=7,
    n_samples=100,
    save_data=False,
    load_data=False,
    colors=None,
    betat=None,
    lhs=None,
):
    """Plot monthly predictive collections using per-sample JAX random keys.

    Cached ODE solutions are aggregated and redrawn through the same jitted vmap.
    """
    sources.validate_shared(
        "deduplicate",
        "exclude_duplicates",
        "improved_covid_exclusion",
        "school_age_children",
    )
    for pathogen_idx, source in enumerate(sources):
        controls = source.controls
        print(
            f"Plotting age-specific fits: {controls.pathogen.full_name} "
            f"({pathogen_idx + 1}/{len(sources)}, {n_samples} samples)",
            flush=True,
        )
        dates, draw = _fit_incidence_drawer(
            points,
            *_fit_pathogen_data(controls, NAG),
            daily_hospitalization_rates,
            NAG,
            by_age=True,
        )
        drawn_paths = _simulate_fit_samples(
            source,
            points,
            state0,
            NAG,
            n_samples,
            lambda solution, params, key, rho: draw(solution.ys, key, rho),
            save_data=save_data,
            load_data=load_data,
            betat=betat,
            lhs=lhs,
        )
        _draw_age_fits(
            axes[:, pathogen_idx],
            controls,
            pathogen_idx,
            dates,
            drawn_paths,
            AGE_GROUP_NAMES,
            AGE_GROUPS,
            NAG,
            colors,
        )


def _filter_stochastic_fit_paths(saved_paths, successful, pathogen):
    saved_paths = np.asarray(saved_paths)
    successful = np.asarray(successful, dtype=bool)
    finite = np.isfinite(saved_paths).all(axis=(1, 2))
    valid = successful & finite
    if not valid.all():
        warnings.warn(
            f"{pathogen}: skipping {np.count_nonzero(~valid)} stochastic "
            f"trajectories ({np.count_nonzero(~successful)} failed, "
            f"{np.count_nonzero(~finite)} non-finite).",
            RuntimeWarning,
            stacklevel=2,
        )
    return saved_paths[valid]


def _simulate_stochastic_fit_paths(
    params, initial_state, points, NAG, n_simulations, dt0, seed, pathogen
):
    times = np.asarray(points, dtype=float)
    t0, t1 = float(times[0]), float(times[-1])
    max_steps = int(np.ceil((t1 - t0) / dt0)) + 1
    n_events = stochastic_deltas(t0, initial_state, params).shape[1]

    def save_incidence_state(_, state, args):
        n_susceptibility_classes = args.s_rel.shape[0]
        compartments = state[1:].reshape((2 * n_susceptibility_classes + 1, NAG))
        population = jnp.sum(compartments[: 2 * n_susceptibility_classes], axis=0)
        population = population.at[0].add(state[0]).sum()
        return jnp.concatenate((state[-NAG:], jnp.reshape(population, (1,))))

    saveat = SaveAt(ts=jnp.asarray(points), fn=save_incidence_state)

    def simulate_one(params, initial_state, key):
        brownian = VirtualBrownianTree(
            t0=t0,
            t1=t1,
            tol=dt0 / 4,
            shape=(n_events,),
            key=key,
        )
        terms = MultiTerm(
            ODETerm(deltas),
            ControlTerm(stochastic_deltas, brownian),
        )
        solution = diffeqsolve(
            terms,
            Euler(),
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=initial_state,
            args=params,
            saveat=saveat,
            stepsize_controller=ConstantStepSize(),
            max_steps=max_steps,
            throw=False,
        )
        return solution.ys, jnp.asarray(solution.result == RESULTS.successful)

    keys = jax.random.split(jax.random.PRNGKey(seed), n_simulations)
    simulate_batch = jax.jit(jax.vmap(simulate_one, in_axes=(None, None, 0)))
    saved_paths, successful = simulate_batch(params, initial_state, keys)
    return _filter_stochastic_fit_paths(saved_paths, successful, pathogen)


def plot_stochastic_fits(
    sources: FitSourceSet,
    points,
    state0,
    NAG=7,
    n_simulations=400,
    dt0=1.0,
    random_seed=260604,
    colors=None,
):
    """Plot median-parameter deterministic incidence with stochastic paths.

    Stochastic paths branch from the deterministic state at the first plotted
    time. Model incidence is used directly, omitting plot_fits' test-count and
    beta-binomial observation draws. Failed or non-finite paths are omitted
    with a warning; a failed deterministic solve leaves its panel empty.
    """
    if len(sources) != 6:
        raise ValueError("The stochastic fit figure requires six pathogen sources.")
    if (
        not isinstance(n_simulations, int)
        or isinstance(n_simulations, bool)
        or n_simulations < 1
    ):
        raise ValueError("n_simulations must be a positive integer.")
    if not np.isfinite(dt0) or dt0 <= 0:
        raise ValueError("dt0 must be a positive finite number of days.")

    sources.validate_shared(
        "deduplicate",
        "exclude_duplicates",
        "improved_covid_exclusion",
        "school_age_children",
    )
    points = jnp.asarray(points)
    point_values = np.asarray(points)
    if (
        point_values.ndim != 1
        or len(point_values) < 2
        or np.any(np.diff(point_values) <= 0)
    ):
        raise ValueError("points must be a strictly increasing one-dimensional array.")
    state0 = jnp.asarray(state0).reshape(-1)
    expected_state_size = 1 + (2 * N_S + 1) * NAG
    if state0.size != expected_state_size:
        raise ValueError("state0 shape does not match NAG and model compartments.")

    from likelihood import run_simulation

    figure, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, layout="constrained")
    axes_flat = axes.flat
    palette = colors if colors is not None else hsv_colors

    for pathogen_idx, source in enumerate(sources):
        controls = source.controls
        pathogen = controls.pathogen.full_name
        ax = axes_flat[pathogen_idx]
        ax.set_title(nice_names.get(pathogen, pathogen))
        print(
            f"Simulating stochastic fits: {pathogen} "
            f"({pathogen_idx + 1}/6, {n_simulations} paths)",
            flush=True,
        )
        chain = _load_source_chain(source, prefix="")
        median_parameters = jnp.asarray(np.median(chain, axis=0))
        params = x_to_params(median_parameters, controls, NAG=NAG)
        deterministic_solution = run_simulation(
            params, state0, int(point_values[-1]), points, NAG=NAG
        )
        deterministic_ys = np.asarray(deterministic_solution.ys)
        if (
            deterministic_solution.result != RESULTS.successful
            or not np.isfinite(deterministic_ys).all()
        ):
            warnings.warn(
                f"{pathogen}: deterministic Diffrax solve failed or produced "
                "non-finite output; skipping this panel.",
                RuntimeWarning,
                stacklevel=2,
            )
            ax.text(
                0.5,
                0.5,
                "Deterministic solve failed",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        p_time_to_obs, _ = _fit_pathogen_data(controls, NAG)
        dates, deterministic_incidence = _all_age_model_incidence(
            deterministic_ys, points, p_time_to_obs, NAG
        )
        if not np.isfinite(deterministic_incidence).all():
            warnings.warn(
                f"{pathogen}: deterministic incidence is non-finite; "
                "skipping this panel.",
                RuntimeWarning,
                stacklevel=2,
            )
            ax.text(
                0.5,
                0.5,
                "Deterministic incidence non-finite",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        initial_state = deterministic_solution.ys[0]
        stochastic_ys = _simulate_stochastic_fit_paths(
            params,
            initial_state,
            points,
            NAG,
            n_simulations,
            dt0,
            random_seed + pathogen_idx,
            pathogen,
        )
        if len(stochastic_ys):
            stochastic_incidence = np.stack(
                [
                    _all_age_model_incidence(path, points, p_time_to_obs, NAG)[1]
                    for path in stochastic_ys
                ]
            )
            finite_incidence = np.isfinite(stochastic_incidence).all(axis=1)
            if not finite_incidence.all():
                warnings.warn(
                    f"{pathogen}: skipping {np.count_nonzero(~finite_incidence)} "
                    "stochastic trajectories with non-finite incidence.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            stochastic_incidence = stochastic_incidence[finite_incidence]
        else:
            stochastic_incidence = np.empty((0, len(dates)))
        color = palette[pathogen_idx]
        if len(stochastic_incidence):
            _add_fit_collection(
                ax,
                dates,
                stochastic_incidence,
                color=color,
                alpha=_fit_alpha(n_simulations),
                label="Stochastic paths" if pathogen_idx == 0 else None,
            )
        ax.plot(
            dates,
            deterministic_incidence,
            color="black",
            linewidth=1,
            label="Median-parameter ODE" if pathogen_idx == 0 else None,
            zorder=3,
        )
        ax.axhline(0, color="grey", linewidth=0.4, zorder=0)
        x_end = dates[-1]
        if dates[0] == dates[-1]:
            x_end = x_end + pd.offsets.MonthBegin(1)
        ax.set_xlim(dates[0], x_end)
        ax.set_xticks(
            pd.to_datetime(
                [
                    "2016-01-01",
                    "2017-01-01",
                    "2018-01-01",
                    "2019-01-01",
                    "2020-01-01",
                    "2021-01-01",
                    "2022-01-01",
                    "2023-01-01",
                    "2024-01-01",
                    "2025-01-01",
                ]
            )
        )
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        if pathogen_idx % 3 == 0:
            ax.set_ylabel("Monthly incidence per 100,000")
        if pathogen_idx == 0:
            ax.legend(frameon=False, fontsize=7)

    figure.supxlabel("Date")
    return figure, axes


def _plot_total_fit_data(ax, controls):
    option1 = controls.option1
    return kpsc_proportion_positive_incidence_plot(
        ax,
        pathogen=controls.pathogen.full_name,
        aggregation="MS",
        factor=100000,
        annotations=False,
        definition="",
        label="Data",
        hosp=True,
        dedup=("dedup" in option1),
        dpx=("dpx" in option1),
        sac=("sac" in option1),
        improved_covid_exclusion=("cvx" in option1),
        title="",
        color="k",
        linewidth=1,
        zorder=3,
    )


def _total_fit_outputs(draw, NAG):
    def outputs(solution, params, key, overdispersion):
        return (
            draw(solution.ys, key, overdispersion),
            susceptibility(solution, params, NAG=NAG).sum(axis=1),
            calculate_population_size(solution.ys.T, NAG=NAG).sum(axis=1),
        )

    return outputs


def _draw_total_fit(
    ax,
    controls,
    color,
    dates,
    period,
    maxinc,
    drawn_paths,
    susceptibilities,
    populations,
    title_font_size,
    tick_font_size,
):
    fig = ax.figure
    pathogen = controls.pathogen.full_name
    _add_fit_collection(
        ax,
        dates,
        drawn_paths,
        color=color,
        alpha=_fit_alpha(len(drawn_paths)),
        label="Simulation",
    )
    maxi = np.percentile(np.nanmax(drawn_paths, axis=1), 95)
    mymax = np.maximum(maxi, maxinc)
    sus = susceptibilities / populations[0]
    sus = mymax * (1.18 + (sus - sus.mean(axis=1, keepdims=True)) * 1.7)
    _add_fit_collection(ax, period, sus, color="grey", alpha=0.01)
    ax.set_title(nice_names.get(pathogen, pathogen), fontsize=title_font_size)
    ax.set_xticks(
        pd.to_datetime(
            [
                "2016-01-01",
                "2017-01-01",
                "2018-01-01",
                "2019-01-01",
                "2020-01-01",
                "2021-01-01",
                "2022-01-01",
                "2023-01-01",
                "2024-01-01",
                "2025-01-01",
            ]
        )
    )
    ax.set_xticklabels(
        [
            "2016",
            "2017",
            "2018",
            "2019",
            "2020",
            "2021",
            "2022",
            "2023",
            "2024",
            "2025",
        ],
        fontsize=tick_font_size,
    )
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment("right")
        label.set_transform(
            label.get_transform()
            + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans)
        )
    ax.legend().set_visible(False)
    ax.tick_params(axis="y", labelsize=tick_font_size)
    ax.set_ylabel("")


def plot_fits_and_sus(
    axes,
    sources: FitSourceSet,
    points,
    state0,
    period,
    daily_hospitalization_rates,
    colors,
    NAG=7,
    n_samples=100,
    title_font_size=8,
    tick_font_size=8,
    betat=None,
    lhs=None,
):
    """Plot jitted monthly predictive draws with population susceptibility."""
    sources.validate_shared(
        "deduplicate",
        "exclude_duplicates",
        "improved_covid_exclusion",
        "school_age_children",
    )
    for pathogen_idx, source in enumerate(sources):
        ax = np.asarray(axes).flat[pathogen_idx]
        controls = source.controls
        print(
            f"Plotting fits and susceptibility: {controls.pathogen.full_name} "
            f"({pathogen_idx + 1}/{len(sources)}, {n_samples} samples)",
            flush=True,
        )
        maxinc = _plot_total_fit_data(ax, controls)
        dates, draw = _fit_incidence_drawer(
            points,
            *_fit_pathogen_data(controls, NAG),
            daily_hospitalization_rates,
            NAG,
            by_age=False,
        )
        results = _simulate_fit_samples(
            source,
            points,
            state0,
            NAG,
            n_samples,
            _total_fit_outputs(draw, NAG),
            betat=betat,
            lhs=lhs,
        )
        _draw_total_fit(
            ax,
            controls,
            colors[pathogen_idx],
            dates,
            period,
            maxinc,
            *results,
            title_font_size,
            tick_font_size,
        )


def plot_figure2_panels(
    axes_A,
    axes_B,
    axes_C,
    sources: FitSourceSet,
    points,
    state0,
    period,
    daily_hospitalization_rates,
    colors,
    AGE_GROUP_NAMES,
    AGE_GROUPS,
    NAG=7,
    n_samples=100,
    save_data=False,
    load_data=False,
    title_font_size=8,
    tick_font_size=8,
    betat=None,
    lhs=None,
):
    """Plot Figure 2 panels A-C from one shared set of posterior simulations.

    Equivalent to calling ``plot_fits_and_sus``, ``plot_fits`` and
    ``plot_susceptibility`` separately, but each pathogen's ODE is solved once.
    """
    sources.validate_shared(
        "deduplicate",
        "exclude_duplicates",
        "improved_covid_exclusion",
        "school_age_children",
    )
    axes_A = np.asarray(axes_A)
    axes_C = np.asarray(axes_C)
    for pathogen_idx, source in enumerate(sources):
        controls = source.controls
        print(
            f"Plotting Figure 2 panels: {controls.pathogen.full_name} "
            f"({pathogen_idx + 1}/{len(sources)}, {n_samples} samples)",
            flush=True,
        )
        ax_A = axes_A.flat[pathogen_idx]
        maxinc = _plot_total_fit_data(ax_A, controls)
        fit_data = _fit_pathogen_data(controls, NAG)
        dates, draw_total = _fit_incidence_drawer(
            points, *fit_data, daily_hospitalization_rates, NAG, by_age=False
        )
        _, draw_age = _fit_incidence_drawer(
            points, *fit_data, daily_hospitalization_rates, NAG, by_age=True
        )
        sus_dates, normalized_susceptibility = _susceptibility_normalizer(points, NAG)
        total_outputs = _total_fit_outputs(draw_total, NAG)

        def outputs(solution, params, key, overdispersion):
            return (
                total_outputs(solution, params, key, overdispersion),
                draw_age(solution.ys, key, overdispersion),
                normalized_susceptibility(solution, params),
            )

        total, age_paths, age_susceptibility = _simulate_fit_samples(
            source,
            points,
            state0,
            NAG,
            n_samples,
            outputs,
            save_data=save_data,
            load_data=load_data,
            betat=betat,
            lhs=lhs,
        )
        _draw_total_fit(
            ax_A,
            controls,
            colors[pathogen_idx],
            dates,
            period,
            maxinc,
            *total,
            title_font_size,
            tick_font_size,
        )
        _draw_age_fits(
            axes_B[:, pathogen_idx],
            controls,
            pathogen_idx,
            dates,
            age_paths,
            AGE_GROUP_NAMES,
            AGE_GROUPS,
            NAG,
            colors,
        )
        _draw_age_susceptibility(
            axes_C.flat[pathogen_idx],
            sus_dates,
            age_susceptibility,
            AGE_GROUP_NAMES,
            NAG,
        )


def plot_contact(ax, source: FitSource, points, NAG=7, n_samples=100):
    POINTS = points
    chain = _load_source_chain(source, prefix="")
    param_names, _ = parameters_names_bounds(source.controls, NAG=NAG)
    seasonality_idx = param_names.index("SEASONALITY")
    offset_idx = param_names.index("OFFSET")
    np.random.seed(260619)
    # choose n_samples random rows from chain
    random_indices = np.random.choice(chain.shape[0], size=n_samples, replace=False)
    random_samples = chain[random_indices, :]

    def get_forcing_and_cntct(x):
        _, cntct = x_to_params(x, source.controls, NAG=NAG, return_contact=True)
        seasonality = x[seasonality_idx]
        offset = x[offset_idx]
        forcing = 1 + seasonality * jnp.cos(
            2 * jnp.pi * ((POINTS - 274) / 365 - offset)
        )
        return forcing, cntct

    results = jax.jit(jax.vmap(get_forcing_and_cntct))(random_samples)
    for sample_i in range(n_samples):
        forcing, cntct = jax.tree_util.tree_map(lambda x: x[sample_i], results)
        ax.plot(POINTS, forcing, color="k", alpha=0.01, linewidth=0.5)
        ax.plot(
            POINTS, cntct[-len(POINTS) :], color="hotpink", alpha=0.01, linewidth=0.5
        )


def _susceptibility_normalizer(points, NAG):
    times = np.asarray(points)
    lockdown_t = date_to_t("2020-03-19")
    start_index = np.argmax(times > lockdown_t - 5 * 365)
    end_index = np.argmax(times > lockdown_t)
    if end_index <= start_index:
        raise ValueError("Susceptibility fits require a non-empty pre-lockdown period.")
    dates = pd.DatetimeIndex([t_to_date(t) for t in times])

    def normalized_susceptibility(solution, params):
        sus = susceptibility(solution, params, NAG=NAG)
        sus = sus / calculate_population_size(solution.ys.T, NAG=NAG)
        return sus / jnp.max(sus[start_index:end_index], axis=0)

    return dates, normalized_susceptibility


def _draw_age_susceptibility(ax, dates, susceptibilities, AGE_GROUP_NAMES, NAG):
    colors = colormaps.hsv(-0.02 + np.arange(NAG) / NAG)
    if NAG > 3:
        colors[3] = colormaps.hsv((3 / NAG) + 0.28 / NAG)
    for age_group_idx in range(NAG):
        _add_fit_collection(
            ax,
            dates,
            susceptibilities[:, :, age_group_idx],
            color=colors[age_group_idx],
            alpha=0.01,
            label=AGE_GROUP_NAMES[age_group_idx],
        )


def plot_susceptibility(
    ax,
    source: FitSource,
    points,
    state0,
    period,
    AGE_GROUP_NAMES,
    NAG=7,
    n_samples=100,
    load_data=False,
    betat=None,
    lhs=None,
):
    """Plot jitted age-specific susceptibility relative to its pre-lockdown peak."""
    print(
        f"Plotting age-specific susceptibility: {source.controls.pathogen.full_name} "
        f"({n_samples} samples)",
        flush=True,
    )
    dates, normalized_susceptibility = _susceptibility_normalizer(points, NAG)
    susceptibilities = _simulate_fit_samples(
        source,
        points,
        state0,
        NAG,
        n_samples,
        lambda solution, params, key, rho: normalized_susceptibility(solution, params),
        load_data=load_data,
        betat=betat,
        lhs=lhs,
    )
    _draw_age_susceptibility(ax, dates, susceptibilities, AGE_GROUP_NAMES, NAG)


def plot_mcmc_traces(
    axes,
    source: FitSource,
    NAG=7,
    n_walkers=32,
    plotted_prune=0,
    annotate=True,
    betat=None,
):
    chain = _load_source_chain(
        replace(source, prune=plotted_prune), prefix="", betat=betat
    )
    param_names, _ = parameters_names_bounds(source.controls, NAG=NAG)
    n_params = len(param_names)
    further_prune = source.prune - plotted_prune
    if annotate:
        n_iterations = chain.shape[0] // n_walkers
        chain_3d = chain.reshape(n_iterations, n_walkers, n_params)
        pruned_chain_3d = chain_3d[further_prune:]
        # calculate ensemble-aware autocorrelation time and ESS
        try:
            autocorr_times = emcee.autocorr.integrated_time(pruned_chain_3d, quiet=True)
            print("N/50:", (n_iterations - further_prune) / 50)
            print("Autocorrelation times:\n", autocorr_times)
        except emcee.autocorr.AutocorrError as error:
            autocorr_times = np.asarray(error.tau)
            print(
                "Warning: chain may be too short for reliable autocorrelation estimates."
            )
    for param_idx in range(n_params):
        ax = axes[param_idx]
        for walker_idx in range(n_walkers):
            ax.plot(chain[walker_idx::n_walkers, param_idx], alpha=0.7, linewidth=0.02)
        ax.set_title(
            math_names.get(param_names[param_idx], param_names[param_idx]), fontsize=8
        )
    for param_idx in range(n_params, len(axes)):
        axes[param_idx].axis("off")


def plot_mcmc_parameter_scatter(
    ax,
    source: FitSource,
    x_parameter,
    y_parameter,
    NAG=7,
    betat=None,
    n_samples=None,
    seed=260604,
):
    """Scatter two parameters from a fitted MCMC posterior."""
    chain = _load_source_chain(source, betat=betat)
    param_names, _ = parameters_names_bounds(source.controls, NAG=NAG)

    normalized_names = {name.replace("_", ""): name for name in param_names}
    x_name = normalized_names.get(x_parameter.replace("_", "").upper())
    y_name = normalized_names.get(y_parameter.replace("_", "").upper())
    if x_name is None or y_name is None:
        missing = [name for name, found in ((x_parameter, x_name), (y_parameter, y_name)) if found is None]
        raise ValueError(f"Unknown MCMC parameters: {', '.join(missing)}")

    x_values = chain[:, param_names.index(x_name)]
    y_values = chain[:, param_names.index(y_name)]
    if n_samples is not None and n_samples < len(chain):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(chain), size=n_samples, replace=False)
        x_values = x_values[indices]
        y_values = y_values[indices]

    ax.scatter(
        x_values,
        y_values,
        s=3,
        alpha=0.12,
        color="#648FFF",
        edgecolors="none",
        rasterized=True,
    )
    ax.set_xlabel(math_names.get(x_name, x_name))
    ax.set_ylabel(math_names.get(y_name, y_name))
    ax.set_title(
        f"{source.controls.pathogen.full_name}: "
        f"{nice_parameter_names.get(x_name, x_name)} vs "
        f"{nice_parameter_names.get(y_name, y_name)}"
    )


def plot_mcmc_corner(source: FitSource, filename=None, NAG=7, betat=None):
    controls = source.controls
    pathogen, lockdown, option1, option2 = controls.legacy_options()
    seed = source.seed
    chain = _load_source_chain(source, prefix="", betat=betat)
    param_names, _ = parameters_names_bounds(controls, NAG=NAG)
    n_params = len(param_names)
    fig = plt.figure(figsize=(6.5, 6.5))
    labels = [math_names.get(name, name) for name in param_names]
    # 1. Adjust global matplotlib font sizes for dense grids
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.labelsize"] = 8
    plt.rcParams["xtick.labelsize"] = 8
    plt.rcParams["ytick.labelsize"] = 8
    # 2. Build the compact corner plot
    fig = corner.corner(
        chain,
        labels=labels,
        show_titles=False,  # TURN OFF titles (saves massive vertical space)
        max_n_ticks=0,  # Restrict to 2 ticks per axis to avoid overlap
        labelpad=0.05,  # Pull labels closer to the axes
        plot_datapoints=False,  # Remove noisy scatter points in the tails
        plot_density=False,  # Turn off background shading dots
        fill_contours=True,  # Filled contours render much cleaner when small
        smooth=1.0,  # Smooth out jagged MCMC contours
        contour_kwargs={"linewidths": 0.4},
        levels=(0.68, 0.95),  # Standard 1-sigma and 2-sigma contours
        color="k",
        fig=fig,
    )
    # Annotate each two-parameter panel with its Pearson correlation.
    axes = np.asarray(fig.axes).reshape((n_params, n_params))
    for row in range(1, n_params):
        for col in range(row):
            correlation = np.corrcoef(chain[:, col], chain[:, row])[0, 1]
            axes[row, col].text(
                0.05,
                0.95,
                f"{correlation:.2f}",
                transform=axes[row, col].transAxes,
                ha="left",
                va="top",
                fontsize=7,
                color="r",
            )
    # Adjust spacing between subplots
    fig.subplots_adjust(hspace=0.05, wspace=0.05)
    # add title
    fig.suptitle(f"{nice_names.get(pathogen, pathogen)}", fontsize=10)
    if filename is None:
        filename = (
            f"Figures/mcmc_corner_{pathogen}_{lockdown}_{option1}_{option2}_{seed}.pdf"
        )
    plt.savefig(filename, bbox_inches="tight")
    plt.close(fig)


def get_srel1_from_constrained_immunity(
    extra_immunity, first_immunity, first_dis_inf_factor
):
    srel, _ = constrained_immunity(extra_immunity, first_immunity, first_dis_inf_factor)
    return srel[1]


def plot_r0_vs_first_immunity(
    axes, source: FitSource, color, r0_base=15.24, NAG=7, n_samples=10000
):
    pathogen = source.controls.pathogen.full_name
    chain = _load_source_chain(source, prefix="")
    # randomly sample n_samples rows from chain
    np.random.seed(260604)
    random_indices = np.random.choice(chain.shape[0], size=n_samples, replace=False)
    chain = chain[random_indices, :]
    param_names, _ = parameters_names_bounds(source.controls, NAG=NAG)
    beta_idx = param_names.index("BETA")
    beta_values = chain[:, beta_idx]
    if "Influenza" in pathogen:
        eidx = param_names.index("EXTRA_IMMUNITY")
        fidx = param_names.index("FIRST_IMMUNITY")
        fdifdx = param_names.index("FIRST_DIS_INF_FACTOR")
        srel1_samples = jax.jit(jax.vmap(get_srel1_from_constrained_immunity))(
            chain[:, eidx], chain[:, fidx], chain[:, fdifdx]
        )
    else:
        srel1_idx = param_names.index("S_REL1")
        srel1_samples = chain[:, srel1_idx]
    r0_values = (
        r0_base * beta_values * (3.0 + 1.9 * (pathogen in ["RSV", "Metapneumovirus"]))
    )
    immunity_values = 1 - srel1_samples
    axes.scatter(
        r0_values,
        immunity_values,
        alpha=1,
        color=color,
        s=np.sqrt(1 / n_samples) / 4,
        linewidths=0,
        rasterized=True,
    )
    return r0_values, immunity_values


def plot_r0_vs_population_immunity(
    axes,
    source: FitSource,
    color,
    points,
    state0,
    r0_base=15.24,
    NAG=7,
    n_samples=400,
    summary="mean",
):
    POINTS, STATE0 = points, state0
    pathogen = source.controls.pathogen.full_name
    chain = _load_source_chain(source, prefix="")
    np.random.seed(260604)
    # choose n_samples random rows from chain
    random_indices = np.random.choice(chain.shape[0], size=n_samples, replace=False)
    random_samples = chain[random_indices, :]
    from likelihood import run_simulation

    t_key = date_to_t("2020-01-01")

    def run_sims(x):
        params = x_to_params(x, source.controls, NAG=NAG)
        solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
        values = solution.ys.T
        pop_size_by_age = calculate_population_size(values, NAG=NAG)

        shaped_solution = solution.ys.T[1:, :].reshape((2 * N_S + 1, NAG, -1))
        susceptible = shaped_solution[0 : 2 * N_S : 2, :, :]

        S_REL = params.s_rel
        # avg_srel = jnp.sum(S_REL[:, None, None] * susceptible)/jnp.sum(susceptible)
        avg_srel = jnp.sum(S_REL[:, None, None] * susceptible, axis=(0, 1)) / jnp.sum(
            pop_size_by_age, axis=1
        )
        if summary == "mean":
            summary_srel = jnp.mean(avg_srel[:t_key])
        elif summary == "min":
            summary_srel = jnp.min(avg_srel[:t_key])
        elif summary == "max":
            summary_srel = jnp.max(avg_srel[:t_key])
        return summary_srel

    weighted_pre2020_srel_samples = jax.jit(jax.vmap(run_sims))(random_samples)
    r0_values = (
        r0_base
        * random_samples[:, 0]
        * (3.0 + 1.9 * (pathogen in ["RSV", "Metapneumovirus"]))
    )
    immunity_values = 1 - weighted_pre2020_srel_samples
    axes.scatter(
        r0_values,
        immunity_values,
        alpha=1,
        color=color,
        s=np.sqrt(1 / n_samples),
        linewidths=0,
        rasterized=True,
    )
    return r0_values, immunity_values


def plot_odr_best_fit(
    ax, r0_values_by_pathogen, immunity_values_by_pathogen, n_iterations=10000
):
    from scipy import odr

    def immunity_func(B, x):
        return 1 / (1 + np.exp(-B[0])) * (B[2] - (1 / x) ** B[1])

    linear_model = odr.Model(immunity_func)

    mult_samples = np.zeros(n_iterations)
    exponent_samples = np.zeros(n_iterations)
    shape_samples = np.zeros(n_iterations)

    # Create a dense x-grid for plotting
    x_grid = np.linspace(
        1.0,
        np.max([np.max(r0_values) for r0_values in r0_values_by_pathogen.values()]),
        10000,
    )
    x_grid_transformed = x_grid

    # We will store the evaluated y-values for each sampled line here
    y_lines = np.zeros((n_iterations, len(x_grid)))
    y_predictions = np.zeros((n_iterations, len(x_grid)))

    for i in range(n_iterations):
        r0_draws = []
        srel1_draws = []

        # Draw exactly one (R0, Immunity) pair from each pathogen's joint posterior
        for pathogen in r0_values_by_pathogen.keys():
            sample_idx = np.random.choice(len(r0_values_by_pathogen[pathogen]))
            r0_draws.append(r0_values_by_pathogen[pathogen][sample_idx])
            srel1_draws.append(immunity_values_by_pathogen[pathogen][sample_idx])

        # Transform x-data
        x_data = np.array(r0_draws)
        y_data = np.array(srel1_draws)

        # 2. Run Orthogonal Distance Regression
        # We don't need to pass weights (wd, we) here because the Monte Carlo
        # sampling process itself naturally weights the parameter space!
        data = odr.Data(x_data, y_data)

        # Provide a rough initial guess for the solver (scale=1.0, exponent=1.0, shape=1.0)
        myodr = odr.ODR(data, linear_model, beta0=[1.0, 1.0, 1.0])
        output = myodr.run()

        # Extract optimized scale and intercept
        mult_samples[i] = output.beta[0]
        exponent_samples[i] = output.beta[1]
        shape_samples[i] = output.beta[2]

        # Evaluate the line on our plotting grid
        y_lines[i, :] = (
            1
            / (1 + np.exp(-mult_samples[i]))
            * (shape_samples[i] - (1 / x_grid_transformed) ** exponent_samples[i])
        )

        res_sd = output.res_var**0.5
        y_predictions[i, :] = y_lines[i, :] + np.random.normal(
            0, res_sd, size=len(x_grid)
        )
    print(
        f"ODR scale: {np.median(1 / (1 + np.exp(-mult_samples))):.4f} (95% CI: {1 / (1 + np.exp(-np.percentile(mult_samples, 97.5))):.4f} - {1 / (1 + np.exp(-np.percentile(mult_samples, 2.5))):.4f})"
        f", exponent: {np.median(exponent_samples):.4f} (95% CI: {np.percentile(exponent_samples, 2.5):.4f} - {np.percentile(exponent_samples, 97.5):.4f})"
        f", shape: {np.median(shape_samples):.4f} (95% CI: {np.percentile(shape_samples, 2.5):.4f} - {np.percentile(shape_samples, 97.5):.4f})"
    )
    # # plot line of best fit with confidence interval from bootstrap
    y_median = np.median(y_lines, axis=0)
    y_lower = np.percentile(y_predictions, 2.5, axis=0)
    y_upper = np.percentile(y_predictions, 97.5, axis=0)
    # Filter out x values where the predictions go completely out of bounds (below 0 or above 1)
    valid_mask = (y_median >= 0) & (y_median <= 1)
    x_plot = x_grid[valid_mask]
    y_median_plot = y_median[valid_mask]
    # Also ensure bounds are valid for the fill_between
    y_lower_fill = np.clip(y_lower, 0, 1)
    y_upper_fill = np.clip(y_upper, 0, 1)
    ax.plot(
        x_plot,
        y_median_plot,
        color="grey",
        linestyle="-",
        label="ODR Best fit",
        zorder=0,
    )
    ax.fill_between(
        x_grid,
        y_lower_fill,
        y_upper_fill,
        color="k",
        linewidths=0,
        alpha=0.1,
        label="95% CI",
        zorder=0,
    )


def plot_heatmaps_and_best_fit(
    fig,
    sources: FitSourceSet,
    colors,
    run_save_path,
    good_simulations,
    r0_base,
    NAG=7,
    fit_line=True,
):
    from sim_grid import generate_2d_heatmap_plot, median_source_parameters

    sources.validate_distinct_pathogens()
    label_parameters = median_source_parameters(good_simulations, NAG=NAG)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.6)
    fit_ax = fig.add_subplot(gs[0, :])
    axes_hm = [fig.add_subplot(gs[1, i]) for i in range(3)]
    generate_2d_heatmap_plot(
        axes_hm[0],
        run_save_path,
        good_simulations,
        NAG=NAG,
        p1=0,
        p2=8,
        outcome="suppression_length",
        cbar=True,
        r0_base=r0_base,
        label_parameters=label_parameters,
    )
    generate_2d_heatmap_plot(
        axes_hm[1],
        run_save_path,
        good_simulations,
        NAG=NAG,
        p1=0,
        p2=8,
        outcome="infectors_in_group_0123",
        cbar=True,
        r0_base=r0_base,
        label_parameters=label_parameters,
    )
    generate_2d_heatmap_plot(
        axes_hm[2],
        run_save_path,
        good_simulations,
        NAG=NAG,
        p1=0,
        p2=8,
        outcome="excess_susceptibility",
        cbar=True,
        r0_base=r0_base,
        label_parameters=label_parameters,
    )
    # generate_2d_heatmap_plot(axes_hm[2], run_save_path, good_simulations, NAG=NAG, p1=0, p2=8, outcome="infectors_in_group_6", cbar=True, r0_base=r0_base)
    for ax in axes_hm:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
        ax.set_xticklabels([1, 2, 3, 4, 5, 6, 7])
    axes_hm[1].set_ylabel("")
    axes_hm[1].set_yticklabels([])
    axes_hm[2].set_ylabel("")
    axes_hm[2].set_yticklabels([])
    axes_hm[0].set_xlabel("")
    axes_hm[1].set_xlabel("Basic reproduction number (log scale)")
    axes_hm[2].set_xlabel("")
    axes_hm[0].set_title("Suppression duration\n(months)", fontsize=8)
    axes_hm[1].set_title("Proportion of infections\nfrom under 18s", fontsize=8)
    axes_hm[2].set_title("Maximum excess\nsusceptibility", fontsize=8)

    colorbar_axes = [
        c for c in fig.axes if c not in [axes_hm[0], axes_hm[1], axes_hm[2], fit_ax]
    ]
    if len(colorbar_axes) >= 3:
        colorbar_axes[0].set_ylabel("")
        colorbar_axes[1].set_ylabel("")
        colorbar_axes[2].set_ylabel("")

    r0_values_by_pathogen = {}
    immunity_values_by_pathogen = {}
    for source, color in zip(sources, colors):
        pathogen = source.controls.pathogen.full_name
        print(f"plotting parameter scatter for {pathogen}...")
        r0_values, immunity_values = plot_r0_vs_first_immunity(
            fit_ax, source, color, r0_base=r0_base, NAG=NAG
        )
        r0_values_by_pathogen[pathogen] = r0_values
        immunity_values_by_pathogen[pathogen] = immunity_values
    if fit_line:
        plot_odr_best_fit(
            fit_ax,
            r0_values_by_pathogen,
            immunity_values_by_pathogen,
            n_iterations=10000,
        )
    else:
        x = np.linspace(1, 12, 100)
        y = 1 - 1 / x
        fit_ax.plot(x, y, color="k", linewidth=0.5, zorder=0)
        # label with "1 - 1/R0" in the middle of the line
        fit_ax.text(
            3.5,
            1 - 1 / 3.5,
            r"$\iota_1 = 1 - \frac{1}{R_0}$",
            rotation=0,
            fontsize=11,
            color="k",
            ha="right",
            va="bottom",
            zorder=1,
        )
    # build custom legend with colored squares
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=color, markersize=8)
        for color in colors
    ]
    labels = [
        nice_names.get(
            source.controls.pathogen.full_name, source.controls.pathogen.full_name
        )
        for source in sources
    ]
    fit_ax.legend(handles, labels, frameon=False, fontsize=6, loc="lower right", ncol=2)
    fit_ax.set_xscale("log")
    fit_ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    fit_ax.set_xticklabels([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    fit_ax.set_xlim(1, 12)
    fit_ax.set_ylim(0, 0.95)
    fit_ax.set_xlabel("Basic reproduction number (log scale)")
    fit_ax.set_ylabel("Immunity from first infection")

    # add big letter "A" to first row, "B" to second row
    axes_hm[0].text(
        -0.5, 1.1, "B", transform=axes_hm[0].transAxes, fontsize=16, fontweight="bold"
    )
    fit_ax.text(
        -0.12, 1.05, "A", transform=fit_ax.transAxes, fontsize=16, fontweight="bold"
    )


## MCMC comparison functions
def calculate_precision_ratio(
    chain1, chain2, param_names1, param_names2, select_param_names
):
    idxs1 = [param_names1.index(name) for name in select_param_names]
    idxs2 = [param_names2.index(name) for name in select_param_names]
    var1 = np.var(chain1[:, idxs1], axis=0)
    var2 = np.var(chain2[:, idxs2], axis=0)
    return var1 / var2


def calculate_log_det_ratio(
    chain1, chain2, param_names1, param_names2, select_param_names
):
    idxs1 = [param_names1.index(name) for name in select_param_names]
    idxs2 = [param_names2.index(name) for name in select_param_names]
    cov1 = np.cov(chain1[:, idxs1].T)
    cov2 = np.cov(chain2[:, idxs2].T)
    log_det1 = np.linalg.slogdet(cov1)[1]
    log_det2 = np.linalg.slogdet(cov2)[1]
    return log_det1 - log_det2


# find kl divergence using k nearest neighbors method
def calculate_kl_divergence(
    chain1, chain2, param_names1, param_names2, select_param_names, k=5
):
    from sklearn.neighbors import NearestNeighbors

    idxs1 = [param_names1.index(name) for name in select_param_names]
    idxs2 = [param_names2.index(name) for name in select_param_names]
    data1 = chain1[:, idxs1]
    data2 = chain2[:, idxs2]
    n1, d = data1.shape
    n2, _ = data2.shape
    # Fit nearest neighbors on both datasets
    nn1 = NearestNeighbors(n_neighbors=k + 1).fit(data1)
    nn2 = NearestNeighbors(n_neighbors=k).fit(data2)
    # Find distances to k nearest neighbors in both datasets
    dist1, _ = nn1.kneighbors(data1)
    dist2, _ = nn2.kneighbors(data1)
    # Exclude the point itself in the distance calculation for data1
    dist1 = dist1[:, 1:]
    # Calculate KL divergence using the formula from Perez-Cruz (2008)
    kl_div = (d / n1) * np.sum(np.log(dist2[:, -1] / dist1[:, -1])) + np.log(
        n2 / (n1 - 1)
    )
    return kl_div


def compare_mcmc_chains(chain1, chain2, param_names1, param_names2, select_param_names):
    precision_ratio = calculate_precision_ratio(
        chain1, chain2, param_names1, param_names2, select_param_names
    )
    log_det_ratio = calculate_log_det_ratio(
        chain1, chain2, param_names1, param_names2, select_param_names
    )
    kl_divergence = calculate_kl_divergence(
        chain1, chain2, param_names1, param_names2, select_param_names
    )
    print(
        f"Precision ratios: {np.array2string(precision_ratio, formatter={'float_kind': lambda x: f'{x:.2g}'})}"
    )
    print(f"Log determinant ratio: {log_det_ratio:.4f}")
    print(f"KL divergence: {kl_divergence:.4f}")


import seaborn as sns

math_names = {
    "BETA": r"$\beta$",
    "SEASONALITY": r"$A$",
    "OFFSET": r"$\theta$",
    "WANE2": r"$w_{2}$",
    "S_REL1": r"$\sigma_{2}$",
    "S_REL2": r"$\sigma_{3} / \sigma_{2}$",
    "D_REL1": r"$\phi_{2}$",
    "D_REL2": r"$\phi_{3} / \phi_{2}$",
    "EXTRA_IMMUNITY": r"$x$",
    "FIRST_IMMUNITY": r"$y$",
    "FIRST_DIS_INF_FACTOR": r"$z$",
    "F1": r"$f$",
    "R1": r"$r$",
    "AGE_OBS_1": r"$\psi_{\text{<3m}}$",
    "AGE_OBS_2": r"$\psi_{\text{3–11m}}$",
    "AGE_OBS_3": r"$\psi_{\text{1–4y}}$",
    "AGE_OBS_4": r"$\psi_{\text{5–17y}}$",
    "AGE_OBS_5": r"$\psi_{\text{18–39y}}$",
    "AGE_OBS_6": r"$\psi_{\text{40–64y}}$",
    "AGE_OBS_7": r"$\psi_{\text{≥65y}}$",
}

nice_parameter_names = {
    "BETA": "transmission strength",
    "SEASONALITY": "seasonal forcing amplitude",
    "OFFSET": "seasonal forcing phase",
    "WANE2": "waning rate",
    "S_REL1": "susceptibility after first infection",
    "S_REL2": "susceptibility after second infection",
    "D_REL1": "susceptibility to disease after first infection",
    "D_REL2": "susceptibility to disease after second infection",
    "EXTRA_IMMUNITY": r"$x$",
    "FIRST_IMMUNITY": r"$y$",
    "FIRST_DIS_INF_FACTOR": r"$z$",
    "F1": "NPI sensitivity",
    "R1": "NPI relaxation rate",
    "AGE_OBS_1": "disease susceptibility <3m",
    "AGE_OBS_2": "disease susceptibility 3–11m",
    "AGE_OBS_3": "disease susceptibility 1–4y",
    "AGE_OBS_4": "disease susceptibility 5–17y",
    "AGE_OBS_5": "disease susceptibility 18–39y",
    "AGE_OBS_6": "disease susceptibility 40–64y",
    "AGE_OBS_7": "disease susceptibility ≥65y",
}


def plot_correlation_matrix_difference(
    ax, chain1, chain2, param_names1, param_names2, select_param_names, cbar=True
):
    idxs1 = [param_names1.index(name) for name in select_param_names]
    idxs2 = [param_names2.index(name) for name in select_param_names]
    data1 = chain1[:, idxs1]
    data2 = chain2[:, idxs2]
    corr1 = np.corrcoef(data1, rowvar=False)
    corr2 = np.corrcoef(data2, rowvar=False)
    corr_diff = np.sqrt(corr2**2) - np.sqrt(corr1**2)
    std1 = np.std(data1, axis=0)
    std2 = np.std(data2, axis=0)
    std_diff = (std2 - std1) / std1
    # set corr_diff diagonal to std_diff
    np.fill_diagonal(corr_diff, std_diff)
    # set upper triangle to NA
    corr_diff[np.triu_indices_from(corr_diff, k=1)] = np.nan
    param_math_names = [math_names[name] for name in select_param_names]
    sns.heatmap(
        corr_diff,
        xticklabels=param_math_names,
        yticklabels=param_math_names,
        center=0,
        cmap="bwr",
        ax=ax,
        vmin=-1.05,
        vmax=1.05,
        cbar=cbar,
    )
    # for diagonal elements that are greater than 1, add text to their right with the value of the std_diff
    for i in range(len(select_param_names)):
        if std_diff[i] > 1.05 or std_diff[i] < -1.05:
            ax.text(
                i + 1,
                i + 1,
                f"{std_diff[i]:.2f}",
                color="black",
                ha="left",
                va="bottom",
                fontsize=6,
            )
    # print the change in the frobenius norm of the correlation matrix
    # set diagonal to 0 for this calculation
    np.fill_diagonal(corr1, 0)
    np.fill_diagonal(corr2, 0)
    frob_norm1 = np.linalg.norm(corr1, "fro")
    frob_norm2 = np.linalg.norm(corr2, "fro")
    print(f"Frobenius norms: {frob_norm1:.4f}, {frob_norm2:.4f}")
    print(
        f"Proportional change in Frobenius norm: {(frob_norm2 - frob_norm1) / frob_norm1:.4f}"
    )
    return (frob_norm2 - frob_norm1) / frob_norm1


def plot_immunity_cascade(
    axes,
    sources: FitSourceSet,
    points,
    state0,
    AGE_GROUP_NAMES,
    NAG=7,
    n_samples=100,
    save_data=False,
    kpsc_incidence=True,
):
    POINTS, STATE0 = points, state0
    aggregation = "MS"
    agg_factor = 30.44
    factor = 100000
    for pathogen_idx, source in enumerate(sources):
        controls = source.controls
        pathogen, option1 = controls.pathogen.full_name, controls.option1
        print(f"Plotting immunity cascade for {pathogen}...")
        ax = axes[pathogen_idx, :]
        _, _, _, p_time_to_obs, data_full = pathogen_parameters(
            pathogen,
            import_multiplier=1e-9,
            incidence_data=False,
            hosp=True,
            NAG=NAG,
            dedup=("dedup" in option1),
            dpx=("dpx" in option1),
            sac=("sac" in option1),
            improved_covid_exclusion=("cvx" in option1),
        )
        chain = _load_source_chain(source, prefix="")
        np.random.seed(260604)
        # choose n_samples random rows from chain
        random_indices = np.random.choice(chain.shape[0], size=n_samples, replace=False)
        random_samples = chain[random_indices, :]
        from likelihood import run_simulation

        t_key = date_to_t("2020-01-01")

        def run_sims(x):
            params = x_to_params(x, controls, NAG=NAG)
            solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)

            values = solution.ys.T
            trajectory = jnp.diff(values[-NAG:, :], axis=1).T
            p_time_to_obs_flipped = jnp.flip(p_time_to_obs.flatten())

            def obs_convolution(x):
                return jnp.convolve(x, p_time_to_obs_flipped, mode="same")

            obs = jax.vmap(obs_convolution, in_axes=1, out_axes=1)(trajectory)
            obs = jax.nn.softplus(obs * 100) / 100
            pop_size_by_age = calculate_population_size(values, NAG=NAG)
            obs = factor * obs / pop_size_by_age[1:, :]
            avg_pre2020_expected_obs = jnp.mean(obs[POINTS[1:] < t_key], axis=0)

            shaped_solution = solution.ys.T[1:, :].reshape((2 * N_S + 1, NAG, -1))
            susceptible = shaped_solution[0 : 2 * N_S : 2, :, :]

            D_REL = params.p_obs
            avg_drel = jnp.sum(D_REL[:, None, None] * susceptible, axis=0) / jnp.sum(
                susceptible, axis=0
            )
            avg_pre2020_drel = jnp.mean(avg_drel[:, POINTS < t_key], axis=1)

            S_REL = params.s_rel
            avg_srel = jnp.sum(S_REL[:, None, None] * susceptible, axis=0) / jnp.sum(
                susceptible, axis=0
            )
            avg_pre2020_srel = jnp.mean(avg_srel[:, POINTS < t_key], axis=1)

            OBS_AGE = params.obs_age
            scaled_obs_age = OBS_AGE / jnp.max(OBS_AGE)

            multiplier_stack = jnp.stack(
                [
                    avg_pre2020_expected_obs,
                    1 / scaled_obs_age,
                    1 / (scaled_obs_age * avg_pre2020_drel),
                    1 / (scaled_obs_age * avg_pre2020_drel * avg_pre2020_srel),
                ]
            )
            return multiplier_stack

        multiplier_stacks = jax.jit(jax.vmap(run_sims))(random_samples)
        if kpsc_incidence:
            incidence = calculate_proportion_positive_incidence(
                pathogen,
                aggregation=aggregation,
                window_size=1,
                weighting_factor=0,
                sum_age_groups=False,
                save_counts=False,
                pp_only=False,
                hosp=True,
                NAG=NAG,
                detrend=False,
                dedup=("dedup" in option1),
                dpx=("dpx" in option1),
                sac=("sac" in option1),
                improved_covid_exclusion=("cvx" in option1),
            )
            avg_pre2020_incidence = (
                incidence.iloc[incidence.index < pd.to_datetime("2020-01-01")]
                .mean(axis=0)
                .values
            )
            avg_pre2020_incidence *= factor
        else:
            avg_pre2020_incidence = multiplier_stacks[:, 0, :].T
        ymax = 0
        ymin = 0
        for age_group_idx, age_group_name in enumerate(AGE_GROUP_NAMES):
            xs = jnp.array([4, 2.5, 1.75, 1])
            x_values = jnp.repeat(xs[None, :], n_samples, axis=0)
            cascade_multipliers = multiplier_stacks[:, :, age_group_idx]
            if kpsc_incidence:
                cascade = cascade_multipliers.at[:, 1:].set(
                    cascade_multipliers[:, 1:] * avg_pre2020_incidence[age_group_idx]
                )
                cascade = cascade.at[:, 0].set(avg_pre2020_incidence[age_group_idx])
            else:
                cascade = cascade_multipliers.at[:, 1:].set(
                    cascade_multipliers[:, 1:] * cascade_multipliers[:, 0:1]
                )
            cascade = jnp.log(cascade)
            segments = jnp.stack([x_values, cascade], axis=-1)
            lc = LineCollection(
                segments,
                alpha=0.01,
                linewidths=0.5,
                color=hsv_colors[age_group_idx],
                zorder=0,
            )
            # plot median and iqr at each stage of the cascade
            median_cascade = jnp.median(cascade, axis=0)
            q1_cascade = jnp.percentile(cascade, 25, axis=0)
            q3_cascade = jnp.percentile(cascade, 75, axis=0)
            ax[age_group_idx].scatter(
                xs, median_cascade, color="k", label="Median", s=4, marker="_", zorder=2
            )
            for i in range(4):
                ax[age_group_idx].plot(
                    [xs[i], xs[i]],
                    [q1_cascade[i], q3_cascade[i]],
                    color="k",
                    linewidth=1,
                    zorder=2,
                )
            ax[age_group_idx].add_collection(lc)
            ax[age_group_idx].set_xticks(xs)
            ax[age_group_idx].set_xticklabels([])
            ymax = max(ymax, jnp.percentile(cascade, 90))
            ymin = min(ymin, jnp.percentile(cascade, 10))
            if age_group_idx == 0:
                ax[age_group_idx].set_ylabel(short_names.get(pathogen, pathogen))
            else:
                ax[age_group_idx].set_ylabel("")
                ax[age_group_idx].spines["left"].set_visible(False)
                ax[age_group_idx].set_yticks([])
            if pathogen_idx == 0:
                ax[age_group_idx].set_title(age_group_name)
            ax[age_group_idx].spines["top"].set_visible(False)
            ax[age_group_idx].spines["right"].set_visible(False)
            ax[age_group_idx].set_xlim(0.5, 4.5)
        for age_group_idx in range(len(AGE_GROUP_NAMES)):
            ax[age_group_idx].set_ylim(ymin * 1.1, ymax * 1.1)
        ax[0].set_yticks([np.log(1), np.log(10), np.log(100)])
        ax[0].set_yticklabels([1, 10, 100])


def plot_data_totals(axes, AGE_GROUP_NAMES, aggregation="MS"):
    # load hospitalization counts
    daily_hospitalization_counts = pd.read_csv(
        "Data/Processed/KPSC_ARI_nonCOVID_hospitalizations_by_day_age_group_sac_dpx_cvx.csv",
        index_col=0,
        parse_dates=True,
    )
    # load test counts
    daily_test_counts = pd.read_csv(
        "Data/Processed/KPSC_ARI_hospitalized_pathogen_panel_test_counts_by_hosp_day_pathogen_age_group_sac_dpx_cvx.csv",
        index_col=0,
        parse_dates=True,
    )
    # filter test counts to just one pathogen (RSV) and just total counts
    daily_test_counts = daily_test_counts[daily_test_counts["pathogen"] == "RSV"]
    daily_test_counts = daily_test_counts[daily_test_counts["result_type"] == "Total"]
    num_groups = len(AGE_GROUP_NAMES)
    for i, age_group in enumerate(AGE_GROUP_NAMES):
        age_group_data = daily_test_counts[daily_test_counts["age_group"] == age_group]
        age_group_data = age_group_data.sort_index()
        total_tests = age_group_data.groupby("Hospitalization date")["count"].sum()
        hosp_counts = daily_hospitalization_counts[age_group]
        hosp_counts = hosp_counts[hosp_counts.index < pd.Timestamp("2025-05-01")]
        # Aggregate to monthly data
        hosp_agg = hosp_counts.resample(aggregation).sum()
        test_agg = total_tests.resample(aggregation).sum()
        # Create mask for missing data period
        gap_start = pd.Timestamp("2024-05-01")
        gap_end = pd.Timestamp("2024-10-01")
        axes[i // 2, i % 2].plot(
            hosp_agg.index[(hosp_agg.index < gap_start)],
            hosp_agg.values[(hosp_agg.index < gap_start)],
            color="silver",
            label="Hospitalizations",
            linewidth=1.5,
        )
        axes[i // 2, i % 2].plot(
            test_agg.index[(test_agg.index < gap_start)],
            test_agg.values[(test_agg.index < gap_start)],
            color="k",
            label="Panel tests",
            linewidth=1.5,
        )
        axes[i // 2, i % 2].plot(
            hosp_agg.index[(hosp_agg.index >= gap_end)],
            hosp_agg.values[(hosp_agg.index >= gap_end)],
            color="silver",
            label="Hospitalizations",
            linewidth=1.5,
        )
        axes[i // 2, i % 2].plot(
            test_agg.index[(test_agg.index >= gap_end)],
            test_agg.values[(test_agg.index >= gap_end)],
            color="k",
            label="Panel tests",
            linewidth=1.5,
        )
        axes[i // 2, i % 2].set_title(age_group)
        if i < 5:
            axes[i // 2, i % 2].set_xticklabels([])
            axes[i // 2, i % 2].set_xlabel("")
        else:
            # set x-axis tick lable font size to 6
            axes[i // 2, i % 2].tick_params(axis="x", labelsize=6)
            axes[i // 2, i % 2].set_xlabel("Date")
        if i % 2 == 0:
            axes[i // 2, i % 2].set_ylabel("Counts")
    axes[-1, -1].axis("off")
    legend_handles = [
        plt.Line2D(
            [0], [0], color="silver", label="ARI hospitalizations", linewidth=1.5
        ),
        plt.Line2D([0], [0], color="k", label="Panel tests", linewidth=1.5),
    ]
    axes[-1, -1].legend(handles=legend_handles, fontsize=6, loc="center", frameon=False)


import jax
import numpy as np
from utils import consistent_x_from_DE


def print_parameter_table(sources: FitSourceSet, r0_base, NAG=7, betat=None):
    sources.validate_distinct_pathogens()
    sources.validate_shared("lockdown")
    param_table = pd.DataFrame(columns=["Pathogen", "Value"])
    lockdown = sources[0].controls.lockdown
    if lockdown != "Default":
        base_parameter_names = [
            "b",
            "A",
            "t",
            "f",
            "r",
            "w",
            "s2",
            "s3/s2",
            "ph2",
            "ph3/ph2",
            "ps1",
            "ps2",
            "ps3",
            "ps4",
            "ps5",
            "ps6",
            "ps7",
            "rh",
        ]
        parameter_indices = [
            2,
            3,
            4,
            12,
            13,
            6,
            7,
            8,
            9,
            10,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
        ]
    else:
        base_parameter_names = [
            "b",
            "A",
            "t",
            "w",
            "s2",
            "s3/s2",
            "ph2",
            "ph3/ph2",
            "ps1",
            "ps2",
            "ps3",
            "ps4",
            "ps5",
            "ps6",
            "ps7",
            "rh",
        ]
        parameter_indices = [2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19]

    # Position 'h' right before the 'ps' parameters
    ps1_idx = base_parameter_names.index("ps1")
    parameter_names = (
        base_parameter_names[:ps1_idx] + ["h"] + base_parameter_names[ps1_idx:]
    )

    print(len(parameter_names), len(parameter_names))

    for source in sources:
        pathogen = source.controls.pathogen.full_name
        chain = _load_source_chain(source, prefix="", betat=betat)
        consistent_xs = jax.vmap(
            lambda x: consistent_x_from_DE(
                source.controls, seed=source.seed, NAG=NAG, x_DE=x
            )
        )(chain)
        print(consistent_xs.shape)

        R0 = consistent_xs[:, 2] * r0_base / consistent_xs[:, 0]
        print(np.median(R0), np.percentile(R0, 2.5), np.percentile(R0, 97.5))

        SREL2 = consistent_xs[:, 8] * consistent_xs[:, 7]
        print(np.median(SREL2), np.percentile(SREL2, 2.5), np.percentile(SREL2, 97.5))

        DREL2 = consistent_xs[:, 10] * consistent_xs[:, 9]
        print(np.median(DREL2), np.percentile(DREL2, 2.5), np.percentile(DREL2, 97.5))

        # Extract base parameters from the chain
        consistent_xs = np.array(consistent_xs)[:, parameter_indices]

        # Identify column positions of all 'ps' parameters
        ps_indices = [
            i for i, name in enumerate(base_parameter_names) if name.startswith("ps")
        ]

        # Calculate 'h' (maximum value across all samples and all ps parameters for this pathogen)
        h_val = np.max(consistent_xs[:, ps_indices])

        # Rescale the ps parameters as a fraction of h
        consistent_xs[:, ps_indices] = consistent_xs[:, ps_indices] / h_val

        # Create a constant column for h and inject it at the correct position
        h_column = np.full((consistent_xs.shape[0], 1), h_val)
        consistent_xs = np.hstack(
            [consistent_xs[:, :ps1_idx], h_column, consistent_xs[:, ps1_idx:]]
        )

        param_medians = np.median(consistent_xs, axis=0)
        lower_bounds = np.percentile(consistent_xs, 2.5, axis=0)
        upper_bounds = np.percentile(consistent_xs, 97.5, axis=0)

        values = [
            f"{m:.4f}" if p2_5 == p97_5 else f"{m:.4f} ({p2_5:.4f}—{p97_5:.4f})"
            for m, p2_5, p97_5 in zip(param_medians, lower_bounds, upper_bounds)
        ]

        new_param_table = pd.DataFrame(
            {
                "Pathogen": pathogen,
                "Value": values,
                "Parameter": parameter_names,
            }
        )
        param_table = pd.concat([param_table, new_param_table], ignore_index=True)

    # pivot with pathogens as columns
    param_table = param_table.pivot(
        index="Parameter", columns="Pathogen", values="Value"
    )
    param_table = param_table.reindex(parameter_names)
    param_table = param_table[
        [source.controls.pathogen.full_name for source in sources]
    ]

    # print table in comma-separated format
    print(param_table.to_csv(sep=",", index=False))


def _infection_summary(values, times, params, season_start, season_end):
    """Calculate a seasonal infection rate and first-infectious age share."""
    season_rates, age_share = _infection_summaries(
        values, times, params, [(season_start, season_end)]
    )
    return season_rates[0], age_share


def _infection_summaries(values, times, params, seasons):
    """Calculate infection rates for multiple seasons and the age share."""
    times = np.asarray(times)
    values = np.asarray(values)
    nag = len(params.aging_rate)
    shaped = values[1:].reshape(2 * N_S + 1, nag, -1)
    susceptible = shaped[0 : 2 * N_S : 2]
    infectious = shaped[1 : 2 * N_S : 2]
    population = np.asarray(calculate_population_size(values, NAG=nag))
    if not np.isfinite(values).all() or np.any(population <= 0):
        raise ValueError(
            "Simulation contains non-finite values or non-positive population."
        )

    full_points = np.asarray(params.full_points)
    indices = np.searchsorted(full_points, times)
    if np.any(indices >= len(full_points)) or not np.array_equal(
        full_points[indices], times
    ):
        raise ValueError(
            "Simulation times must be present in the parameter time series."
        )
    relative_contact = np.asarray(params.relative_contact)[indices]
    import_strength = np.asarray(params.import_strength)[indices]
    contact = np.asarray(params.contact_matrix)
    infectious_contact = np.sum(
        np.asarray(params.i_rel)[:, :, None] * infectious, axis=0
    ).T
    weighted_infectious = relative_contact * infectious_contact / population
    force = (
        float(params.beta)
        * relative_contact
        * (
            weighted_infectious @ contact.T
            + import_strength[:, None] * (relative_contact @ contact.T)
        )
    )
    if not np.isfinite(force).all():
        raise ValueError("Simulation produced a non-finite force of infection.")
    incidence = np.sum(
        susceptible * np.asarray(params.s_rel)[:, None, None] * force.T[None, :, :],
        axis=(0, 1),
    )
    season_rates = []
    for season_start, season_end in seasons:
        season = (times >= season_start) & (times <= season_end)
        season_rates.append(
            sp.integrate.trapezoid(incidence[season], times[season])
            / population[np.searchsorted(times, season_start)].sum()
        )

    if len(times) < 365 * 4:
        raise ValueError("The simulation must include at least 1460 daily points.")
    if nag not in (7, 8, 65):
        raise ValueError("Unsupported age grouping for the under-five calculation.")
    first_infectious_by_age = infectious[0, :, : 365 * 4].mean(axis=1)
    total = first_infectious_by_age.sum()
    if total <= 0:
        raise ValueError(
            "Cannot calculate first-infectious age share with no first-class infections."
        )
    under_five_groups = 60 if nag == 65 else 3
    return (
        np.asarray(season_rates),
        first_infectious_by_age[:under_five_groups].sum() / total,
    )


def print_infection_table(
    sources: FitSourceSet,
    points,
    state0,
    betat=None,
    n_samples=100,
    season_start="2016-10-01",
    random_seed=260604,
):
    """Print posterior medians and 95% intervals for seasonal infections and age share.

    The age share uses the first 1460 daily points, as in plot_opt.py, and is
    based on first-class infectious prevalence, not a birth-cohort probability.
    The seasonal rate includes reinfections and is not a probability. If
    ``season_start`` is None, summaries are included for seasons starting
    2015-10-01 through 2019-10-01.

    Example: print_infection_table(sources, points, state0)
    """
    from diffrax import RESULTS
    from likelihood import run_simulation

    sources.validate_distinct_pathogens()
    times = np.asarray(points)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) == 1):
        raise ValueError("points must be a contiguous sequence of daily times.")
    season_starts = (
        [pd.Timestamp(year=year, month=10, day=1) for year in range(2015, 2020)]
        if season_start is None
        else [pd.Timestamp(season_start)]
    )
    seasons = [
        (
            date_to_t(start),
            date_to_t(start + pd.DateOffset(years=1)),
        )
        for start in season_starts
    ]
    if len(times) < 365 * 4:
        raise ValueError("points must include at least 1460 daily points.")
    if any(start < times[0] or end > times[-1] for start, end in seasons):
        raise ValueError("points must cover the entire season.")
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    nag = (np.size(state0) - 1) // (2 * N_S + 1)
    if nag < 3 or np.size(state0) != 1 + (2 * N_S + 1) * nag:
        raise ValueError(
            "state0 must contain maternal and age-structured model compartments."
        )

    rng = np.random.default_rng(random_seed)
    table = {}
    for source in sources:
        pathogen = source.controls.pathogen.full_name
        chain = _load_source_chain(source, prefix="", betat=betat)
        if (
            chain is None
            or chain.ndim != 2
            or len(chain) < n_samples
            or not np.isfinite(chain).all()
        ):
            raise ValueError(f"Not enough finite MCMC samples for {pathogen}.")
        summaries = []
        for sample in chain[rng.choice(len(chain), n_samples, replace=False)]:
            params = x_to_params(
                sample,
                source.controls,
                NAG=nag,
                end_date=str(t_to_date(int(times[-1])).date()),
            )
            solution = run_simulation(params, state0, int(times[-1]), times, NAG=nag)
            if solution.result != RESULTS.successful:
                raise RuntimeError(
                    f"Simulation failed for {pathogen}: {solution.result}"
                )
            season_rates, age_share = _infection_summaries(
                solution.ys.T, times, params, seasons
            )
            summaries.append(np.append(season_rates, age_share))
        quantiles = np.percentile(summaries, [2.5, 50, 97.5], axis=0)
        table[pathogen] = [
            f"{median:.4f} ({low:.4f}—{high:.4f})" for low, median, high in quantiles.T
        ]
    result = pd.DataFrame(
        table,
        index=[
            *(
                [
                    f"Infections per person, season starting {start.date().isoformat()}"
                    for start in season_starts
                ]
                if season_start is None
                else [f"Infections per person, season starting {season_start}"]
            ),
            "Share of first-class infectious prevalence under five (first 1460 days)",
        ],
    )
    result.index.name = "Quantity"
    print(result.to_csv())
    return result


# plot trajectory of infecteds and effective susceptibles over time from one mcmc sample for one pathogen
def plot_phase_diagram(
    ax,
    x,
    controls: ControlParameters,
    points,
    state0,
    AGE_GROUP_NAMES,
    NAG=7,
    age_group_idx=None,
    end_date="2025-05-01",
    no_lockdown=False,
    proportion=False,
):
    from likelihood import run_simulation

    pathogen, lockdown, option1, option2 = controls.legacy_options()
    if no_lockdown:
        params = x_to_params(
            x,
            pathogen,
            lockdown + "_no_lockdown",
            option1,
            option2,
            NAG=NAG,
            end_date=end_date,
        )
    else:
        params = x_to_params(x, controls, NAG=NAG, end_date=end_date)
    solution = run_simulation(params, state0, int(points[-1]), points, NAG=NAG)
    maternal = solution.ys[:, 0]
    values = solution.ys.T[1:].reshape((2 * N_S + 1, NAG, -1))
    if age_group_idx is not None:
        age_pop = jnp.sum(values[:, age_group_idx, :], axis=0) + maternal * (
            age_group_idx == 0
        )
        infecteds = jnp.sum(values[1 : 2 * N_S : 2, age_group_idx, :], axis=0) / age_pop
        susceptible = values[0 : 2 * N_S : 2, age_group_idx, :]
        effective_susceptible = (
            jnp.sum(susceptible * params.s_rel[:, None], axis=0) / age_pop
        )
        mult_s, mult_i = 1e2, 1e2
    elif proportion:
        infecteds = jnp.sum(values[1 : 2 * N_S : 2, :, :], axis=(0, 1))
        susceptible = jnp.sum(values[0 : 2 * N_S : 2, :, :], axis=1)
        effective_susceptible = jnp.sum(susceptible * params.s_rel[:, None], axis=0)
        total_population = jnp.sum(susceptible, axis=0) + infecteds
        infecteds /= total_population
        infecteds = jnp.log(infecteds)
        effective_susceptible /= total_population
        mult_s, mult_i = 1, 1
    else:
        infecteds = jnp.sum(values[1 : 2 * N_S : 2, :, :], axis=(0, 1))
        susceptible = jnp.sum(values[0 : 2 * N_S : 2, :, :], axis=1)
        effective_susceptible = jnp.sum(susceptible * params.s_rel[:, None], axis=0)
        mult_s, mult_i = 1e-6, 1e-3
    if ax is not None:
        ax.plot(
            effective_susceptible[:1719] * mult_s, infecteds[:1719] * mult_i, color="k"
        )
        if no_lockdown:
            ax.plot(
                effective_susceptible[1719:] * mult_s,
                infecteds[1719:] * mult_i,
                color="silver",
                linewidth=1,
                linestyle="--",
            )
        else:
            # Plot with color gradient from light magenta to dark magenta using LineCollection
            x_data = effective_susceptible[1719:] * mult_s
            y_data = infecteds[1719:] * mult_i
            points = np.array([x_data, y_data]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, cmap="plasma_r", linewidth=1)
            lc.set_array(np.arange(len(x_data)))
            ax.add_collection(lc)
            ax.autoscale_view()
        if age_group_idx is not None:
            ax.set_xlabel("Proportion effective susceptibles")
            ax.set_ylabel("Proportion infecteds")
            ax.set_title(
                f"{short_names.get(pathogen, pathogen)} - {AGE_GROUP_NAMES[age_group_idx]}"
            )
        else:
            ax.set_xlabel("Effective susceptibles (millions)")
            ax.set_ylabel("Infecteds (thousands)")
            ax.set_title(short_names.get(pathogen, pathogen))
    return effective_susceptible, infecteds


def load_country_contact_matrices(
    directory="Data/Processed/contact_matrices", countries=None, NAG=7
):
    """Load processed Mistry school-age matrices, keyed by country filename."""
    prefix = "KP_sac_contact_all_Mistry_"
    paths = {
        path.stem[len(prefix) :]: path
        for path in Path(directory).glob(f"{prefix}*.csv")
    }
    if countries is not None:
        countries = list(countries)
        if not countries:
            raise ValueError("countries must not be empty")
        missing = set(countries) - paths.keys()
        if missing:
            raise ValueError(f"Country contact matrices not found: {sorted(missing)}")
        paths = {country: paths[country] for country in countries}
    if not paths:
        raise ValueError(f"No country contact matrices found in {directory}")
    matrices = {}
    for country, path in sorted(paths.items()):
        matrix = np.loadtxt(path, delimiter=",")
        if (
            matrix.shape != (NAG, NAG)
            or not np.all(np.isfinite(matrix))
            or np.any(matrix < 0)
        ):
            raise ValueError(f"Invalid contact matrix: {path}")
        matrices[country] = matrix
    return matrices


def generate_perturbed_suppression_durations(
    sources: FitSourceSet,
    points,
    state0,
    perturbations=None,
    country_matrices=None,
    NAG=7,
    n_samples=5000,
    rng=None,
):
    """Simulate monthly suppression durations for each source and paired draw.

    ``points`` must be consecutive month starts in the model's date_to_t units
    and span 2020-01-01. ``perturbations`` maps fitted parameter names to
    standard deviations of independent normal multipliers with mean one.
    For each draw, each multiplier and selected country matrix is shared
    between sources. Matrices must use the model's age groups; they replace the
    fitted contact matrix without scaling or changing model demographics.
    Multipliers are not clipped to bounds.

    Returns ``(durations, countries)``: a source-by-draw array in months and
    the selected country name per draw, or None when no matrices are supplied.
    Suppression uses the existing pre-anchor peak / 20 threshold. No suppression
    is zero; censored durations end at the simulation horizon.
    Failed or non-finite trajectories warn and yield NaN for that source/draw.
    """
    from likelihood import run_simulation
    from sim_grid import suppression_duration_single_series

    points = np.asarray(points)
    if points.ndim != 1 or len(points) < 4 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite one-dimensional monthly grid")
    dates = pd.to_datetime(points, unit="D", origin="unix")
    if not dates.equals(pd.date_range(dates[0], periods=len(dates), freq="MS")):
        raise ValueError("points must be consecutive month starts")
    anchor_idx = int(np.searchsorted(points, date_to_t("2020-01-01"), side="right")) - 1
    if not 0 < anchor_idx < len(points) - 2:
        raise ValueError("points must include months before and after 2020-01-01")
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    perturbations = {} if perturbations is None else dict(perturbations)
    for name, scale in perturbations.items():
        if (
            not isinstance(name, str)
            or not isinstance(scale, (int, float, np.integer, np.floating))
            or not np.isfinite(scale)
            or scale < 0
        ):
            raise ValueError(
                "perturbations must map parameter names to finite non-negative "
                "standard deviations"
            )

    rng = np.random.default_rng() if rng is None else rng
    multipliers = {
        name: rng.normal(1, scale, size=n_samples)
        for name, scale in perturbations.items()
    }
    selected_countries = None
    selected_matrices = None
    if country_matrices is not None:
        if not country_matrices:
            raise ValueError("country_matrices must not be empty")
        countries = list(country_matrices)
        if not all(isinstance(country, str) and country for country in countries):
            raise ValueError("country matrix names must be non-empty strings")
        matrices = np.asarray([country_matrices[country] for country in countries])
        if (
            matrices.shape != (len(countries), NAG, NAG)
            or not np.all(np.isfinite(matrices))
            or np.any(matrices < 0)
        ):
            raise ValueError(
                "country matrices must be finite, non-negative NAG by NAG arrays"
            )
        country_indices = rng.choice(len(countries), size=n_samples, replace=True)
        selected_countries = np.asarray(countries)[country_indices]
        selected_matrices = jnp.asarray(matrices[country_indices])

    durations = np.full((len(sources), n_samples), np.nan)
    for source_idx, source in enumerate(sources):
        names, _ = parameters_names_bounds(source.controls, NAG=NAG)
        missing = set(perturbations) - set(names)
        if missing:
            raise ValueError(
                f"Parameters not fitted for {source.controls.pathogen.full_name}: {sorted(missing)}"
            )
        chain = _load_source_chain(source, prefix="")
        if chain.shape[1] != len(names):
            raise ValueError(
                f"Chain parameter count does not match fitted names for "
                f"{source.controls.pathogen.full_name}"
            )
        if len(chain) < n_samples:
            raise ValueError(
                f"Not enough MCMC samples for {source.controls.pathogen.full_name}: "
                f"requested {n_samples}, found {len(chain)}"
            )
        indices = rng.choice(len(chain), size=n_samples, replace=False)
        samples = jnp.asarray(chain[indices, :])
        for name, multiplier in multipliers.items():
            samples = samples.at[:, names.index(name)].multiply(multiplier)

        def suppression_duration(x, matrix):
            params = x_to_params(x, source.controls, NAG=NAG)
            if country_matrices is not None:
                params = replace(params, contact_matrix=matrix)
            solution = run_simulation(params, state0, int(points[-1]), points, NAG=NAG)
            incidence = jnp.diff(solution.ys.T[-NAG:, :], axis=1).T.sum(axis=1)
            duration = suppression_duration_single_series(incidence, anchor_idx)
            valid = (solution.result == RESULTS.successful) & jnp.all(
                jnp.isfinite(incidence)
            )
            return jnp.where(jnp.isnan(duration), 0, duration), valid

        matrix_input = (
            selected_matrices
            if selected_matrices is not None
            else jnp.zeros((n_samples, 0))
        )
        values, valid = jax.jit(jax.vmap(suppression_duration))(samples, matrix_input)
        valid = np.asarray(valid)
        if not np.all(valid):
            warnings.warn(
                f"{source.controls.pathogen.full_name}: omitting {np.count_nonzero(~valid)} "
                "failed or non-finite suppression simulations.",
                RuntimeWarning,
            )
        durations[source_idx, valid] = np.asarray(values)[valid]
    return durations, selected_countries


def plot_simulated_suppression_violin(axes, sources: FitSourceSet, durations, colors):
    """Plot source-by-draw durations in months using the FluNet violin style."""
    durations = np.asarray(durations, dtype=float)
    if durations.ndim != 2 or durations.shape[0] != len(sources):
        raise ValueError("durations must have one row per source")
    if len(axes) != len(sources) or len(colors) != len(sources):
        raise ValueError("Provide one axis and color per source")
    if np.any(np.isinf(durations)) or np.any(durations[np.isfinite(durations)] < 0):
        raise ValueError("durations must be non-negative or NaN")
    ymax = 0
    for index, (ax, source, color, row) in enumerate(
        zip(axes, sources, colors, durations)
    ):
        data = pd.Series(row).dropna()
        if data.empty:
            raise ValueError(
                f"No valid durations for {source.controls.pathogen.full_name}"
            )
        ymax = max(
            ymax,
            plot_single_pathogen_violin(
                ax, data, color, source.controls.pathogen.full_name
            ),
        )
        if index:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
    for ax in axes:
        ax.set_ylim(0, ymax if ymax > 0 else 1)
    axes[0].set_ylabel("Suppression duration (months)", fontsize=9)
    axes[0].set_yticks(np.arange(0, ymax + 1, 12))


# plot phase diagrams using samples from chain for each pathogen in passed list
def plot_suppression_order_sensitivity(
    ax,
    sources: FitSourceSet,
    points,
    state0,
    parameter,
    NAG=7,
    n_samples=5000,
    rng=None,
    max_perturbation=0.5,
    n_perturbations=30,
):
    """Plot ranking disagreement under multiplicative parameter perturbations.

    ``parameter`` is a fitted parameter name from ``parameters_names_bounds``.
    Each perturbation is the standard deviation of a normal multiplier with
    mean 1, shared across sources for each sample; multipliers are not clipped
    to parameter bounds. ``canonical_order`` is a permutation of source indices
    in ascending suppression-duration order.
    ``anchor_idx`` indexes the incidence series (one shorter than ``points``).
    No detected suppression is assigned duration zero, as in the original
    analysis. Paired samples with non-finite incidence in any source are
    omitted; a perturbation with no valid pairs has a NaN disagreement.
    Returns the disagreement fraction for each perturbation.
    """
    from likelihood import run_simulation
    from sim_grid import suppression_duration_single_series

    points = np.asarray(points)
    anchor_t = date_to_t(pd.to_datetime("2020-01-01"))
    anchor_idx = int(np.searchsorted(points, anchor_t, side="right")) - 1
    perturbations = max_perturbation * np.linspace(0, 1, n_perturbations)
    perturbations = np.asarray(perturbations, dtype=float)
    canonical_order = np.asarray([3, 2, 0, 1, 4, 5])
    if points.ndim != 1 or len(points) < 4 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite one-dimensional simulation grid")
    if np.any(np.diff(points) <= 0):
        raise ValueError("points must be strictly increasing")
    if not isinstance(anchor_idx, (int, np.integer)) or not (
        0 < anchor_idx < len(points) - 2
    ):
        raise ValueError(
            "anchor_idx must leave incidence points before and after the anchor"
        )
    if (
        perturbations.ndim != 1
        or not len(perturbations)
        or not np.all(np.isfinite(perturbations))
        or np.any(perturbations < 0)
    ):
        raise ValueError(
            "perturbations must be a non-empty array of finite non-negative standard deviations"
        )
    if canonical_order.ndim != 1 or not np.array_equal(
        np.sort(canonical_order), np.arange(len(sources))
    ):
        raise ValueError("canonical_order must be a permutation of source indices")
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")

    rng = np.random if rng is None else rng
    chains = []
    for source in sources:
        names, _ = parameters_names_bounds(source.controls, NAG=NAG)
        if parameter not in names:
            raise ValueError(
                f"Parameter {parameter!r} is not fitted for "
                f"{source.controls.pathogen.full_name}."
            )
        chain = _load_source_chain(source, prefix="")
        if chain.shape[1] != len(names):
            raise ValueError(
                f"Chain parameter count does not match fitted names for "
                f"{source.controls.pathogen.full_name}."
            )
        if len(chain) < n_samples:
            raise ValueError(
                f"Not enough MCMC samples for {source.controls.pathogen.full_name}: "
                f"requested {n_samples}, found {len(chain)}."
            )
        chains.append((chain, names.index(parameter)))

    durations = np.empty((len(sources), len(perturbations), n_samples))
    valid_pairs = np.ones((len(perturbations), n_samples), dtype=bool)
    simulations = []
    for source in sources:

        def suppression_duration(x, controls=source.controls):
            params = x_to_params(x, controls, NAG=NAG)
            solution = run_simulation(params, state0, int(points[-1]), points, NAG=NAG)
            trajectory = jnp.diff(solution.ys.T[-NAG:, :], axis=1).T
            incidence = trajectory.sum(axis=1)
            duration = suppression_duration_single_series(incidence, anchor_idx)
            successful = solution.result == RESULTS.successful
            finite = jnp.all(jnp.isfinite(incidence))
            return jnp.where(jnp.isnan(duration), 0, duration), successful, finite

        simulations.append(jax.jit(jax.vmap(suppression_duration)))

    for pi, perturbation in enumerate(perturbations):
        multipliers = rng.normal(1, perturbation, size=n_samples)
        for source_idx, (source, (chain, parameter_idx), simulate) in enumerate(
            zip(sources, chains, simulations)
        ):
            indices = rng.choice(len(chain), size=n_samples, replace=False)
            samples = jnp.asarray(chain[indices, :])
            samples = samples.at[:, parameter_idx].multiply(multipliers)
            result, successful, finite = simulate(samples)
            if not np.all(successful):
                warnings.warn(
                    f"Simulation failed for "
                    f"{source.controls.pathogen.full_name} at perturbation {perturbation}.",
                    RuntimeWarning,
                )
            finite = np.asarray(finite)
            if not np.all(finite):
                warnings.warn(
                    f"{source.controls.pathogen.full_name}: omitting "
                    f"{np.count_nonzero(~finite)} paired samples with non-finite incidence "
                    f"at perturbation {perturbation}.",
                    RuntimeWarning,
                )
                valid_pairs[pi] &= finite
            durations[source_idx, pi, :] = result

    ranked = np.argsort(durations, axis=0)
    distances = np.full(len(perturbations), np.nan)
    for pi, perturbation in enumerate(perturbations):
        if np.any(valid_pairs[pi]):
            distances[pi] = np.mean(
                ranked[:, pi, :][:, valid_pairs[pi]] != canonical_order[:, None]
            )
        else:
            warnings.warn(
                f"No valid paired samples at perturbation {perturbation}; "
                "the disagreement is NaN.",
                RuntimeWarning,
            )
    ax.plot(perturbations, distances, color="k")
    ax.set_xlabel(
        f"Perturbation to {nice_parameter_names[parameter]} ({math_names[parameter]})"
    )
    ax.set_ylabel("Difference from observed order")
    return distances


def plot_phase_diagrams_from_chains(
    axes,
    sources: FitSourceSet,
    points,
    state0,
    AGE_GROUP_NAMES,
    NAG=7,
    end_date="2025-05-01",
    n_samples=1,
    no_lockdown=False,
):
    if len(axes) != len(sources):
        raise ValueError("Provide one axis per fit source.")
    for source, ax in zip(sources, axes):
        pathogen = source.controls.pathogen.full_name
        chain = _load_source_chain(source, prefix="")
        # sample n_samples evenly spaced indices from the chain
        indices = np.linspace(0, len(chain) - 1, n_samples, dtype=int)
        for idx in indices:
            print(
                f"Plotting phase diagram for {pathogen} sample {idx}/{n_samples}...",
                end="\r",
            )
            if n_samples > 1:
                x = chain[idx, :]
            else:
                x = np.median(chain, axis=0)
            plot_phase_diagram(
                ax,
                x,
                source.controls,
                points,
                state0,
                AGE_GROUP_NAMES,
                NAG=NAG,
                end_date=end_date,
                no_lockdown=no_lockdown,
            )
        print(f"Finished plotting phase diagrams for {pathogen}.")


def plot_phase_diagrams_by_age(
    axes,
    source: FitSource,
    points,
    state0,
    AGE_GROUP_NAMES,
    NAG=7,
    end_date="2025-05-01",
    n_samples=1,
    no_lockdown=False,
):
    pathogen = source.controls.pathogen.full_name
    chain = _load_source_chain(source, prefix="")
    # sample n_samples evenly spaced indices from the chain
    indices = np.linspace(0, len(chain) - 1, n_samples, dtype=int)
    for age_group_idx in range(len(AGE_GROUP_NAMES)):
        ax = axes[age_group_idx]
        for idx in indices:
            print(
                f"Plotting phase diagram for {pathogen} age group {AGE_GROUP_NAMES[age_group_idx]} sample {idx}/{n_samples}...",
                end="\r",
            )
            if n_samples > 1:
                x = chain[idx, :]
            else:
                x = np.median(chain, axis=0)
            plot_phase_diagram(
                ax,
                x,
                source.controls,
                points,
                state0,
                AGE_GROUP_NAMES,
                NAG=NAG,
                age_group_idx=age_group_idx,
                end_date=end_date,
                no_lockdown=no_lockdown,
            )
        print(
            f"Finished plotting phase diagrams for {pathogen} age group {AGE_GROUP_NAMES[age_group_idx]}."
        )


def arrange_phase_plots(
    fig, axes, sources: FitSourceSet, points, state0, AGE_GROUP_NAMES, NAG=7
):
    for idx, source in enumerate(sources):
        plot_phase_diagrams_by_age(
            axes[:, idx],
            source,
            points,
            state0,
            AGE_GROUP_NAMES,
            NAG=NAG,
            n_samples=1,
        )

    # Suppress interior axis labels
    for ax in axes.flatten():
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        # set tick label size to 6
        ax.tick_params(axis="both", which="major", labelsize=6)

    # leftmost column has extra y-axis labels for age group
    for i in range(len(AGE_GROUP_NAMES)):
        axes[i, 0].set_ylabel(AGE_GROUP_NAMES[i], fontsize=8)
    # top row has titles for each pathogen
    for j, source in enumerate(sources):
        pathogen = source.controls.pathogen.full_name
        axes[0, j].set_title(short_names.get(pathogen, pathogen), fontsize=8)

    # overall x title at bottom
    fig.text(
        0.5, 0.0, "Effective susceptibles (%)", ha="center", va="bottom", fontsize=9
    )
    # overall y title at left
    fig.text(
        0.0,
        0.5,
        "Infecteds (%)",
        va="center",
        ha="left",
        rotation="vertical",
        fontsize=9,
    )


# run plot_phase_diagram with no_lockdown=True and no_lockdown=False and plot the euclidean distance between the two trajectories over time for each pathogen in the passed list
def plot_phase_diagram_distance(
    axes,
    sources: FitSourceSet,
    points,
    state0,
    AGE_GROUP_NAMES,
    NAG=7,
    end_date="2025-05-01",
    n_samples=1,
):
    if len(axes) != len(sources):
        raise ValueError("Provide one axis per fit source.")
    for source, ax in zip(sources, axes):
        pathogen = source.controls.pathogen.full_name
        chain = _load_source_chain(source, prefix="")
        # randomly sample n_samples indices from the chain
        indices = np.random.choice(len(chain), n_samples, replace=False)
        if n_samples > 1:
            xs = chain[indices, :]
        else:
            xs = np.tile(np.median(chain, axis=0), (1, 1))

        def compute_distance(x):
            eff_sus_no_lockdown, infecteds_no_lockdown = plot_phase_diagram(
                None,
                x,
                source.controls,
                points,
                state0,
                AGE_GROUP_NAMES,
                NAG=NAG,
                end_date=end_date,
                proportion=True,
                no_lockdown=True,
            )
            eff_sus_lockdown, infecteds_lockdown = plot_phase_diagram(
                None,
                x,
                source.controls,
                points,
                state0,
                AGE_GROUP_NAMES,
                NAG=NAG,
                end_date=end_date,
                proportion=True,
                no_lockdown=False,
            )
            distance = jnp.sqrt(
                (
                    (eff_sus_no_lockdown - eff_sus_lockdown)
                    / jnp.std(eff_sus_no_lockdown)
                )
                ** 2
                + (
                    (infecteds_no_lockdown - infecteds_lockdown)
                    / jnp.std(infecteds_no_lockdown)
                )
                ** 2
            )
            return distance

        # vmap the calculation of eff_sus and infecteds for all samples
        compute_distances = jax.jit(jax.vmap(compute_distance))
        distances = compute_distances(xs)
        dates = [t_to_date(t) for t in points]

        # fit an exponential decay to the distances from 2021-01-01, plot it, and print the half-life of the decay
        from scipy.optimize import curve_fit

        def exp_decay(x, a, b):
            return a * np.exp(-b * x)

        start_idx = np.where(np.array(dates) >= pd.Timestamp("2021-01-01"))[0][0]

        # vmap curve_fit over each sampled distance array to estimate uncertainty
        def fit_decay(dist_array):
            popt, _ = curve_fit(
                exp_decay,
                np.arange(len(dates[start_idx:])),
                dist_array[start_idx:],
                p0=(1, 0.01),
            )
            return popt

        popts = np.array([fit_decay(distances[i, :]) for i in range(len(distances))])
        popt = np.median(popts, axis=0)
        half_life = np.log(2) / popt[1]
        half_life_std = np.std(np.log(2) / popts[:, 1])
        half_life_ci_lower = np.percentile(np.log(2) / popts[:, 1], 2.5)
        half_life_ci_upper = np.percentile(np.log(2) / popts[:, 1], 97.5)
        print(
            f"Half-life of phase diagram distance decay for {pathogen}: {half_life:.2f} ({half_life_ci_lower:.2f} to {half_life_ci_upper:.2f}) days"
        )
        print(
            f"Resilience for {pathogen}: {365 / half_life:.4f} ({365 / half_life_ci_upper:.4f} to {365 / half_life_ci_lower:.4f}) per year"
        )

        # Convert dates to numeric values for LineCollection
        dates_numeric = np.array([d.toordinal() for d in dates])

        # plot using LineCollection
        segments = [
            list(zip(dates_numeric[1719:], distances[i, 1719:]))
            for i in range(len(distances))
        ]
        lc = LineCollection(segments, colors="k", linewidths=0.5, alpha=0.01)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_xlabel("Date")
        ax.set_ylabel("Euclidean distance")

        # plot fitted exponential decay curve with uncertainty interval
        x_fit = np.arange(len(dates[start_idx:]))
        y_fit = exp_decay(x_fit, *popt)

        # compute uncertainty bounds from sampled popts
        y_samples = np.array([exp_decay(x_fit, *p) for p in popts])
        y_lower = np.percentile(y_samples, 2.5, axis=0)
        y_upper = np.percentile(y_samples, 97.5, axis=0)

        # plot uncertainty interval behind line collection
        ax.fill_between(
            dates_numeric[start_idx:], y_lower, y_upper, color="r", alpha=0.2, zorder=0
        )
        ax.plot(
            dates_numeric[start_idx:],
            y_fit,
            color="r",
            label=f"Fitted exp decay (half-life: {half_life:.0f} ({half_life_ci_lower:.0f} to {half_life_ci_upper:.0f}) days)",
            zorder=0,
        )
        ax.legend(fontsize=6)

        # Format x-axis with year ticks
        year_ticks = np.array(
            [
                pd.Timestamp(year=y, month=1, day=1).toordinal()
                for y in range(2020, 2026)
            ]
        )
        ax.set_xticks(year_ticks)
        ax.set_xticklabels([str(y) for y in range(2020, 2026)], rotation=45)

        ax.set_title(short_names.get(pathogen, pathogen))
        print(f"Finished plotting phase diagram distances for {pathogen}.")


import matplotlib.dates as mdates
from contact_model import exponential_recovery, piecewise


def plot_mobility_stringency_contact(ax):
    stringency_data = pd.read_csv("Data/Raw/OxCGRT_USA_latest.csv")
    stringency_data["Date"] = pd.to_datetime(stringency_data["Date"], format="%Y%m%d")
    stringency = stringency_data.loc[
        stringency_data["RegionName"] == "California",
        ["Date", "StringencyIndex_Average"],
    ].set_index("Date")["StringencyIndex_Average"]

    mobility_data2020 = pd.read_csv(
        "Data/Raw/Google_mobility_reports/2020_US_Region_Mobility_Report.csv"
    )
    mobility_data2021 = pd.read_csv(
        "Data/Raw/Google_mobility_reports/2021_US_Region_Mobility_Report.csv"
    )
    mobility_data2022 = pd.read_csv(
        "Data/Raw/Google_mobility_reports/2022_US_Region_Mobility_Report.csv"
    )
    mobility_data = pd.concat([mobility_data2020, mobility_data2021, mobility_data2022])
    mobility_data["Date"] = pd.to_datetime(mobility_data["date"], format="%Y-%m-%d")
    # set index to Date for easier alignment
    mobility = mobility_data.loc[
        mobility_data["iso_3166_2_code"] == "US-CA",
        ["Date", "residential_percent_change_from_baseline"],
    ].set_index("Date")["residential_percent_change_from_baseline"]
    # order by date
    mobility = mobility.sort_index()
    mobility_smooth = mobility.rolling(window=7, center=True).mean()

    contact_exp = exponential_recovery(
        np.arange(len(stringency.index)), [0, 80], [100, 38, 62], [0.002]
    )
    contact_odip = piecewise(
        np.arange(len(stringency.index)),
        [
            0,
            date_to_t("2021-12-15") - date_to_t("2020-01-01"),
            date_to_t("2022-03-01") - date_to_t("2020-01-01"),
        ],
        [1, 0.25 + 0.75 * 0.3862, 1],
    )
    contact = pd.Series(contact_exp * contact_odip, index=stringency.index)

    # calculate correlation between all three time series
    correlation_stringency_mobility = stringency.corr(mobility_smooth)
    correlation_stringency_contact = stringency.corr(contact)
    correlation_mobility_contact = mobility_smooth.corr(
        contact.loc[mobility_smooth.index]
    )
    print(f"Correlation (Stringency vs Mobility): {correlation_stringency_mobility}")
    print(
        f"Correlation (Stringency vs Contact model): {correlation_stringency_contact}"
    )
    print(f"Correlation (Mobility vs Contact model): {correlation_mobility_contact}")

    ax.plot(contact.index, contact, label="Contact model", color="hotpink")
    ax.plot(
        mobility_smooth.index, 100 - mobility_smooth, label="Mobility", color="black"
    )
    ax.plot(stringency.index, 100 - stringency, label="Stringency", color="silver")

    ax.set_ylim(0, 105)
    ax.set_ylabel("Estimated relative contact (%)")
    ax.set_xlabel("Date")
    # x axis labels every half year
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax.legend()


if __name__ == "__main__":
    import argparse
    from dataclasses import fields
    from control_parameters import (
        ControlParameters,
        add_control_arguments,
        load_analysis_sources,
    )

    parser = argparse.ArgumentParser(
        description="Analyze and plot fitted pathogen models."
    )
    add_control_arguments(parser, suppress_defaults=True)
    parser.add_argument(
        "--config",
        default="Analyses/analysis_config.toml",
        help="Source configuration (default: %(default)s)",
    )
    parser.add_argument(
        "--fit-set",
        help="Named plotting fit set from the config (default: plotting.sources)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=400,
        help="Posterior samples per source (default: %(default)s)",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=8,
        help="Figures font size.",
    )
    parser.add_argument(
        "--seed", type=int, default=260604, help="Sampling seed (default: %(default)s)"
    )
    parser.add_argument(
        "--zhao-definition",
        action="store_true",
        help=(
            "Use the Zhao definition of the FluNet suppression period "
            "(reads and saves files with a _zhao suffix)"
        ),
    )
    args = parser.parse_args()
    zhao_suffix = "_zhao" if args.zhao_definition else ""
    try:
        sources = load_analysis_sources(args.config, "plotting", args.fit_set)
        overrides = {
            field.name: getattr(args, field.name)
            for field in fields(ControlParameters)
            if hasattr(args, field.name)
        }
        selected_pathogen = overrides.pop("pathogen", None)
        if selected_pathogen is not None:
            sources = sources.select_pathogen(selected_pathogen)
        sources = sources.with_controls(**overrides)
        sources.validate_shared("lockdown", "option1")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    control = sources[0].controls
    plt.rcParams.update({"font.size": args.font_size})
    # text type is palatino
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica"]

    seed = 260531
    lockdown, option1 = control.lockdown, control.option1

    NAG = 7 + ("split" in option1)
    if any(
        source.controls.fixed_age_index is not None
        and source.controls.fixed_age_index >= NAG
        for source in sources
    ):
        parser.error("A source fixed_age_index exceeds the number of age groups")
    if control.improved_covid_exclusion:
        from data_processing import validate_covid_exclusion_data

        try:
            validate_covid_exclusion_data(
                dedup=control.deduplicate,
                dpx=control.exclude_duplicates,
                sac=control.school_age_children,
                hosp=True,
                NAG=NAG,
            )
        except ValueError as exc:
            parser.error(str(exc))
    if "split" in option1:
        from Parameters.census_population import (
            AGE_GROUP_NAMES_split as AGE_GROUP_NAMES,
        )
        from Parameters.census_population import AGE_GROUPS_split as AGE_GROUPS
        from Parameters.census_population import CENSUS_AGE_POP_split as CENSUS_AGE_POP
    elif "sac" in option1 and "mty" in option1:
        from Parameters.census_population import AGE_GROUP_NAMES_sac as AGE_GROUP_NAMES
        from Parameters.census_population import AGE_GROUPS_MISTRY_sac as AGE_GROUPS
        from Parameters.census_population import MISTRY_AGE_POP_sac as CENSUS_AGE_POP
        from Parameters.census_population import AGING_RATE_sac as AGING_RATE
    elif "sac" in option1:
        from Parameters.census_population import AGE_GROUP_NAMES_sac as AGE_GROUP_NAMES
        from Parameters.census_population import AGE_GROUPS_sac as AGE_GROUPS
        from Parameters.census_population import CENSUS_AGE_POP_sac as CENSUS_AGE_POP
        from Parameters.census_population import AGING_RATE_sac as AGING_RATE
    else:
        from Parameters.census_population import (
            AGE_GROUP_NAMES,
            AGE_GROUPS,
            CENSUS_AGE_POP,
            AGING_RATE,
        )
    CONTACT_MATRIX = jnp.asarray(
        pd.read_csv(
            "Data/Processed/contact_matrices/KP"
            + ["", "_split"][NAG > 7]
            + ["", "_sac"]["sac" in option1]
            + "_contact_all_"
            + ["US_Census", "Mistry"]["mty" in option1]
            + ".csv",
            delimiter=",",
            header=None,
        ).values
    )
    r0_base = calculate_R0_from_values(
        1, 1, CONTACT_MATRIX, CENSUS_AGE_POP, jnp.zeros(NAG)
    )

    PERIOD = pd.date_range(
        start=pd.to_datetime("2015-07-04"), end=pd.to_datetime("2025-05-01"), freq="D"
    )
    POINTS = np.array(date_to_t(PERIOD))
    start_idx = int(date_to_t(PERIOD[0]) + 90 - date_to_t("2015-10-01"))
    end_idx = int(date_to_t(PERIOD[-1]) - date_to_t("2015-10-01"))
    ## Initial conditions
    STATE0 = jnp.zeros((2 * N_S + 1, NAG))
    STATE0 = STATE0.at[0, :].set(CENSUS_AGE_POP - 1)
    STATE0 = STATE0.at[1, :].set(1)
    # # flatten initial state and add maternal immunity compartment
    STATE0 = STATE0.flatten()
    STATE0 = jnp.concatenate((jnp.array([0]), STATE0))
    daily_hospitalization_rates_pd = pd.read_csv(
        "Data/Processed/KPSC_ARI_nonCOVID_hospitalization_rates_by_day_age_group"
        + ["", "_split"][NAG > 7]
        + ["", "_sac"]["sac" in option1]
        + ["", "_detrended"]["detrend" in option1]
        + ["", "_dedup"]["dedup" in option1]
        + ["", "_dpx"]["dpx" in option1]
        + ["", "_cvx"]["cvx" in option1]
        + ".csv",
        index_col=0,
        parse_dates=True,
    )
    daily_hospitalization_rates_full = jnp.asarray(
        daily_hospitalization_rates_pd.values
    )
    daily_hospitalization_rates = daily_hospitalization_rates_full[start_idx:end_idx,]

    pathogens = [source.controls.pathogen.full_name for source in sources]
    flunet_pathogens = [
        "RSV",
        "Metapneumovirus",
        "Parainfluenza",
        "Adenovirus",
        "InfluenzaA",
        "InfluenzaB",
    ]
    colors = [
        "#785EF0",
        "#004D40",
        "#648FFF",
        "#FFB000",
        "#FF832B",
        "#DC267F",
    ]
    option2s = [source.controls.option2 for source in sources]
    seeds = [source.seed for source in sources]
    pruners = [source.prune for source in sources]

    fig, violin_axes = plt.subplots(1, 6, figsize=(4.5, 3), sharey=True)
    suppression_violin(
        violin_axes,
        flunet_pathogens,
        colors,
        left_annotations=kpsc_suppression_durations(
            pathogens, zhao_definition=True
        ),
        zhao_definition=True,
    )
    for ax in violin_axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    plt.tight_layout()
    plt.savefig("Figures/suppression_violin_zhao.png", dpi=300)
    plt.close()

    # fig, ax = plt.subplots(figsize=(4, 4))
    # for source, color in zip(sources, colors):
    #     plot_r0_vs_first_immunity(ax, source, color, r0_base=r0_base, n_samples=100)
    # plt.savefig("Figures/test_r0_vs_first_immunity_newflumaxagep05.png", dpi=300)
    # plt.close()

    # fig, ax = plt.subplots(figsize=(4, 4))
    # for source, color in zip(sources, colors):
    #     plot_r0_vs_population_immunity(
    #         ax,
    #         source,
    #         color,
    #         POINTS,
    #         STATE0,
    #         n_samples=100,
    #         summary="min",
    #         r0_base=r0_base,
    #     )
    # x = np.linspace(1, 12, 100)
    # y = 1 - 1 / x
    # ax.plot(x, y, color="k", linewidth=0.5, zorder=0)
    # plt.savefig("Figures/test_scatter_pop_min_new.png", dpi=300)
    # plt.close()

    # fig, ax = plt.subplots(figsize=(4, 4))
    # for source, color in zip(sources, colors):
    #     plot_r0_vs_population_immunity(
    #         ax,
    #         source,
    #         color,
    #         POINTS,
    #         STATE0,
    #         n_samples=100,
    #         summary="max",
    #         r0_base=r0_base,
    #     )
    # x = np.linspace(1, 12, 100)
    # y = 1 - 1 / x
    # ax.plot(x, y, color="k", linewidth=0.5, zorder=0)
    # plt.savefig("Figures/test_scatter_pop_max_new.png", dpi=300)

    # fig, ax = plot_stochastic_fits(
    #     sources, POINTS, STATE0, n_simulations=400, colors=colors
    # )
    # plt.savefig("Figures/test_stochastic.png")
    # # walkers = [32, 34, 34, 34, 32, 32]
    # print_infection_table(
    #     sources,
    #     POINTS,
    #     STATE0,
    #     n_samples=args.n_samples,
    #     random_seed=args.seed,
    #     season_start=None,
    # )
    # # fig, axes_A = plt.subplots(2, 3, figsize=(8.5, 6))
    # # plot_fits_and_sus(axes_A, sources, POINTS, STATE0, PERIOD, daily_hospitalization_rates, colors, n_samples=10)
    # # plt.tight_layout()
    # # plt.savefig("Figures/mistry_fits_and_sus.png", dpi=300)
    # # plt.close()

    # print_parameter_table(sources, r0_base, NAG=NAG)

    # for source in sources:
    #     pathogen = source.controls.pathogen.full_name
    #     fig, axes = plt.subplots(5, 4, figsize=(8.5, 8.5))
    #     plot_mcmc_traces(
    #         axes.flatten(),
    #         source,
    #         NAG=NAG,
    #     )
    #     plt.savefig(f"Figures/{pathogen}_mcmc_traces_bb.png", dpi=300)
    #     plt.tight_layout()
    #     plt.close()

    # # ==========================================
    # # Figure 1: Toy Model and FluNet Figure
    # # ==========================================
    # fig = plt.figure(figsize=(6.5, 4), constrained_layout=True)
    # plot_alternative_suppression(
    #     fig, flunet_pathogens, colors, zhao_definition=args.zhao_definition
    # )
    # plt.savefig(f"Figures/Figure1{zhao_suffix}.pdf", dpi=300, bbox_inches='tight')
    # plt.close()

    # ==========================================
    # Figure 2: Fits and Susceptibility Figure
    # ==========================================
    # fig = plt.figure(figsize=(6.5, 7), layout="constrained")
    # subfigs = fig.subfigures(4, 1, height_ratios=[2.3, 5, 1.15, 0.1])

    # axes_A = subfigs[0].subplots(2, 3, sharex=True)
    # axes_B = subfigs[1].subplots(7, 6, sharex=False, sharey=False)
    # axes_C = subfigs[2].subplots(1, 6, sharex=False, sharey=False)
    # plot_figure2_panels(
    #     axes_A,
    #     axes_B,
    #     axes_C,
    #     sources,
    #     POINTS,
    #     STATE0,
    #     PERIOD,
    #     daily_hospitalization_rates,
    #     colors,
    #     AGE_GROUP_NAMES,
    #     AGE_GROUPS,
    #     NAG=NAG,
    #     n_samples=args.n_samples,
    #     save_data=True,
    # )
    # subfigs[0].supylabel(
    #     "Monthly incidence\n(per 100,000)", fontsize=8, x=0.03, va="center", ha="center"
    # )
    # for ax in axes_B[6, :]:
    #     ax.set_xticklabels([])

    # for ax in axes_C:
    #     ax.set_xticks(
    #         pd.to_datetime(
    #             [
    #                 "2016-01-01",
    #                 "2017-01-01",
    #                 "2018-01-01",
    #                 "2019-01-01",
    #                 "2020-01-01",
    #                 "2021-01-01",
    #                 "2022-01-01",
    #                 "2023-01-01",
    #                 "2024-01-01",
    #                 "2025-01-01",
    #             ]
    #         )
    #     )
    #     ax.set_xticklabels(
    #         ["", "2017", "", "2019", "", "2021", "", "2023", "", "2025"], fontsize=6
    #     )
    #     ax.tick_params(axis="y", labelsize=6)
    #     ax.set_ylim(0.5, 1.5)
    #     ax.set_yticks([0.5, 1.0, 1.5])
    #     for label in ax.get_xticklabels():
    #         label.set_rotation(45)
    #         label.set_horizontalalignment("right")
    #         label.set_transform(
    #             label.get_transform()
    #             + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans)
    #         )
    # axes_C[0].set_ylabel("Relative\nsusceptibility", fontsize=6)
    # legend_handles = [
    #     Patch(facecolor=color, label=name)
    #     for name, color in zip(nice_age_group_names, hsv_colors)
    # ]
    # subfigs[3].legend(
    #     handles=legend_handles,
    #     loc="center",
    #     ncol=len(nice_age_group_names),
    #     fontsize=6,
    #     frameon=False,
    #     handletextpad=0.4,
    #     columnspacing=1.2,
    # )
    # # label panels A, B, C
    # axes_A[0, 0].text(
    #     -0.35,
    #     1.15,
    #     "A",
    #     transform=axes_A[0, 0].transAxes,
    #     fontsize=16,
    #     fontweight="bold",
    # )
    # axes_B[0, 0].text(
    #     -0.7,
    #     1.15,
    #     "B",
    #     transform=axes_B[0, 0].transAxes,
    #     fontsize=16,
    #     fontweight="bold",
    # )
    # axes_C[0].text(
    #     -0.7, 1.15, "C", transform=axes_C[0].transAxes, fontsize=16, fontweight="bold"
    # )

    # plt.savefig("Figures/Figure2_new.pdf", dpi=500, bbox_inches="tight")
    # plt.close()

    # ==========================================
    # Figure 3: WAIFW and age susceptibility
    # ==========================================
    # fig = plt.figure(figsize=(5, 7), layout="constrained")
    # plot_age_figure(fig, sources, colors, NAG, CENSUS_AGE_POP, AGE_GROUP_NAMES, POINTS, STATE0, age_adjusted=False, logD=True, samples=args.n_samples, load_data=False, prefix="")
    # plt.savefig(f"Figures/Figure3_new.pdf", dpi=300)
    # plt.close()

    # ==========================================
    # Figure 4: HIT and heat-blobs
    # ==========================================
    # from sim_grid import generate_2d_heatmap_plot

    # good_simulations = load_analysis_sources(args.config, "sim_grid", "new")
    # run_save_path = "Outputs/sim_grid_lh_n80000_chunk10000_seed260728_lockdownExponentialODipp25_dpxcvxsacbbclumty_flexagep05_sources6abea9efc1f6_2d"
    # fig = plt.figure(figsize=(5.25, 4.5))
    # plot_heatmaps_and_best_fit(
    #     fig,
    #     sources,
    #     colors,
    #     run_save_path,
    #     good_simulations,
    #     r0_base,
    #     NAG=NAG,
    #     fit_line=False,
    # )
    # plt.savefig(f"Figures/Figure4_new.pdf", dpi=1000)
    # plt.close()

    # # fig, axes = plt.subplots(1, 6, figsize=(6.5, 1.5), constrained_layout=True)
    # # sample_size = 400
    # # for source, ax in zip(sources, axes):
    # #     pathogen = source.controls.pathogen.full_name
    # #     plot_contact(ax, source, POINTS, NAG=NAG, n_samples=sample_size)
    # #     ax.set_title(short_names.get(pathogen, pathogen))
    # #     ax.set_ylim(0, 1.2)
    # #     ax.set_xticks(pd.to_datetime(["2016-01-01", "2017-01-01", "2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01",]))
    # #     ax.set_xticklabels([])
    # #     ax.tick_params(axis='y', labelsize=6)
    # #     ax.set_xticklabels(["", "2017", "", "2019", "", "2021", "", "2023", "", "2025",], fontsize=6)
    # #     for label in ax.get_xticklabels():
    # #         label.set_rotation(45)
    # #         label.set_horizontalalignment('right')
    # #         label.set_transform(label.get_transform() + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans))
    # #     axes[0].set_ylabel("Contact\nmultiplier", fontsize=6)
    # # plt.savefig(f"Figures/Contact_multipliers_{lockdown}_{option1}.pdf", dpi=300, bbox_inches='tight')

    # ##### KPSC and age incidence figure now in supplementary
    # # fig = plt.figure(figsize=(6.5, 2.5), constrained_layout=True)
    # # gs = fig.add_gridspec(2, 6, height_ratios=[1, 1])
    # # # KPSC plots in top row (row 0)
    # # kpsc_pathogens = ["RSV","Metapneumovirus","Parainfluenza3","Adenovirus","InfluenzaA","InfluenzaB",]
    # # kpsc_axis = np.empty(len(kpsc_pathogens), dtype=object)
    # # # season age plots in row 1
    # # season_age_axes = np.empty(len(kpsc_pathogens), dtype=object)
    # # for i, pathogen in enumerate(kpsc_pathogens):
    # #     incax = fig.add_subplot(gs[0, i])
    # #     kpsc_axis[i] = incax
    # #     # color = colors[i]
    # #     last_pre_time, rebound_time = kpsc_proportion_positive_incidence_plot(
    # #         incax, pathogen=pathogen, AGE_GROUP_NAMES=AGE_GROUP_NAMES, title="",
    # #         color="k", aggregation="MS", factor=100000,
    # #         annotations="simple", definition="", label="Data", hosp=True, dedup=True)
    # #     # shade pink for period of suppression
    # #     incax.axvspan(last_pre_time, rebound_time, color='red', alpha=0.1, linewidth=0)
    # #     incax.set_yticklabels([])
    # #     incax.set_xticklabels([])
    # #     incax.set_xlim(pd.to_datetime("2015-05-01"), pd.to_datetime("2025-10-01"))
    # #     # Remove all spines except bottom
    # #     incax.spines['top'].set_visible(False)
    # #     incax.spines['right'].set_visible(False)
    # #     incax.spines['left'].set_visible(False)
    # #     incax.set_ylabel("")
    # #     incax.set_yticks([])
    # #     if i==0:
    # #         incax.set_ylabel("KPSC", rotation=0, ha='right', labelpad=25)
    # #         incax2 = incax.twinx()
    # #         incax2.set_ylabel("Estimated\n+ve hospitalizations", rotation=90, va='center', fontsize=6)
    # #         incax2.set_yticks([])
    # #         incax2.spines['right'].set_visible(False)
    # #         incax2.spines['left'].set_visible(True)
    # #         incax2.spines['top'].set_visible(False)
    # #         incax2.yaxis.set_label_position('left')
    # #         incax2.yaxis.tick_left()
    # #     incax.set_title(short_names.get(pathogen, pathogen))
    # #     incax.set_xticks(pd.to_datetime(["2016-01-01", "2017-01-01", "2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01",]))
    # #     incax.set_xticklabels(["", "2017", "", "2019", "", "2021", "", "2023", "", "2025",], fontsize=6)
    # #     for label in incax.get_xticklabels():
    # #         label.set_rotation(45)
    # #         label.set_horizontalalignment('right')
    # #         label.set_transform(label.get_transform() + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans))
    # #     ageax = fig.add_subplot(gs[1, i])
    # #     season_age_axes[i] = ageax
    # #     plot_relative_age_incidence(ageax, pathogen, group_names=["<1y","<5y"], aggregation="YS-OCT")
    # #     ageax.set_xticklabels(["", "2016/17", "", "2018/19", "", "2020/21", "", "2022/23", "", "2024/25",], fontsize=6)
    # #     ageax.set_xlim(pd.to_datetime("2015-05-01"), pd.to_datetime("2025-10-01"))
    # #     for label in ageax.get_xticklabels():
    # #         label.set_rotation(45)
    # #         label.set_horizontalalignment('right')
    # #         label.set_transform(label.get_transform() + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans))
    # #     ageax.axvspan(last_pre_time, rebound_time, color='red', alpha=0.1, linewidth=0)
    # #     # add grid
    # #     ageax.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.3)
    # #     ageax.grid(axis='x', linestyle='-', linewidth=0.5, alpha=0.3)
    # #     ageax.set_ylim(0.0, 0.5)
    # #     ageax.set_yticks([0,0.1,0.2,0.3,0.4,0.5])
    # #     ageax.set_yticklabels(["0.0","","","","","0.5"], fontsize=6)
    # #     if i>0:
    # #         ageax.set_yticklabels(["","","","","",""], fontsize=6)
    # # season_age_axes[0].set_ylabel("KPSC", rotation=0, ha='right', labelpad=16)
    # # sax2 = season_age_axes[0].twinx()
    # # sax2.set_ylabel("Proportion of\nhospitalizations", rotation=90, va='center', fontsize=6, labelpad=16)
    # # sax2.set_yticks([])
    # # sax2.spines['right'].set_visible(False)
    # # sax2.spines['left'].set_visible(True)
    # # sax2.spines['top'].set_visible(False)
    # # sax2.yaxis.set_label_position('left')
    # # sax2.yaxis.tick_left()
    # # # put legend in first plot
    # # legend = season_age_axes[-1].legend(loc='best', fontsize=6)
    # # legend.get_frame().set_facecolor('white')
    # # legend.get_frame().set_edgecolor('black')
    # # legend.get_frame().set_alpha(1)
    # # legend.get_frame().set_linewidth(0.5)
    # # legend.get_frame().set_boxstyle('square,pad=0')
    # # kpsc_axis[0].text(-0.5, 1.1, "A", transform=kpsc_axis[0].transAxes, fontsize=16, fontweight="bold")
    # # season_age_axes[0].text(-0.5, 1.1, "B", transform=season_age_axes[0].transAxes, fontsize=16, fontweight="bold")
    # # plt.savefig("Figures/KPSC_and_age_incidence.png", dpi=500)

    # # # #### sesonal maximum and minimum immunity vs r0 plot
    # fig, ax = plt.subplots(1,2,figsize=(6.5,3), layout="constrained", sharey=False, sharex=True)
    # for source, color in zip(sources, colors):
    #     print(source.controls.pathogen.full_name)
    #     plot_r0_vs_population_immunity(ax[0], source, color, POINTS, STATE0, r0_base=15.24, NAG=NAG, n_samples=2000, summary="min")
    #     plot_r0_vs_population_immunity(ax[1], source, color, POINTS, STATE0, r0_base=15.24, NAG=NAG, n_samples=2000, summary="max")
    # for fit_ax in ax:
    #     x = np.linspace(1, 7, 100)
    #     y = 1 - 1 / x
    #     fit_ax.plot(x, y, color='k', linewidth=0.3, zorder=0)
    #     # label with "1 - 1/R0" in the middle of the line
    #     fit_ax.text(3.5, 1-1/3.5, r"$1 - \frac{1}{R_0}$", rotation=0, fontsize=11, color='k', ha='right', va='bottom', zorder=1)
    #     # build custom legend with colored squares
    #     handles = [plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=color, markersize=8) for color in colors]
    #     labels = [nice_names.get(pathogen, pathogen) for pathogen in pathogens]
    #     fit_ax.legend(handles, labels, frameon=False, fontsize=6, loc='lower right')
    #     fit_ax.set_xscale('log')
    #     fit_ax.set_xticks([1,2,3,4,5,6,7,])
    #     fit_ax.set_xticklabels([1,2,3,4,5,6,7,])
    #     fit_ax.set_xlim(1, 7)
    #     fit_ax.set_ylim(0, 0.95)
    #     fit_ax.set_xlabel("Basic reproduction number (log scale)")
    # ax[0].set_ylabel("Seasonal maximum of\neffective population immunity")
    # ax[1].set_ylabel("Seasonal minimum of\neffective population immunity")
    # plt.savefig("Figures/R0_vs_population_immunity_min_max.png", dpi=500)

    # ### suppression order heatmaps with tropical and nontropical
    # # fig, ax = plt.subplots(1,3,figsize=(6.5,3), layout="constrained", sharey=True, sharex=True)
    # # plot_suppression_rank_heatmap(ax[0], flunet_pathogens, tropical="All", pvals=False, zhao_definition=args.zhao_definition)
    # # ax[0].set_title("All")
    # # plot_suppression_rank_heatmap(ax[1], flunet_pathogens, tropical="Tropical", pvals=False, zhao_definition=args.zhao_definition)
    # # ax[1].set_title("Tropical")
    # # im = plot_suppression_rank_heatmap(ax[2], flunet_pathogens, tropical="Nontropical", pvals=False, zhao_definition=args.zhao_definition)
    # # ax[2].set_title("Nontropical")
    # # ax[0].set_ylabel("Re-emerging after")
    # # ax[1].set_xlabel("Re-emerging before")
    # # # add colorbar
    # # cbar = fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6)
    # # cbar.set_label("Frequency")
    # # plt.savefig(f"Figures/Suppression_rank_heatmap_tropical{zhao_suffix}.png", dpi=500)

    # # # 1) % of all cases occurring in previously-infected individuals
    # # # 2) % of all transmission coming from previously-infected individuals
    # # for i, source in enumerate(sources):
    # #     pathogen, lockdown, option1, option2 = source.controls.legacy_options()
    # #     seed, prune = source.seed, source.prune
    # #     # get maximum relative susceptibility
    # #     from likelihood import run_simulation
    # #     _, _x, _ = load_optimization_results("emcee_median_", pathogen, seed, lockdown, option1, option2)
    # #     params = x_to_params(_x, pathogen, lockdown, option1, option2, NAG=NAG)
    # #     solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
    # #     values = solution.ys.T
    # #     shaped_values = values[1:, :].reshape((1+2*N_S, NAG, -1))
    # #     # only pre-pandemic
    # #     shaped_values = shaped_values[:, :, (POINTS < date_to_t('2020-03-01'))]
    # #     infectious = shaped_values[1:2*N_S:2, :, :]
    # #     susceptible = shaped_values[0:2*N_S:2, :, :]
    # #     all_infectious = (params[7][:, :, None] * infectious).sum(axis=0)
    # #     infected_before = infectious.copy()
    # #     infected_before = infected_before.at[0].set(0)
    # #     all_infectious_before = (params[7][:, :, None] * infected_before).sum(axis=0)
    # #     population_size = calculate_population_size(values, NAG=NAG)[POINTS < date_to_t('2020-03-01')]
    # #     foi_matrix = params[4] * params[3][:, :, None] * all_infectious[None, :, :] / jnp.sum(population_size, axis=1)[None, None, :]
    # #     infections_matrix = params[6][:, None, None, None] * foi_matrix[None, :, :, :] * susceptible[:, :, None, :]
    # #     foi_matrix_before = params[4] * params[3][:, :, None] * all_infectious_before[None, :, :] / jnp.sum(population_size, axis=1)[None, None, :]
    # #     infections_matrix_before = params[6][:, None, None, None] * foi_matrix_before[None, :, :, :] * susceptible[:, :, None, :]

    # #     infected_infected_before = (infectious[1:].sum(axis=(0,1)) / infectious.sum(axis=(0,1))).mean()
    # #     infections_from_infected_before = (infections_matrix_before.sum(axis=(0,1)) / infections_matrix.sum(axis=(0,1))).mean()
    # #     print(f"{pathogen}: {infected_infected_before:.4f}, {infections_from_infected_before:.4f}")

    # # susceptibility by age pre mid and post figure
    # # medians_and_cis = get_age_susceptibility_over_time(sources, POINTS, STATE0, NAG)

    # # pre_median, pre_lower, pre_upper = medians_and_cis[:, :, :, 0]
    # # mid_median, mid_lower, mid_upper = medians_and_cis[:, :, :, 1]
    # # post_median, post_lower, post_upper = medians_and_cis[:, :, :, 2]

    # # fig, axes = plt.subplots(2, 3, figsize=(6.5, 2), sharey=True, sharex=True)
    # # for i, pathogen in enumerate(pathogens):
    # #     ax = axes[i // 3, i % 3]
    # #     ax.scatter(np.arange(len(AGE_GROUP_NAMES))-0.1, pre_median[i], color='k', label="2017-07-01", marker='s', s=3)
    # #     ax.scatter(np.arange(len(AGE_GROUP_NAMES)), mid_median[i], color='hotpink', label="2021-07-01", marker='s', s=3)
    # #     ax.scatter(np.arange(len(AGE_GROUP_NAMES))+0.1, post_median[i], color='silver', label="2024-07-01", marker='s', s=3)
    # #     for ag in range(len(AGE_GROUP_NAMES)):
    # #         ax.plot([ag-0.1, ag-0.1], [pre_lower[i, ag], pre_upper[i, ag]], color='k', linewidth=0.7)
    # #         ax.plot([ag, ag], [mid_lower[i, ag], mid_upper[i, ag]], color='hotpink', linewidth=0.7)
    # #         ax.plot([ag+0.1, ag+0.1], [post_lower[i, ag], post_upper[i, ag]], color='silver', linewidth=0.7)
    # #     ax.set_title(short_names.get(pathogen, pathogen))
    # #     ax.set_xticks(np.arange(len(AGE_GROUP_NAMES)))
    # #     ax.set_xticklabels(AGE_GROUP_NAMES, rotation=45, ha='right', fontsize=6)
    # #     ax.grid(axis='y', linestyle='-', linewidth=0.5, alpha=0.3)
    # #     ax.grid(axis='x', linestyle='-', linewidth=0.5, alpha=0.3)
    # #     ax.tick_params(axis='y', labelsize=6)
    # # legend = axes[0,-1].legend(fontsize=6,)
    # # legend.get_frame().set_facecolor('white')
    # # legend.get_frame().set_edgecolor('black')
    # # legend.get_frame().set_alpha(1)
    # # legend.get_frame().set_linewidth(0.5)
    # # legend.get_frame().set_boxstyle('square,pad=0')
    # # # increase whitespace between rows
    # # plt.subplots_adjust(hspace=0.4)
    # # plt.savefig("Figures/age_susceptibility_by_times2test.png", dpi=300, bbox_inches='tight')

    # ## age differences over time
    # # age_inc = np.zeros((len(pathogens), 10, 3))

    # # for pathogen in pathogens:
    # #     _, ax = plt.subplots(figsize=(4, 3))
    # #     cum_incidence = plot_relative_age_incidence(ax, pathogen, group_names=["<1y","<5y"], aggregation="YS-OCT")
    # #     inc_under1 = cum_incidence["3-11m"]
    # #     inc_under5 = cum_incidence["1-4y"]
    # #     total_inc = cum_incidence[">=65y"]
    # #     age_inc[pathogens.index(pathogen), :, 0] = np.floor(inc_under1)
    # #     age_inc[pathogens.index(pathogen), :, 1] = np.floor(inc_under5)
    # #     age_inc[pathogens.index(pathogen), :, 2] = np.floor(total_inc)

    # # print(age_inc[0,:,1:])

    # # import statsmodels.api as sm

    # # for i, pathogen in enumerate(pathogens):
    # #     # 2. Transform to [successes, failures] for statsmodels
    # #     successes = age_inc[i,:, 0]
    # #     totals = age_inc[i,:, -1]
    # #     proportions = successes / totals

    # #     baseline_prop = proportions[0:5]
    # #     baseline_totals = totals[0:5]

    # #     results = []

    # #     # 3. Loop through the test years
    # #     for j in range(6, 10):
    # #         test_prop = proportions[j:j+1]
    # #         test_totals = totals[j:j+1]

    # #         # Combine baseline with the 1 test year
    # #         endog = np.concatenate((baseline_prop, test_prop))
    # #         weights = np.concatenate((baseline_totals, test_totals))

    # #         # Create the predictor variable
    # #         exog = np.array([0, 0, 0, 0, 0, 1])
    # #         exog = sm.add_constant(exog)

    # #         # 4. Fit the model using var_weights
    # #         model = sm.GLM(endog, exog, family=sm.families.Binomial(), var_weights=weights)
    # #         fit = model.fit(scale='X2')

    # #         # 5. Extract Predictions and 95% Confidence Intervals
    # #         # exog=[1, 0] represents the baseline, exog=[1, 1] represents the test year
    # #         pred_base = fit.get_prediction([1, 0]).summary_frame(alpha=0.05)
    # #         pred_test = fit.get_prediction([1, 1]).summary_frame(alpha=0.05)

    # #         base_mean = pred_base['mean'].values[0]
    # #         base_ci_low = pred_base['mean_ci_lower'].values[0]
    # #         base_ci_upp = pred_base['mean_ci_upper'].values[0]

    # #         test_mean = pred_test['mean'].values[0]
    # #         test_ci_low = pred_test['mean_ci_lower'].values[0]
    # #         test_ci_upp = pred_test['mean_ci_upper'].values[0]

    # #         p_val = fit.pvalues[1]
    # #         dispersion = fit.scale

    # #         results.append({
    # #             'Test Year': j,
    # #             'Baseline': f"{base_mean:.1%}",
    # #             'Base 95% CI': f"[{base_ci_low:.1%} - {base_ci_upp:.1%}]",
    # #             'Test Prop': f"{test_mean:.1%}",
    # #             'Test 95% CI': f"[{test_ci_low:.1%} - {test_ci_upp:.1%}]",
    # #             'Dispersion': round(dispersion, 2),
    # #             'P-Value': round(p_val, 4),
    # #             'Sig.': "Yes" if p_val < 0.05 else "No"
    # #         })

    # #     # 5. Display the results
    # #     results_df = pd.DataFrame(results)
    # #     print(f"\nResults for {pathogen}:")
    # #     print(results_df.to_string(index=False))

    # # Regression
    # # r0srels = np.zeros((6, 3))
    # # seasonwane = np.zeros((6,3))
    # # ageobssect = np.zeros((6,3))
    # # badageobssect = np.zeros((6,3))
    # # all_x = np.zeros((6, 21))
    # # suppression = np.zeros(6)
    # # excess_sus = np.zeros(6)

    # # transmission_under5 = np.zeros(6)
    # # transmission_under18 = np.zeros(6)

    # # from sim_grid import extract_target_value_from_data

    # # for i, pathogen, seed, option2, prune in zip(range(6), pathogens, seeds, option2s, pruners):
    #     # x = consistent_x_from_DE(pathogen, lockdown, option1, option2, seed, NAG=NAG, prefix="emcee_median_")
    #     # r0 = np.log(r0_base * x[2] / x[0])
    #     # # find srel1 and srel2
    #     # srel1 = x[7]
    #     # srel2 = x[8]
    #     # r0srels[i,:] = [r0, srel1, srel2]
    #     # # find seasonality, offset, and waning
    #     # seasonwane[i,:] = [x[3], x[4], x[6]]
    #     # ageobssect[i,:] = [x[14], x[15], x[-1]]
    #     # badageobssect[i,:] = [x[17], x[18], x[19]]
    #     # all_x[i,:] = x
    #     # all_x[i,2] = np.log(all_x[i,2])
    #     # # get suppression time
    #     # suppression[i] = extract_target_value_from_data(pathogen, "suppression_length")
    #     # # get maximum relative susceptibility
    #     # from likelihood import run_simulation
    #     # _, _x, _ = load_optimization_results("emcee_median_", pathogen, seed, lockdown, option1, option2)
    #     # params = x_to_params(_x, pathogen, lockdown, option1, option2, NAG=NAG)
    #     # solution = run_simulation(params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG)
    #     # population_size = calculate_population_size(solution.ys.T, NAG=NAG)
    #     # sus = susceptibility(solution, params).sum(axis=1)/population_size.sum(axis=1)
    #     # rel_sus = sus / sus.mean()
    #     # excess_sus[i] = rel_sus.max()

    # #     print(option1, option2)
    # #     inf_matrix, _ = get_infection_matrix(source, NAG, CENSUS_AGE_POP, samples=None, hospitalizations=False, prefix="emcee_median_")
    # #     transmission_under5[i] = inf_matrix[:,:3].sum() / inf_matrix.sum()
    # #     transmission_under18[i] = inf_matrix[:,:4].sum() / inf_matrix.sum()
    # # print(transmission_under5)
    # # print("Fold-difference under 5:", transmission_under5.max() / transmission_under5.min())
    # # print(transmission_under18)
    # # print("Fold-difference under 18:", transmission_under18.max() / transmission_under18.min())

    # # # linear regression of suppression vs r0 and srels
    # # from sklearn.linear_model import LinearRegression
    # # X = r0srels
    # # y = suppression
    # # # scale X and y to have mean 0 and std 1
    # # X = (X - X.mean(axis=0)) / X.std(axis=0)
    # # y = (y - y.mean()) / y.std()
    # # reg = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients: {reg.coef_}, intercept: {reg.intercept_}")
    # # print(f"R^2: {reg.score(X, y)}")

    # # # scale X and excess_sus to have mean 0 and std 1
    # # y = (excess_sus - excess_sus.mean()) / excess_sus.std()
    # # susreg = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (excess susceptibility): {susreg.coef_}, intercept: {susreg.intercept_}")
    # # print(f"R^2: {susreg.score(X, y)}")

    # # X = (seasonwane - seasonwane.mean(axis=0)) / seasonwane.std(axis=0)
    # # y = (suppression - suppression.mean()) / suppression.std()
    # # reg2 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (seasonality, offset, waning): {reg2.coef_}, intercept: {reg2.intercept_}")
    # # print(f"R^2: {reg2.score(X, y)}")

    # # y = (excess_sus - excess_sus.mean()) / excess_sus.std()
    # # susreg2 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (excess susceptibility): {susreg2.coef_}, intercept: {susreg2.intercept_}")
    # # print(f"R^2: {susreg2.score(X, y)}")

    # # X = (ageobssect - ageobssect.mean(axis=0)) / ageobssect.std(axis=0)
    # # y = (suppression - suppression.mean()) / suppression.std()
    # # reg3 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (age_obs1, age_obs2, age_obs7): {reg3.coef_}, intercept: {reg3.intercept_}")
    # # print(f"R^2: {reg3.score(X, y)}")
    # # y = (excess_sus - excess_sus.mean()) / excess_sus.std()
    # # susreg3 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (excess susceptibility): {susreg3.coef_}, intercept: {susreg3.intercept_}")
    # # print(f"R^2: {susreg3.score(X, y)}")

    # # X = (badageobssect - badageobssect.mean(axis=0)) / badageobssect.std(axis=0)
    # # y = (suppression - suppression.mean()) / suppression.std()
    # # reg4 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (bad_age_obs1, bad_age_obs2, bad_age_obs3): {reg4.coef_}, intercept: {reg4.intercept_}")
    # # print(f"R^2: {reg4.score(X, y)}")
    # # y = (excess_sus - excess_sus.mean()) / excess_sus.std()
    # # susreg4 = LinearRegression().fit(X, y)
    # # print(f"Regression coefficients (excess susceptibility): {susreg4.coef_}, intercept: {susreg4.intercept_}")
    # # print(f"R^2: {susreg4.score(X, y)}")

    # # # ElasticNet version
    # # from sklearn.linear_model import ElasticNet
    # # from sklearn.preprocessing import StandardScaler

    # # scaler = StandardScaler()
    # # all_x_scaled = scaler.fit_transform(all_x)

    # # for alpha in 10**(np.linspace(-1, 3, 100)):
    # #     en = ElasticNet(alpha=alpha, l1_ratio=1).fit(all_x_scaled, suppression)
    # #     if np.sum(np.abs(en.coef_)>0)==4:
    # #         print(f"ElasticNet coefficients (all parameters) for alpha={alpha}: {en.coef_}, intercept: {en.intercept_}")
    # #         print(f"R^2: {en.score(all_x_scaled, suppression)}")
    # #         break
    # #     else:
    # #         print(alpha, np.sum(np.abs(en.coef_)>0))

    # # for alpha in 10**(np.linspace(-5, 0, 100)):
    # #     susen = ElasticNet(alpha=alpha, l1_ratio=1).fit(all_x_scaled, excess_sus)
    # #     if np.sum(np.abs(susen.coef_)>0)==4:
    # #         print(f"ElasticNet coefficients (excess susceptibility) for alpha={alpha}: {susen.coef_}, intercept: {susen.intercept_}")
    # #         print(f"R^2: {susen.score(all_x_scaled, excess_sus)}")
    # #         break
    # #     else:
    # #         print(alpha, np.sum(np.abs(susen.coef_)>0))
    # # # en3 = ElasticNet(alpha=0.2, l1_ratio=0.5).fit(all_x, suppression)
    # # # print(f"ElasticNet coefficients (all parameters): {en3.coef_}, intercept: {en3.intercept_}")
    # # # print(f"R^2: {en3.score(all_x, suppression)}")
    # # # susen3 = ElasticNet(alpha=0.01, l1_ratio=0.5).fit(all_x, excess_sus)
    # # # print(f"ElasticNet coefficients (excess susceptibility): {susen3.coef_}, intercept: {susen3.intercept_}")
    # # # print(f"R^2: {susen3.score(all_x, excess_sus)}")

    # ### plotting population susceptibility
    # # fig, fit_ax = plt.subplots(1, 1, figsize=(3.5, 3.5), layout="constrained", sharex=False, sharey=False)
    # # r0_values_by_pathogen = {}
    # # immunity_values_by_pathogen = {}
    # # for source, color in zip(sources, colors):
    # #     pathogen = source.controls.pathogen.full_name
    # #     start_time = time.time()
    # #     print(f"plotting parameter scatter for {pathogen}...")
    # #     r0_values, immunity_values = plot_r0_vs_population_immunity(fit_ax, source, color, POINTS, STATE0, NAG=NAG, n_samples=10000)
    # #     r0_values_by_pathogen[pathogen] = r0_values
    # #     immunity_values_by_pathogen[pathogen] = immunity_values
    # #     end_time = time.time()
    # #     print(f"Finished plotting parameter scatter for {pathogen} in {end_time - start_time:.2f} seconds.")
    # # x = np.linspace(1, 10, 100)
    # # y = 1 - 1 / x
    # # fit_ax.plot(x, y, color='k', linewidth=0.5, zorder=0)
    # # # label with "1 - 1/R0" in the middle of the line
    # # fit_ax.text(3.5, 1-1/3.5, r"$1 - \frac{1}{R_0}$", rotation=0, fontsize=11, color='k', ha='right', va='bottom', zorder=1)
    # # # build custom legend with colored squares
    # # handles = [plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=color, markersize=8) for color in colors]
    # # labels = [nice_names.get(pathogen, pathogen) for pathogen in pathogens]
    # # fit_ax.legend(handles, labels, frameon=False, fontsize=6, loc='lower right')
    # # fit_ax.set_xscale('log')
    # # fit_ax.set_xticks([1,2,3,4,5,6,7,8,9,10])
    # # fit_ax.set_xticklabels([1,2,3,4,5,6,7,8,9,10])
    # # fit_ax.set_xlim(1, 10)
    # # fit_ax.set_ylim(0, 0.95)
    # # fit_ax.set_xlabel("Basic reproduction number (log scale)")
    # # fit_ax.set_ylabel("Seasonal average population immunity to infection")
    # # plt.savefig(f"Figures/r0_vs_mean_population_immunity_{lockdown}.png", dpi=300)

    # # ### pre-2020 table
    # # lockdown = "Default"
    # # pathogens = ["RSV","Metapneumovirus","Parainfluenza3","Adenovirus","InfluenzaA","InfluenzaB",]
    # # option2s = ["2020-01-01maxagep028","2020-01-01fixage0maxagep006","2020-01-01maxagep004","2020-01-01maxagep003","2020-01-01maxagep035","2020-01-01maxagep035",]
    # # seeds = [260615, 260624, 260615, 260615, 260615, 260615,]
    # # pruners = [100, 100, 400, 400, 200, 100]

    # # print_parameter_table(sources, r0_base, NAG=NAG)

    # # fig, axes = plt.subplots(3, 2, figsize=(6.5, 6.5), layout="constrained", sharex=False, sharey=False)
    # # plot_phase_diagrams_from_chains(axes.flatten(), sources, POINTS, STATE0, AGE_GROUP_NAMES, NAG=NAG, n_samples=1, no_lockdown=True)
    # # plot_phase_diagrams_from_chains(axes.flatten(), sources, POINTS, STATE0, AGE_GROUP_NAMES, NAG=NAG, n_samples=1, no_lockdown=False)
    # # plt.savefig(f"Figures/phase_diagrams_w_no_lockdown.png", dpi=300)

    # # fig, axes = plt.subplots(3, 2, figsize=(6.5, 6.5), layout="constrained", sharex=False, sharey=False)
    # # plot_phase_diagram_distance(axes.flatten(), sources, POINTS, STATE0, AGE_GROUP_NAMES, NAG=NAG, n_samples=400)
    # # plt.savefig(f"Figures/phase_diagram_proportion_distance_w_exp_fit_logi_normed.png", dpi=300)

    # # fig, axes = plt.subplots(7, 6, figsize=(6.5, 6.5), sharex=False, sharey=False)
    # # arrange_phase_plots(fig, axes, sources, POINTS, STATE0, AGE_GROUP_NAMES, NAG=NAG)
    # # plt.tight_layout()
    # # plt.savefig(f"Figures/phase_diagrams_{lockdown}_age.pdf", dpi=300)

    # # Simulate multiple perturbations and random country contact matrices.
    # monthly_points = np.asarray(date_to_t(pd.date_range("2015-08-01", "2025-05-01", freq="MS")))
    # country_matrices = load_country_contact_matrices()
    # durations, countries = generate_perturbed_suppression_durations(
    #     sources, monthly_points, STATE0, {"F1": 0.3, "SEASONALITY": 0.3, "OFFSET": 0.3, "R1": 0.3},
    #     country_matrices, NAG=NAG, n_samples=32, rng=np.random.default_rng(args.seed),
    # )
    # fig, axes = plt.subplots(1, len(sources), figsize=(6.5, 2), layout="constrained")
    # plot_simulated_suppression_violin(axes, sources, durations, colors)
    # fig.savefig("Figures/simulated_suppression_violin.png", dpi=300)

    # # # Perturb one fitted parameter across all sources.
    # monthly_points = np.asarray(date_to_t(pd.date_range("2015-07-04", "2025-05-01", freq="MS")))
    # fig, ax = plt.subplots(figsize=(3.5, 3.5), layout="constrained")
    # plot_suppression_order_sensitivity(
    #     ax, sources, monthly_points, STATE0, "OFFSET", NAG=NAG, n_samples=400,
    # )
    # fig.savefig("Figures/suppression_duration_order_sensitivity_phase.png", dpi=300)

    # #### correlation matrix difference figure
    # fig, axes = plt.subplots(2, 3, figsize=(10, 4.5), layout="constrained", sharex=False, sharey=False)
    # alt_pruners = [100, 100, 400, 400, 200, 100]
    # for index, pathogen, option2, seed, prune, ax in zip(range(6), pathogens, option2s, seeds, pruners, axes.flatten()):
    #     print(f"Difference measures for {pathogen}...")
    #     chain2 = load_mcmc_chain(pathogen, seed, lockdown, option1, option2, just_chain=True, prune=prune, prefix="")
    #     chain1 = load_mcmc_chain(pathogen, [260615, 260624][pathogen=="Metapneumovirus"], ["Default", "ExponentialODipp25"][pathogen=="Metapneumovirus"], option1, "2020-01-01"+option2, just_chain=True, prune=alt_pruners[index], prefix="")
    #     param_names1, _ = parameters_names_bounds(pathogen, "Default", "dedupsac", "2020-01-01"+option2, NAG=NAG)
    #     param_names2, _ = parameters_names_bounds(pathogen, lockdown, "dedupsac", option2, NAG=NAG)
    #     select_param_names = [param_name for param_name in param_names1 if param_name in param_names2]
    #     compare_mcmc_chains(chain1, chain2, param_names1, param_names2, select_param_names)
    #     frob_norm_diff = plot_correlation_matrix_difference(ax, chain1, chain2, param_names1, param_names2, select_param_names, cbar=index % 3 == 2)
    #     ax.set_title(short_names.get(pathogen, pathogen)+str(f" (norm change: {frob_norm_diff:.3f})"), fontsize=8)
    # plt.savefig(f"Figures/correlation_matrix_difference_DESnooker_2x3.png", dpi=300)

    # # # ==========================================
    # # # Figure 2: Fits and Susceptibility Figure
    # # # ==========================================
    # # sample_size = 400
    # # fig = plt.figure(figsize=(6.5,7), layout="constrained")
    # # subfigs = fig.subfigures(4, 1, height_ratios=[2.3, 5, 1.15, 0.1])

    # # axes_A = subfigs[0].subplots(2, 3, sharex=True)
    # # plot_fits_and_sus(axes_A, sources, POINTS, STATE0, PERIOD, daily_hospitalization_rates, colors, NAG=NAG, n_samples=sample_size)
    # # subfigs[0].supylabel("Monthly incidence\n(per 100,000)", fontsize=8, x=0.03, va='center', ha='center')

    # # axes_B = subfigs[1].subplots(7, 6, sharex=False, sharey=False)
    # # plot_fits(axes_B, sources, POINTS, STATE0, daily_hospitalization_rates, AGE_GROUP_NAMES, AGE_GROUPS, NAG=NAG, n_samples=sample_size, load_data=False, save_data=True, colors=colors)
    # # for ax in axes_B[6, :]:
    # #     ax.set_xticklabels([])

    # # axes_C = subfigs[2].subplots(1, 6, sharex=False, sharey=False)
    # # for source, ax in zip(sources, axes_C):
    # #     plot_susceptibility(ax, source, POINTS, STATE0, PERIOD, AGE_GROUP_NAMES, NAG=NAG, n_samples=sample_size)
    # #     ax.set_xticks(pd.to_datetime([
    # #         "2016-01-01", "2017-01-01", "2018-01-01", "2019-01-01", "2020-01-01",
    # #         "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"
    # #     ]))
    # #     ax.set_xticklabels(["", "2017", "", "2019", "", "2021", "", "2023", "", "2025"], fontsize=6)
    # #     ax.tick_params(axis='y', labelsize=6)
    # #     ax.set_ylim(0.5, 1.5)
    # #     ax.set_yticks([0.5, 1.0, 1.5])
    # #     for label in ax.get_xticklabels():
    # #         label.set_rotation(45)
    # #         label.set_horizontalalignment('right')
    # #         label.set_transform(label.get_transform() + mtransforms.ScaledTranslation(5 / 72.0, 3 / 72.0, fig.dpi_scale_trans))
    # # axes_C[0].set_ylabel("Relative\nsusceptibility", fontsize=6)
    # # legend_handles = [
    # #     Patch(facecolor=color, label=name)
    # #     for name, color in zip(nice_age_group_names, hsv_colors)
    # # ]
    # # subfigs[3].legend(
    # #     handles=legend_handles,
    # #     loc="center",
    # #     ncol=len(nice_age_group_names),
    # #     fontsize=6,
    # #     frameon=False,
    # #     handletextpad=0.4,
    # #     columnspacing=1.2
    # # )
    # # # label panels A, B, C
    # # axes_A[0, 0].text(-0.35, 1.15, "A", transform=axes_A[0, 0].transAxes, fontsize=16, fontweight="bold")
    # # axes_B[0, 0].text(-0.7, 1.15, "B", transform=axes_B[0, 0].transAxes, fontsize=16, fontweight="bold")
    # # axes_C[0].text(-0.7, 1.15, "C", transform=axes_C[0].transAxes, fontsize=16, fontweight="bold")

    # # plt.savefig("Figures/fits_figure_combined.pdf", dpi=500, bbox_inches='tight')

    # # # # plot_mcmc_corner(sources[0], NAG=NAG)

    # # # # fig, ax = plt.subplots(figsize=(3,3))
    # # # # im = plot_suppression_rank_heatmap(ax, flunet_pathogens, zhao_definition=args.zhao_definition)
    # # # # # ax.set_title("How often does y re-emerge before x?")
    # # # # ax.set_ylabel("How often does...")
    # # # # ax.set_xlabel("re-emerge after ...?")
    # # # # plt.tight_layout()
    # # # # plt.savefig(f"Figures/suppression_rank_heatmap{zhao_suffix}.png", dpi=300)

    # # # # # ## plot MCMC corners and traces for all pathogens
    # for source in sources:
    #     pathogen, lockdown, option1, option2 = source.controls.legacy_options()
    #     seed = source.seed
    #     plot_mcmc_corner(source, NAG=NAG)
    #     fig, axes = plt.subplots(4, 4, figsize=(13.3,7.5), sharex=True)
    #     # Calculate this once to avoid repeating the function call
    #     n_params = len(parameters_names_bounds(source.controls, NAG=NAG)[0])
    #     plot_mcmc_traces(axes.flatten(), source, NAG=NAG)
    #     fig.suptitle(f"MCMC traces for {nice_names.get(pathogen, pathogen)}", fontsize=16)
    #     for i, ax in enumerate(axes.flatten()):
    #         if i >= n_params:
    #             ax.axis('off')
    #     for col in range(axes.shape[1]):
    #         for row in reversed(range(axes.shape[0])):
    #             flat_idx = row * axes.shape[1] + col
    #             if flat_idx < n_params:
    #                 axes[row, col].tick_params(labelbottom=True)
    #                 axes[row, col].set_xlabel("Iteration number")
    #                 break
    #     plt.tight_layout()
    #     plt.savefig(f"Figures/mcmc_traces_{pathogen}_{lockdown}_{option1}_{option2}_{seed}_slide2.png", dpi=300)
    #     plt.close()

    # # ## Generate supplemental figures of all FluNet timeseries
    # # save_FluNet_timeseries_figures(flunet_pathogens, zhao_definition=args.zhao_definition)

    # # # ## Generate Figure 2: age-structured fits figure
    # # # fig, axes = plt.subplots(7, 6, figsize=(6.5,6.5), layout="constrained")
    # # # plot_fits(axes, sources, POINTS, STATE0, daily_hospitalization_rates, AGE_GROUP_NAMES, AGE_GROUPS, NAG=NAG, n_samples=400, load_data=True)
    # # # fig.text(0.001, 0.5, 'Estimated incidence of hospitalization per 100k members', va='center', rotation='vertical')
    # # # plt.savefig(f"Figures/age_structured_fits.png", dpi=300)

    # # # # ## Generate Figure 3: age infection figure
    # # fig = plt.figure(figsize=(5, 7), layout="constrained")
    # # plot_age_figure(fig, sources, colors, NAG, CENSUS_AGE_POP, AGE_GROUP_NAMES, POINTS, STATE0, age_adjusted=False, logD=True, samples=400, load_data=True, prefix="")
    # # plt.savefig(f"Figures/Figure3.png", dpi=300)

    # # # Generate Figure 4: immunity cascade figure
    # # fig, axes = plt.subplots(6,7, figsize=(4, 5), layout="constrained", sharex=False, sharey=False)
    # # plot_immunity_cascade(axes, sources, POINTS, STATE0, AGE_GROUP_NAMES, NAG=NAG, n_samples=400, save_data=True, kpsc_incidence=True)
    # # for ax in axes[-1,:]:
    # #     ax.set_xticklabels(["No imm.", "+ I. exp.", "+ D. exp.", "+ D. age"][::-1], fontsize=6, rotation=90, ha='center')
    # # plt.savefig(f"Figures/immunity_cascade_{lockdown}_log_twopart.png", dpi=300)

    # # # Generate Figure 5: age group heatmaps and line of best fit
    # # from sim_grid import generate_2d_heatmap_plot
    # # good_simulations = load_analysis_sources(args.config, "sim_grid")
    # # run_save_path = "Outputs/sim_grid_lh_n80000_chunk10000_seed260728_lockdownExponentialODipp25_2d"
    # # fig = plt.figure(figsize=(5.25, 4.5))
    # # plot_heatmaps_and_best_fit(fig, sources, colors, run_save_path, good_simulations, r0_base, NAG=NAG, fit_line=False)
    # # plt.savefig(f"Figures/heatblobs.pdf", dpi=1000)
    # # plt.close()
