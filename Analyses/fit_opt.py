## BJS Jan 2025
## Fitting models to data using out-of-the-box optimisation tools
# set jax to use 64 bit precision

import jax

# jax.config.update("jax_enable_x64", True)
print(f"Devices found: {jax.devices()}")
import os
import pickle
import re
import sys
import time

import jax.numpy as jnp
import numpy as np
import pandas as pd

print(f"My PID is: {os.getpid()}")
if "Cuda" in str(jax.devices()):
    print(f"Physical GPU assigned by Slurm: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

from data_processing import calculate_proportion_positive_incidence
from control_parameters import (
    ControlParameters,
    add_control_arguments,
    controls_from_args,
)
from likelihood import (
    SIS_likelihood,
    maximum_test_count,
    peaks_and_times_likelihood,
    run_simulation,
)
from Parameters.times_and_contacts import *
from plotting import calculate_observations_per_season, get_season_start
from utils import *

# import scipy as sp
# import multiprocessing


def get_likelihood(
    pathogen,
    lockdown=None,
    option1=None,
    option2=None,
    import_multiplier=1e-9,
    normalize=True,
    hosp=True,
    constant_step=False,
    hessian=False,
    NAG=7,
    AGE_GROUPS=None,
    CENSUS_AGE_POP=None,
    first_infection_bounds=None,
    attack_rate_bounds=None,
    birth_rate_multiplier=1.0,
    coupling_scale=1.0,
    rho_scale=1.0,
    contact_matrix=None,
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        if pathogen.fixed_age_index is not None and pathogen.fixed_age_index >= NAG:
            raise ValueError("fixed_age_index must be less than NAG")
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    if "cvx" in option1:
        from data_processing import validate_covid_exclusion_data

        validate_covid_exclusion_data(
            dedup="dedup" in option1,
            dpx="dpx" in option1,
            sac="sac" in option1,
            hosp=hosp,
            NAG=NAG,
            detrend="detrend" in option1,
        )
    if "mty" in option1 and ("sac" not in option1 or NAG != 7):
        raise ValueError("Mistry demographics require seven school-age groups")
    if not np.isfinite(coupling_scale) or not 0 <= coupling_scale <= 1:
        raise ValueError("coupling_scale must be finite and within [0, 1].")
    if not np.isfinite(rho_scale) or not 0 <= rho_scale <= 1:
        raise ValueError("rho_scale must be finite and within [0, 1].")
    if "bb" in option1 and "ximm" in option1:
        raise ValueError(
            "Beta-binomial and cross-immunity targets must be fit separately."
        )
    if "bb" in option1 and any(
        marker in option1
        for marker in (
            "incidence_data",
            "peaks_and_times",
            "combo",
            "youngest",
            "oldest",
        )
    ):
        raise ValueError(
            "Beta-binomial likelihood is only supported for the hospitalization positivity model."
        )
    ### load data and parameters
    start_date = "2015-07-04"
    end_date = "2025-05-01"
    # check if option1 is in date format with regex
    if re.match(r"\d{4}-\d{2}-\d{2}", option1):
        start_date = option1[0:10]
    if re.match(r"\d{4}-\d{2}-\d{2}", option2):
        end_date = option2[0:10]
        option2 = option2[10:]

    if end_date < "2024-10-01":
        mask = [0, 0]
    else:
        mask = [3135, 3288]

    START = pd.to_datetime(start_date)
    END = pd.to_datetime(end_date)
    PERIOD = pd.date_range(start=START, end=END, freq="D")
    POINTS = np.array(date_to_t(PERIOD))
    FULL_PERIOD = pd.date_range(start=pd.to_datetime("1970-01-01"), end=END, freq="D")
    FULL_POINTS = np.array(date_to_t(FULL_PERIOD))

    N_S = 3
    if "months" in option1:
        from Parameters.census_population import AGING_RATE_months as AGING_RATE
    elif "sac" in option1:
        from Parameters.census_population import AGING_RATE_sac as AGING_RATE
    elif NAG > 7:
        from Parameters.census_population import AGING_RATE_split as AGING_RATE
    else:
        from Parameters.census_population import AGING_RATE
    if contact_matrix is not None:
        CONTACT_MATRIX = jnp.asarray(contact_matrix)
        if CONTACT_MATRIX.shape != (NAG, NAG):
            raise ValueError("contact_matrix must have shape (NAG, NAG).")
    elif "months" in option1:
        CONTACT_MATRIX = jnp.asarray(
            pd.read_csv(
                "Data/Processed/contact_matrices/MONTHS_contact_all_US_Census.csv",
                delimiter=",",
                header=None,
            ).values
        )
    else:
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
    BIRTH_RATE = jnp.asarray(
        np.genfromtxt("Data/Processed/birth_rate_daily.csv", delimiter=",")
    )
    if "incidence_data" in option1:
        if "old" in option1:
            REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data_full = (
                pathogen_parameters(
                    pathogen,
                    import_multiplier=import_multiplier,
                    incidence_data="Old",
                    smoothed=False,
                    hosp=hosp,
                    NAG=NAG,
                    dedup=("dedup" in option1),
                    dpx=("dpx" in option1),
                    sac=("sac" in option1),
                    improved_covid_exclusion=("cvx" in option1),
                )
            )
        elif "orig" in option1:
            REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data_full = (
                pathogen_parameters(
                    pathogen,
                    import_multiplier=import_multiplier,
                    incidence_data="orig",
                    smoothed=False,
                    hosp=hosp,
                    NAG=NAG,
                    dedup=("dedup" in option1),
                    dpx=("dpx" in option1),
                    sac=("sac" in option1),
                    improved_covid_exclusion=("cvx" in option1),
                )
            )
        elif "smoothed" in option1:
            REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data_full = (
                pathogen_parameters(
                    pathogen,
                    import_multiplier=import_multiplier,
                    incidence_data=True,
                    smoothed=True,
                    hosp=hosp,
                    NAG=NAG,
                    dedup=("dedup" in option1),
                    dpx=("dpx" in option1),
                    sac=("sac" in option1),
                    improved_covid_exclusion=("cvx" in option1),
                )
            )
        else:
            REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data_full = (
                pathogen_parameters(
                    pathogen,
                    import_multiplier=import_multiplier,
                    incidence_data=True,
                    smoothed=False,
                    hosp=hosp,
                    NAG=NAG,
                    dedup=("dedup" in option1),
                    dpx=("dpx" in option1),
                    sac=("sac" in option1),
                    improved_covid_exclusion=("cvx" in option1),
                )
            )
    else:
        REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data_full = (
            pathogen_parameters(
                pathogen,
                import_multiplier=import_multiplier,
                incidence_data=False,
                hosp=hosp,
                NAG=NAG,
                dedup=("dedup" in option1),
                dpx=("dpx" in option1),
                sac=("sac" in option1),
                improved_covid_exclusion=("cvx" in option1),
            )
        )
    fixed_params = (
        FULL_POINTS,
        AGING_RATE,
        BIRTH_RATE,
        CONTACT_MATRIX,
        REC_UP,
        REC_SAME,
        IMPORT_STRENGTH,
    )

    # # trim incidence so that Date is between START and END
    start_idx = int(date_to_t(start_date) + 90 - date_to_t("2015-10-01"))
    end_idx = int(date_to_t(end_date) - date_to_t("2015-10-01"))
    data = data_full[start_idx:end_idx]
    max_tests = maximum_test_count(data) if "bb" in option1 else None

    if "incidence_data" not in option1 and "peaks_and_times" not in option1:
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
        daily_hospitalization_rates_pd = daily_hospitalization_rates_pd.fillna(0)
        daily_hospitalization_rates_full = jnp.asarray(
            daily_hospitalization_rates_pd.values
        )
        daily_hospitalization_rates = daily_hospitalization_rates_full[
            start_idx:end_idx,
        ]
    if ("peaks_and_times" in option1) or ("combo" in option1):
        incidence = calculate_proportion_positive_incidence(
            pathogen,
            aggregation="D",
            window_size=1,
            weighting_factor=0,
            sum_age_groups=False,
            save_counts=False,
            pp_only=False,
            hosp=hosp,
            NAG=NAG,
            sac=("sac" in option1),
            dedup=("dedup" in option1),
            dpx=("dpx" in option1),
            improved_covid_exclusion=("cvx" in option1),
        )
        incidence = incidence.fillna(0)
        obs_per_season = jnp.asarray(
            calculate_observations_per_season(incidence, age_groups=True)
        )
        peak_times = incidence.groupby(incidence.index.map(get_season_start)).idxmax()
        peak_times = jnp.asarray(np.array([date_to_t(t) for t in peak_times.values]))

    max_month = None
    if "months" in option1:
        max_month = 5 * 12

    ## Initial conditions
    STATE0 = jnp.zeros((2 * N_S + 1, NAG))
    STATE0 = STATE0.at[0, :].set(CENSUS_AGE_POP - 1)
    STATE0 = STATE0.at[1, :].set(1)
    # # flatten initial state and add maternal immunity compartment
    STATE0 = STATE0.flatten()
    STATE0 = jnp.concatenate((jnp.array([0]), STATE0))

    #### Define likelihood function for optimization
    if "incidence_data" in option1:
        N = jnp.prod(jnp.asarray(data.shape))

        def likelihood(x):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            lh = -SIS_likelihood(
                data,
                0,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                mask=mask,
                incidence_data=True,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )
            if normalize:
                lh = lh / N  # normalize by number of data points
            return lh
    elif "peaks_and_times" in option1:
        N = 20  # number of data points is number of peaks + number of peak times

        def likelihood(x):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            lh = -peaks_and_times_likelihood(
                obs_per_season,
                peak_times,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                mask=mask,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )
            if normalize:
                lh = lh / N  # normalize by number of data points
            return lh
    elif "combo" in option1:
        N1 = jnp.prod(
            jnp.asarray(data.shape)
        )  # number of data points is number of peaks + number of peak times + number of incidence data points
        N2 = 20
        N = (
            N1 + N2
        ) / 2  # average number of data points to make comparable to other likelihoods

        def likelihood(x):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            lh_base = -SIS_likelihood(
                data,
                daily_hospitalization_rates,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                mask=mask,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )
            lh_peaks_times = -peaks_and_times_likelihood(
                obs_per_season,
                peak_times,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                mask=mask,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )
            if normalize:
                lh = (
                    lh_base / N1 + lh_peaks_times / N2
                ) / 2  # normalize by number of data points to make comparable
            else:
                lh = (lh_base + lh_peaks_times) / 2
            return lh
    elif "youngest" in option1 or "oldest" in option1:
        N = jnp.prod(jnp.asarray(daily_hospitalization_rates.shape))

        def likelihood(x, pp_opt=None):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            if "pp" in option2:
                pp_opt = sim_params.p_obs
            lh = -SIS_likelihood(
                data,
                daily_hospitalization_rates,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                mask=mask,
                obs_age=pp_opt,
                constant_step=constant_step,
                hessian=hessian,
                return_sum=False,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )

            # Extract the numeral from option1
            match = re.search(r"(youngest|oldest)(\d+)", option1)
            if match:
                age_type = match.group(1)
                n_groups = int(match.group(2))

                if age_type == "youngest":
                    filtered_lh = lh[:, :n_groups].sum()
                else:  # oldest
                    filtered_lh = lh[:, -n_groups:].sum()
            else:
                filtered_lh = lh.sum()

            if normalize:
                filtered_lh = filtered_lh / (N * (n_groups / NAG))
            return filtered_lh
    elif "bb" in option1:
        N = jnp.prod(jnp.asarray(daily_hospitalization_rates.shape))

        def likelihood(x, pp_opt=None, solution=None):
            sim_params = x_to_params(
                x[:-1],
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            if "pp" in option2:
                pp_opt = sim_params.p_obs
            lh = -SIS_likelihood(
                data,
                daily_hospitalization_rates,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                solution=solution,
                mask=mask,
                obs_age=pp_opt,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
                overdispersion=rho_scale * x[-1],
                max_tests=max_tests,
            )
            if normalize:
                lh = lh / N  # normalize by number of data points
            return lh
    else:
        N = jnp.prod(jnp.asarray(daily_hospitalization_rates.shape))

        def likelihood(x, pp_opt=None, solution=None):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            if "pp" in option2:
                pp_opt = sim_params.p_obs
            lh = -SIS_likelihood(
                data,
                daily_hospitalization_rates,
                sim_params,
                POINTS,
                STATE0,
                p_time_to_obs,
                solution=solution,
                mask=mask,
                obs_age=pp_opt,
                constant_step=constant_step,
                hessian=hessian,
                NAG=NAG,
                AGE_GROUPS=AGE_GROUPS,
                max_month=max_month,
            )
            if normalize:
                lh = lh / N  # normalize by number of data points
            return lh

    if (first_infection_bounds is not None) or (attack_rate_bounds is not None):
        original_likelihood = likelihood

        def likelihood(x, pp_opt=None):
            sim_params = x_to_params(
                x,
                pathogen,
                lockdown,
                option1,
                option2,
                fixed_params=fixed_params,
                NAG=NAG,
                birth_rate_multiplier=birth_rate_multiplier,
                coupling_scale=coupling_scale,
                #  , rescale=bounds
            )
            solution = run_simulation(
                sim_params, STATE0, int(POINTS[-1]), POINTS, NAG=NAG
            )
            lh = original_likelihood(x, pp_opt=pp_opt, solution=solution)
            values = solution.ys.T
            shaped_values = values[1:,].reshape((1 + 2 * N_S, NAG, -1))
            infectious = shaped_values[1 : 2 * N_S : 2, :, :]
            if first_infection_bounds is not None:
                first_infectious_by_age = infectious[0, :, :]
                mean_ages_of_first_infection = jnp.mean(
                    first_infectious_by_age[:, : 365 * 4], axis=1
                ) / jnp.sum(jnp.mean(first_infectious_by_age[:, : 365 * 4], axis=1))
                proportion_under_five = mean_ages_of_first_infection[:3].sum()
                # use jnp.where to return inf if proportion_under_five is outside of bounds, otherwise return lh
                lh = jnp.where(
                    (proportion_under_five < first_infection_bounds[0])
                    | (proportion_under_five > first_infection_bounds[1]),
                    jnp.inf,
                    lh,
                )
            if attack_rate_bounds is not None:
                age_pops = calculate_population_size(values, NAG=NAG)
                REC = jnp.array([REC_UP[0], REC_UP[1], REC_SAME[2]])
                first_season_infection = (
                    infectious[:, :, :365].sum(axis=2) * REC[:, None] / age_pops[0, :]
                )
                attack_rate = first_season_infection.sum()
                lh = jnp.where(
                    (attack_rate < attack_rate_bounds[0])
                    | (attack_rate > attack_rate_bounds[1]),
                    jnp.inf,
                    lh,
                )
            return lh

    return likelihood, N


#### Define functions for sampling initial points and resampling bad points
def latin_hypercube_sample(key, n_samples, n_dims):
    cut = jnp.linspace(0, 1, n_samples + 1)
    lower = cut[:-1]
    upper = cut[1:]

    def sample_dim(subkey):
        binned_samples = (
            jax.random.uniform(subkey, (n_samples,)) * (upper - lower) + lower
        )
        return jax.random.permutation(subkey, binned_samples)

    keys = jax.random.split(key, n_dims)
    samples = jax.vmap(sample_dim)(keys)
    return samples.T


likelihood_threshold = 10.0
max_resampling_iterations = 100


def apply_condition(state):
    _, likelihoods, _, iteration = state
    is_bad = (likelihoods > likelihood_threshold) | jnp.isnan(likelihoods)
    return jnp.any(is_bad) & (iteration < max_resampling_iterations)


def resample_bad_points(state):
    xs, likelihoods, key, iteration = state
    key, subkey = jax.random.split(key)

    is_bad = (likelihoods > likelihood_threshold) | jnp.isnan(likelihoods)

    uniform_samples = latin_hypercube_sample(subkey, xs.shape[0], xs.shape[1])
    new_xs = bounds[:, 0] + uniform_samples * (bounds[:, 1] - bounds[:, 0])

    new_likelihoods = vmap_likelihood(new_xs)

    updated_xs = jnp.where(is_bad[:, None], new_xs, xs)
    updated_likelihoods = jnp.where(is_bad, new_likelihoods, likelihoods)
    return updated_xs, updated_likelihoods, key, iteration + 1


@jax.jit
def run_resampling(xs, likelihoods, key):
    initial_state = (xs, likelihoods, key, 0)
    final_state = jax.lax.while_loop(
        apply_condition, resample_bad_points, initial_state
    )
    return final_state[0], final_state[1], final_state[3]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fit the transmission model.")
    add_control_arguments(parser)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--import_multiplier", type=float, default=1e-9)
    parser.add_argument("--opt_size", type=int, required=True)
    parser.add_argument("--opt_rate1", type=float, required=True)
    parser.add_argument("--opt_rate2", type=float, required=True)
    parser.add_argument("--algorithm", default="evosax")
    parser.add_argument("--optax_length", type=int)
    args = parser.parse_args()
    try:
        controls = controls_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    pathogen, lockdown, option1, option2 = controls.legacy_options()
    seed = args.seed
    import_multiplier = args.import_multiplier
    opt_size, opt_rate1, opt_rate2 = args.opt_size, args.opt_rate1, args.opt_rate2
    algorithm, optax_length = args.algorithm, args.optax_length
    if "optax" in algorithm and optax_length is None:
        parser.error("--optax_length is required for the optax algorithm")

    AGE_GROUPS = None
    if "months" in option1:
        from Parameters.census_population import AGE_GROUPS_split as AGE_GROUPS
        from Parameters.census_population import CENSUS_AGE_POP_months as CENSUS_AGE_POP

        NAG = 65
    elif "sac" in option1:
        if "mty" in option1:
            from Parameters.census_population import (
                MISTRY_AGE_POP_sac as CENSUS_AGE_POP,
            )
        else:
            from Parameters.census_population import (
                CENSUS_AGE_POP_sac as CENSUS_AGE_POP,
            )

        NAG = 7
    elif "split" in option1:
        from Parameters.census_population import CENSUS_AGE_POP_split as CENSUS_AGE_POP

        NAG = 8
    else:
        from Parameters.census_population import CENSUS_AGE_POP

        NAG = 7

    if "first_infection" in option1:
        first_infection_bounds = get_first_infection_bounds(pathogen)
    else:
        first_infection_bounds = None
    if "attack_rate" in option1:
        attack_rate_bounds = get_attack_rate_bounds(pathogen)
    else:
        attack_rate_bounds = None

    birth_rate_multiplier = 1.0
    if "brm" in option1:
        match = re.search(r"brm(\d*\.?\d+)", option1)
        if match:
            birth_rate_multiplier = float(match.group(1))

    # set seed
    np.random.seed(seed)

    names, bounds = parameters_names_bounds(controls, NAG=NAG)
    for name, i in zip(names, range(len(names))):
        print(name + " (bounds: " + str(bounds[i]) + ")")
    # bounds = jnp.zeros(unlogged_bounds.shape)
    # bounds = bounds.at[:, 1].set(10)
    # bounds = bounds.at[:, 0].set(-10)
    likelihood, _ = get_likelihood(
        controls,
        import_multiplier=import_multiplier,
        NAG=NAG,
        AGE_GROUPS=AGE_GROUPS,
        CENSUS_AGE_POP=CENSUS_AGE_POP,
        birth_rate_multiplier=birth_rate_multiplier,
        first_infection_bounds=first_infection_bounds,
        attack_rate_bounds=attack_rate_bounds,
    )

    def new_likelihood(x):
        lik = likelihood(x)
        # remove nans
        lik = jnp.where(jnp.isnan(lik), likelihood_threshold * 10, lik)
        return lik

    vmap_likelihood = jax.vmap(new_likelihood)

    if algorithm == "scipy_DE":
        import scipy as sp

        def scipy_objective(x):
            x_transposed = x.T
            return jnp.asarray(vmap_likelihood(x_transposed))

        start_time = time.time()
        opt = sp.optimize.differential_evolution(
            scipy_objective,
            bounds,
            popsize=opt_size,
            mutation=(0.5, opt_rate1),
            recombination=opt_rate2,
            init="halton",
            seed=seed,
            updating="deferred",
            strategy="currenttobest1bin",
            vectorized=True,
        )
        print(
            f"Scipy DE optimization completed in {opt.nit} iterations, {time.time() - start_time:.2f} seconds."
        )
        # if there's no Data/Processed/results<seed> directory, create it
        if not os.path.exists("Data/Processed/results" + str(seed)[:6]):
            os.makedirs("Data/Processed/results" + str(seed)[:6])
        with open(
            "Data/Processed/results"
            + str(seed)[:6]
            + "/scipy_DE_"
            + pathogen
            + lockdown
            + option1
            + option2
            + str(seed)
            + ".pickle",
            "wb",
        ) as f:
            pickle.dump(opt, f)
        # exit after scipy optimization
        sys.exit(0)

    ## starting population for optax or DE
    key = jax.random.PRNGKey(seed)

    # see if there's already an output file to start from
    hypercube_size = int(opt_size) * len(bounds)
    xs = None
    load_flag = False
    if ("evosax" in algorithm) and ("diffusion" not in algorithm):
        results_file = (
            "Data/Processed/results"
            + str(seed)[:6]
            + "/evosax_DE_"
            + pathogen
            + lockdown
            + option1
            + option2
            + str(seed)
            + ".pickle"
        )
        if os.path.exists(results_file):
            print(
                f"Found existing results file for {algorithm} optimization. Loading initial points from disk."
            )
            load_flag = True
            with open(results_file, "rb") as f:
                data = pickle.load(f)
                if "final_population" in data:
                    xs = data["final_population"]
                    likelihoods = data["final_fitness"]
                    metrics_log_past = data["metrics_log"]
                elif "final_params" in data:
                    xs = data["final_params"]
                    likelihoods = data["neglogL_history"][-1]
                    metrics_log_past = data["neglogL_history"]
                else:
                    print(
                        "No suitable initial points found in results file. Generating new initial points."
                    )
                    xs = None
    if xs is None:
        key, subkey = jax.random.split(key)
        sampling_start_time = time.time()
        lhs_samples = latin_hypercube_sample(subkey, hypercube_size, len(bounds))
        xs = jnp.array(bounds[:, 0] + lhs_samples * (bounds[:, 1] - bounds[:, 0]))
        print(
            f"Generated {hypercube_size} Latin hypercube samples with JAX in {time.time() - sampling_start_time:.2f} seconds."
        )

        # if there are opt_states with likelihood over 100, resample those points
        likelihoods = jax.jit(vmap_likelihood)(xs)

        if "resample" in algorithm:
            key, subkey = jax.random.split(key)
            print(
                f"Starting resampling of {jnp.sum((likelihoods > likelihood_threshold) | jnp.isnan(likelihoods))} bad initial points..."
            )
            start_time = time.time()
            xs, likelihoods, iterations = run_resampling(xs, likelihoods, subkey)
            likelihoods.block_until_ready()
            print(
                f"Resampling completed in {time.time() - start_time:.2f} seconds after {iterations} iterations."
            )

    if "evosax" in algorithm:
        ################ evosax ##################

        if "diffusion" in algorithm:
            from evosax.algorithms import DiffusionEvolution

            es = DiffusionEvolution(population_size=hypercube_size, solution=xs[0])
            params = es.default_params
            name = "DiffusionEvolution"
        else:
            from evosax.algorithms import DifferentialEvolution

            es = DifferentialEvolution(
                population_size=hypercube_size, solution=xs[0], num_diff=2
            )
            params = es.default_params
            # set crossover_rate to opt_rate2
            params = params.replace(
                elitism="best" in algorithm, crossover_rate=opt_rate2
            )
            name = "DE"

        key, subkey = jax.random.split(key)
        state = es.init(subkey, xs, likelihoods, params)

        def es_step(carry, _):
            key, state, params = carry
            # split keys for dithering, ask, tell, and boundary corrections
            key, subkey = jax.random.split(key)
            key_dither, key_ask, key_tell, key_b_low, key_b_up = jax.random.split(
                subkey, 5
            )
            # dither the mutation rate
            if name == "DE":
                differential_weight = jax.random.uniform(
                    key_dither, minval=0.5, maxval=1.0
                )
                params = params.replace(differential_weight=differential_weight)
            # generate a population
            population, state = es.ask(key_ask, state, params)
            # scipy-style boundary correction: - if any parameter is out of bounds, resample it uniformly between current value and bound in the direction of the bound
            mask_lower = population < bounds[:, 0]
            mask_upper = population > bounds[:, 1]
            bounce_lower = jax.random.uniform(
                key_b_low,
                population.shape,
                minval=bounds[:, 0],
                maxval=state.population,
            )
            bounce_upper = jax.random.uniform(
                key_b_up, population.shape, minval=state.population, maxval=bounds[:, 1]
            )
            population = jnp.where(mask_lower, bounce_lower, population)
            population = jnp.where(mask_upper, bounce_upper, population)
            # calculate fitness and update the population
            fitness = vmap_likelihood(population)
            state, metrics = es.tell(key_tell, population, fitness, state, params)
            return (key, state, params), metrics

        @jax.jit
        def run_es_optimization(key, state, params, iter_array):
            initial_carry = (key, state, params)
            (_, final_state, _), metrics_log = jax.lax.scan(
                es_step, initial_carry, iter_array
            )
            return final_state, metrics_log

        print(f"Starting {name} optimization...")
        start_time = time.time()
        chunk_size = 500
        if opt_rate1 > chunk_size:
            num_chunks = int(jnp.ceil(opt_rate1 / chunk_size))
            metrics_logs = []
            for chunk in range(num_chunks):
                chunk_size = min(chunk_size, opt_rate1 - chunk * chunk_size)
                print(
                    f"Running chunk {chunk + 1}/{num_chunks} ({chunk_size} iterations)..."
                )
                iter_array = jnp.arange(chunk_size)
                state, metrics_log = run_es_optimization(key, state, params, iter_array)
                state.fitness.block_until_ready()
                metrics_logs.append(metrics_log)
                key, _ = jax.random.split(key)

                # Save chunk results to disk
                if not os.path.exists("Data/Processed/results" + str(seed)[:6]):
                    os.makedirs("Data/Processed/results" + str(seed)[:6])
                chunk_file = (
                    "Data/Processed/results"
                    + str(seed)[:6]
                    + "/evosax_"
                    + name
                    + "_"
                    + pathogen
                    + lockdown
                    + option1
                    + option2
                    + str(seed)
                    + "_chunk"
                    + str(chunk)
                    + ".pickle"
                )
                with open(chunk_file, "wb") as f:
                    pickle.dump(
                        {
                            "population": state.population,
                            "fitness": state.fitness,
                            "metrics_log": metrics_log,
                            "chunk": chunk,
                        },
                        f,
                    )
                print(
                    f"Chunk {chunk + 1} saved to disk. {chunk_size} iterations completed in {time.time() - start_time:.2f} seconds."
                )

            # Combine metrics logs from all chunks
            metrics_log = jax.tree_util.tree_map(
                lambda *args: jnp.concatenate(args), *metrics_logs
            )
        else:
            iter_array = jnp.arange(opt_rate1)
            state, metrics_log = run_es_optimization(key, state, params, iter_array)
            state.fitness.block_until_ready()

        print(
            f"{opt_rate1} {name} iterations completed in {time.time() - start_time:.2f} seconds."
        )

        # # scale final_population, metrics_log["best_solution"], and metrics_log["best_solution_in_generation"] by bounds[:, 0] + 1 / (1 + exp(-x)) * (bounds[:, 1] - bounds[:, 0]) transformation
        # final_population = logistic_transform(state.population)
        # metrics_log["best_solution"] = logistic_transform(metrics_log["best_solution"])
        # metrics_log["best_solution_in_generation"] = logistic_transform(metrics_log["best_solution_in_generation"])

        if not os.path.exists("Data/Processed/results" + str(seed)[:6]):
            os.makedirs("Data/Processed/results" + str(seed)[:6])
        # save results to disk
        results_file = (
            "Data/Processed/results"
            + str(seed)[:6]
            + "/evosax_"
            + name
            + "_"
            + pathogen
            + lockdown
            + option1
            + option2
            + str(seed)
            + ".pickle"
        )
        if load_flag:
            metrics_log = {
                **metrics_log_past,
                **metrics_log,
            }  # combine old and new metrics logs
        with open(results_file, "wb") as f:
            pickle.dump(
                {
                    "final_population": state.population,
                    "final_fitness": state.fitness,
                    "metrics_log": metrics_log,
                },
                f,
            )
    elif "optax" in algorithm:
        # ################## optax ##################
        import optax

        # save initial points to disk
        if not os.path.exists("Data/Processed/results" + str(seed)[:6]):
            os.makedirs("Data/Processed/results" + str(seed)[:6])
        with open(
            "Data/Processed/results"
            + str(seed)[:6]
            + "/optax_initial_points_"
            + pathogen
            + lockdown
            + option1
            + option2
            + str(seed)
            + ".pickle",
            "wb",
        ) as f:
            pickle.dump(xs, f)

        # work in logistic-transformed space to stay within bounds
        def logistic_transform(x):
            return bounds[:, 0] + 1 / (1 + jnp.exp(-x)) * (bounds[:, 1] - bounds[:, 0])

        def inverse_logistic_transform(y):
            return -jnp.log((bounds[:, 1] - bounds[:, 0]) / (y - bounds[:, 0]) - 1)

        def new_likelihood(x):
            x_transformed = logistic_transform(x)
            lik = likelihood(x_transformed)
            # remove nas
            lik = jnp.where(jnp.isnan(lik), likelihood_threshold * 10, lik)
            return lik

        xs = inverse_logistic_transform(xs)

        schedule = optax.exponential_decay(
            init_value=opt_rate1,
            transition_steps=1000,
            decay_rate=opt_rate2,
            staircase=True,
        )
        solver = optax.apply_if_finite(
            optax.chain(
                optax.clip_by_global_norm(1.0), optax.adabelief(learning_rate=schedule)
            ),
            max_consecutive_errors=5,
        )

        def single_step(x, opt_state):
            neglogL, grad = jax.value_and_grad(new_likelihood)(x)
            update, opt_state = solver.update(grad, opt_state, x)
            x = optax.apply_updates(x, update)
            return x, opt_state, neglogL

        vmapped_step = jax.jit(jax.vmap(single_step))

        def scan_body(carry, step_index):
            x, opt_state = carry
            x, opt_state, neglogL = vmapped_step(x, opt_state)
            return (x, opt_state), neglogL

        @jax.jit
        def run_optimization(xs):
            vmapped_init = jax.jit(jax.vmap(solver.init))
            opt_states = vmapped_init(xs)

            initial_carry = (xs, opt_states)
            final_carry, neglogL_history = jax.lax.scan(
                scan_body, initial_carry, jnp.arange(optax_length)
            )
            final_xs, _ = final_carry
            return final_xs, neglogL_history

        print("Starting optax optimization...")
        start_time = time.time()
        final_xs, neglogL_history = run_optimization(xs)
        final_xs.block_until_ready()
        print(
            f"Optax optimization completed in {time.time() - start_time:.2f} seconds."
        )
        # print best parameters and likelihood
        best_index = jnp.argmin(neglogL_history[-1])
        best_params = logistic_transform(final_xs[best_index])
        best_likelihood = jnp.min(neglogL_history[-1])
        print(f"Best parameters: {best_params}")
        print(f"Best likelihood: {best_likelihood}")
        final_params = logistic_transform(final_xs)
        # save results to disk
        results_file = (
            "Data/Processed/results"
            + str(seed)[:6]
            + "/optax_"
            + pathogen
            + lockdown
            + option1
            + option2
            + str(seed)
            + ".pickle"
        )
        with open(results_file, "wb") as f:
            pickle.dump(
                {
                    "best_params": best_params,
                    "final_params": final_params,
                    "neglogL_history": neglogL_history,
                },
                f,
            )
