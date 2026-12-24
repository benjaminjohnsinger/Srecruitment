import os
from dataclasses import replace

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import jax

jax.config.update("jax_enable_x64", True)
import pickle
import re
import sys
import time
import warnings
from multiprocessing import Pool

import emcee
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from fit_opt import get_likelihood
from control_parameters import (
    ControlParameters,
    add_control_arguments,
    controls_from_args,
)
from tqdm import tqdm
from utils import load_optimization_results, parameters_names_bounds

# --- ADD THESE GLOBALS FOR MULTIPROCESSING WORKERS ---
_worker_log_posterior = None
CENSUS_AGE_POP = None


def _fade_in_option(option1, source_option1):
    """Identify the one newly enabled feature supported by staged burn-in."""

    def features(options):
        interactions = re.findall(r"ximm.{3}", options)
        if options.count("ximm") != len(interactions) or len(interactions) > 1:
            raise ValueError(
                "Expected at most one ximm option followed by a virus code."
            )
        return {
            *interactions,
            *[marker for marker in ("bb", "mty") if marker in options],
        }

    source = features(source_option1)
    target = features(option1)
    if source - target:
        raise ValueError(
            f"Target cannot remove or change fade-in options: {sorted(source - target)}"
        )
    added = target - source
    if len(added) > 1:
        raise ValueError(f"Only one new fade-in option is allowed: {sorted(added)}")
    if not added:
        if option1 != source_option1:
            raise ValueError(
                "Source and target options differ outside a supported fade-in option."
            )
        return None
    option = added.pop()
    if option1.replace(option, "", 1) != source_option1:
        raise ValueError(
            "Source and target options differ outside the new fade-in option."
        )
    return "ximm" if option.startswith("ximm") else option


def _source_controls_for_fade_in(controls, fade_in):
    if fade_in in (None, "none"):
        return controls
    if not getattr(controls, fade_in):
        raise ValueError(f"--fade-in {fade_in} requires that feature to be enabled")
    return replace(
        controls,
        **{fade_in: None if fade_in == "cross_immunity_pathogen" else False},
    )


def _mcmc_demographics(option1, option2, NAG, census_age_pop, mty_scale):
    """Return the paired population and contact matrix at the Mistry scale."""
    if not np.isfinite(mty_scale) or not 0 <= mty_scale <= 1:
        raise ValueError("mty_scale must be finite and within [0, 1].")
    if "mty" not in option1:
        return census_age_pop, None
    if "sac" not in option1 or "months" in option1 or "split" in option1 or NAG != 7:
        raise ValueError("Mistry MCMC demographics require the seven-group sac model.")

    from Parameters.census_population import MISTRY_AGE_POP_sac

    census_age_pop = jnp.asarray(census_age_pop)
    if census_age_pop.shape != (NAG,):
        raise ValueError("Census population must have shape (NAG,).")
    matrix_prefix = "Data/Processed/contact_matrices/KP"
    matrix_prefix += "_mod" if "cmod" in option2 else ""
    matrix_prefix += "_sac_contact_all_"
    prem = jnp.asarray(np.loadtxt(matrix_prefix + "US_Census.csv", delimiter=","))
    mistry = jnp.asarray(np.loadtxt(matrix_prefix + "Mistry.csv", delimiter=","))
    if prem.shape != (NAG, NAG) or mistry.shape != (NAG, NAG):
        raise ValueError("Contact matrices must have shape (NAG, NAG).")
    population = (1 - mty_scale) * census_age_pop + mty_scale * MISTRY_AGE_POP_sac
    contact = (1 - mty_scale) * prem + mty_scale * mistry
    return population, contact


def _beta_to_transformed(beta):
    return 1.0 - 1.0 / beta


def _beta_from_transformed(beta_t):
    return 1.0 / (1.0 - beta_t)


def _transform_first_param(x):
    x = jnp.asarray(x)
    return x.at[..., 0].set(_beta_to_transformed(x[..., 0]))


def _inverse_transform_first_param(x):
    x = jnp.asarray(x)
    return x.at[..., 0].set(_beta_from_transformed(x[..., 0]))


def _logit_parameter_indices(param_names, bounds, names, transform_first_param=False):
    if len(set(names)) != len(names):
        raise ValueError("Logit parameter names must be unique.")
    missing = set(names) - set(param_names)
    if missing:
        raise ValueError(f"Unknown logit parameters: {sorted(missing)}")
    indices = tuple(i for i, name in enumerate(param_names) if name in names)
    if transform_first_param and 0 in indices:
        raise ValueError("BETA cannot use both the betat and logit transformations.")
    for index in indices:
        lower, upper = bounds[index]
        if not 0 <= lower < upper <= 1:
            raise ValueError(
                f"Logit parameter {param_names[index]} must have bounds within [0, 1]."
            )
    return indices


def _logit_run_label(param_names, indices):
    return "_logit-" + "-".join(param_names[i] for i in indices) if indices else ""


def _to_sampling_space(x, transform_first_param=False, logit_indices=()):
    x = _transform_first_param(x) if transform_first_param else jnp.asarray(x)
    for index in logit_indices:
        value = x[..., index]
        x = x.at[..., index].set(jnp.log(value) - jnp.log1p(-value))
    return x


def _to_physical_space(x, transform_first_param=False, logit_indices=()):
    x = _inverse_transform_first_param(x) if transform_first_param else jnp.asarray(x)
    for index in logit_indices:
        x = x.at[..., index].set(jax.nn.sigmoid(x[..., index]))
    return x


def _sampling_log_jacobian(x, transform_first_param=False, logit_indices=()):
    result = (
        _first_param_transformed_log_jacobian(x)
        if transform_first_param
        else jnp.zeros(jnp.asarray(x).shape[:-1])
    )
    for index in logit_indices:
        value = x[..., index]
        result = result - jax.nn.softplus(-value) - jax.nn.softplus(value)
    return result


def _initialization_scale(x, logit_indices):
    scale = jnp.asarray(x)
    for index in logit_indices:
        scale = scale.at[index].set(jnp.maximum(jnp.abs(scale[index]), 1.0))
    return scale


def _initial_positions_around_fit(
    key,
    fit,
    n_walkers,
    bounds,
    transform_first_param=False,
    spread=0.03,
    param_names=None,
    logit_indices=(),
):
    fit = jnp.asarray(fit)
    bounds = jnp.asarray(bounds)
    if fit.ndim != 1 or bounds.shape != (fit.shape[0], 2):
        raise ValueError("The evosax fit must match the target parameter bounds.")
    if param_names is not None and len(param_names) != len(fit):
        raise ValueError("Parameter names must match the evosax fit.")
    if not np.isfinite(fit).all() or not np.isfinite(bounds).all():
        raise ValueError("The evosax fit and target bounds must be finite.")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Each target parameter must have increasing bounds.")

    fit = _to_sampling_space(fit, transform_first_param, logit_indices)
    if not np.isfinite(fit).all():
        raise ValueError(
            "The evosax fit must be finite in sampling space; "
            "logit values must be strictly between 0 and 1."
        )
    lower_bounds = _to_sampling_space(
        bounds[:, 0], transform_first_param, logit_indices
    )
    upper_bounds = _to_sampling_space(
        bounds[:, 1], transform_first_param, logit_indices
    )

    key, subkey = jax.random.split(key)
    perturbations = (
        jax.random.uniform(
            subkey, shape=(n_walkers, len(fit)), minval=-spread, maxval=spread
        )
        * _initialization_scale(fit, logit_indices)
    )
    positions = jnp.clip(
        fit[jnp.newaxis, :] + perturbations,
        lower_bounds,
        upper_bounds,
    )
    constant_parameters = np.flatnonzero(
        np.all(np.asarray(positions) == np.asarray(positions)[0], axis=0)
    )
    if len(constant_parameters):
        names = (
            [param_names[index] for index in constant_parameters]
            if param_names is not None
            else [f"parameter {index}" for index in constant_parameters]
        )
        raise ValueError(
            "Initial positions must vary across walkers for every parameter; "
            f"no variation for: {', '.join(names)}."
        )
    return positions


def _evosax_initial_positions(
    key,
    pathogen,
    seed,
    lockdown,
    option1,
    option2,
    n_walkers,
    bounds,
    transform_first_param=False,
    param_names=None,
    logit_indices=(),
):
    _, fit, _ = load_optimization_results(
        "evosax_DE", pathogen, seed, lockdown, option1, option2
    )
    return _initial_positions_around_fit(
        key,
        fit,
        n_walkers,
        bounds,
        transform_first_param=transform_first_param,
        param_names=param_names,
        logit_indices=logit_indices,
    )


def _first_param_transformed_log_jacobian(x_transformed):
    # beta = 1 / (1 - beta_t) so |dbeta/dbeta_t| = 1 / (1 - beta_t)^2.
    return -2.0 * jnp.log(jnp.abs(1.0 - x_transformed[..., 0]))


def _init_worker(
    pathogen,
    lockdown,
    option1,
    option2,
    NAG,
    census_age_pop,
    transform_first_param=False,
    coupling_scale=1.0,
    rho_scale=1.0,
    mty_scale=1.0,
    logit_indices=(),
):
    """This runs once on each worker process when the Pool starts up."""
    global _worker_log_posterior, CENSUS_AGE_POP
    CENSUS_AGE_POP = census_age_pop
    # Each process compiles its own local JIT version of the heavy ODE model
    _worker_log_posterior = get_emcee_model(
        pathogen,
        lockdown,
        option1,
        option2,
        NAG,
        transform_first_param=transform_first_param,
        coupling_scale=coupling_scale,
        rho_scale=rho_scale,
        mty_scale=mty_scale,
        logit_indices=logit_indices,
    )


def _worker_log_prob_wrapper(x):
    """A top-level, perfectly picklable function that workers can call."""
    return _worker_log_posterior(x)


# -----------------------------------------------------


def get_emcee_model(
    pathogen,
    lockdown=None,
    option1=None,
    option2=None,
    NAG=7,
    transform_first_param=False,
    coupling_scale=1.0,
    rho_scale=1.0,
    mty_scale=1.0,
    logit_indices=(),
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    _, bounds = parameters_names_bounds(pathogen, lockdown, option1, option2, NAG=NAG)
    population, contact_matrix = _mcmc_demographics(
        option1, option2, NAG, CENSUS_AGE_POP, mty_scale
    )
    likelihood, _ = get_likelihood(
        pathogen,
        lockdown,
        option1,
        option2,
        1e-9,
        normalize=False,
        NAG=NAG,
        CENSUS_AGE_POP=population,
        coupling_scale=coupling_scale,
        rho_scale=rho_scale,
        contact_matrix=contact_matrix,
    )
    # calculate priors based on bounds
    lower_bounds = jnp.asarray(bounds[:, 0])
    upper_bounds = jnp.asarray(bounds[:, 1])

    transformed_lower_bounds = _to_sampling_space(
        lower_bounds, transform_first_param, logit_indices
    )
    transformed_upper_bounds = _to_sampling_space(
        upper_bounds, transform_first_param, logit_indices
    )

    def log_posterior(x):
        in_bounds = jnp.all(
            jnp.logical_and(
                x >= transformed_lower_bounds, x <= transformed_upper_bounds
            )
        )

        def _evaluate(p):
            p_model = _to_physical_space(p, transform_first_param, logit_indices)
            nll = likelihood(p_model)
            return -nll + _sampling_log_jacobian(
                p, transform_first_param, logit_indices
            )

        logp = jax.lax.cond(in_bounds, _evaluate, lambda p: -jnp.inf, x)
        logp = jnp.where(jnp.isnan(logp), -jnp.inf, logp)
        return logp

    return jax.jit(log_posterior)


def _get_sampling_bounds(
    pathogen, lockdown, option1, option2, NAG, transform_first_param, logit_indices=()
):
    _, bounds = parameters_names_bounds(pathogen, lockdown, option1, option2, NAG=NAG)
    lower_bounds = jnp.asarray(bounds[:, 0])
    upper_bounds = jnp.asarray(bounds[:, 1])
    lower_bounds = _to_sampling_space(lower_bounds, transform_first_param, logit_indices)
    upper_bounds = _to_sampling_space(upper_bounds, transform_first_param, logit_indices)
    return lower_bounds, upper_bounds


def run_emcee(
    key,
    pathogen,
    lockdown,
    option1,
    option2,
    seed,
    NAG=7,
    startx=None,
    initial_pos=None,
    prefix="",
    num_walkers=32,
    spread=0.03,
    sigma=1e-5,
    num_steps=1000,
    census_age_pop=None,
    pool=None,
    history_samples=None,
    transform_first_param=False,
    startx_in_sampling_space=False,
    progress_interval=1,
    logit_indices=(),
):
    """Show a live progress bar, or print summaries every progress_interval steps."""
    if startx is None:
        _, startx, _ = load_optimization_results(
            prefix, pathogen, seed, lockdown, option1, option2
        )
    # initialize walkers randomly within 3% of parameter values, within bounds
    lower_bounds, upper_bounds = _get_sampling_bounds(
        pathogen,
        lockdown,
        option1,
        option2,
        NAG,
        transform_first_param,
        logit_indices,
    )
    startx = jnp.asarray(startx)
    if startx.ndim > 1:
        # When resuming, callers may pass walker positions; use one parameter vector for shape metadata.
        startx = startx[0]
    if not startx_in_sampling_space:
        startx = _to_sampling_space(startx, transform_first_param, logit_indices)
    if not np.isfinite(startx).all():
        raise ValueError("Starting parameters must be finite in sampling space.")

    if initial_pos is None:
        # generate perturbations for all walkers
        key, subkey = jax.random.split(key)
        perturbations = (
            jax.random.uniform(
                subkey, shape=(num_walkers, len(startx)), minval=-spread, maxval=spread
            )
            * _initialization_scale(startx, logit_indices)
        )
        candidates = startx[jnp.newaxis, :] + perturbations
        # ensure candidates are within bounds
        initial_pos = jnp.clip(candidates, lower_bounds, upper_bounds)
    else:
        initial_pos = jnp.asarray(initial_pos)
        if initial_pos.shape != (num_walkers, len(lower_bounds)):
            raise ValueError(
                "Initial positions must contain one complete parameter vector per walker."
            )
        if not np.all(np.isfinite(initial_pos)) or not np.all(
            (initial_pos >= lower_bounds) & (initial_pos <= upper_bounds)
        ):
            raise ValueError(
                "Initial positions must be finite and within the sampling bounds."
            )

    n_dim = int(initial_pos.shape[-1])
    default_gamma = 2.38 / jnp.sqrt(2 * n_dim)

    # Infer the current acceptance fraction seamlessly from the state vector history when resuming
    if history_samples is not None and history_samples.shape[0] > 1:
        # Calculate acceptance from the last available generation in the history
        last_jumps = jnp.any(history_samples[-1] != history_samples[-2], axis=-1)
        inferred_acc_frac = jnp.mean(last_jumps)

        if inferred_acc_frac < 0.2:
            current_gamma = default_gamma * 0.9
        elif inferred_acc_frac > 0.31:
            current_gamma = default_gamma * 1.1
        else:
            current_gamma = default_gamma * jnp.sqrt(inferred_acc_frac / 0.25)
    else:
        current_gamma = default_gamma

    de_move = emcee.moves.DEMove(gamma0=current_gamma, sigma=sigma)
    gamma1_move = emcee.moves.DEMove(gamma0=1, sigma=sigma)

    my_moves = [
        (de_move, 0.80),
        (emcee.moves.DESnookerMove(), 0.19),
        (gamma1_move, 0.01),
    ]

    sampler = emcee.EnsembleSampler(
        num_walkers, n_dim, _worker_log_prob_wrapper, pool=pool, moves=my_moves
    )

    prev_coords = np.copy(initial_pos)
    # Assign the tqdm generator to a variable so we can modify it inside the loop
    pbar = tqdm(
        sampler.sample(initial_pos, iterations=num_steps),
        total=num_steps,
        desc=pathogen,
        disable=progress_interval > 1,
    )

    timing_start = None
    for step, state in enumerate(pbar, start=1):
        # Calculate acceptance fraction by checking which walkers actually moved
        gen_accepted = np.any(state.coords != prev_coords, axis=-1)
        acc_frac = np.mean(gen_accepted)

        if progress_interval == 1:
            pbar.set_postfix(
                {
                    "Acc.": f"{acc_frac:.3f}",
                    "Gamma*": f"{(current_gamma / default_gamma):.3f}",
                }
            )
        elif step % progress_interval == 0:
            print(
                f"{pathogen}: {step}/{num_steps} steps, Acc.: {acc_frac:.3f}, Gamma*: {(current_gamma / default_gamma):.3f}",
                flush=True,
            )

        # Update our coordinate tracker for the next generation
        prev_coords = np.copy(state.coords)

        # Apply RUN DMC scaling rules to adapt gamma
        if acc_frac < 0.2:
            current_gamma *= 0.9
        elif acc_frac > 0.31:
            current_gamma *= 1.1
        else:
            current_gamma *= jnp.sqrt(acc_frac / 0.25)

        de_move.gamma0 = current_gamma

        if step == 100:
            timing_start = time.perf_counter()
        elif step == 500 and timing_start is not None:
            elapsed = time.perf_counter() - timing_start
            tqdm.write(
                f"{pathogen}: steps 100-500 took {elapsed:.2f} seconds "
                f"({elapsed / 400:.4f} seconds/step)"
            )
            sys.stdout.flush()

    return sampler


def _trace_autocorrelation(samples):
    estimates = []
    for label, segment in (
        ("full chain", samples),
        ("latter half", samples[len(samples) // 2 :]),
    ):
        if len(segment) < 2:
            tau = np.full(samples.shape[-1], np.nan)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                tau = emcee.autocorr.integrated_time(segment, tol=0)
        valid = np.isfinite(tau) & (tau > 0)
        if not np.all(valid):
            warnings.warn(
                f"Autocorrelation estimate unavailable for some parameters ({label}).",
                RuntimeWarning,
                stacklevel=2,
            )
        ratio = np.max(np.where(valid, tau, np.inf)) / len(segment)
        estimates.append((ratio, tau, len(segment), label))
    _, tau, n_steps, label = max(estimates, key=lambda estimate: estimate[0])
    return tau, n_steps, label


def plot_traces(
    mcmc_samples,
    param_names,
    pathogen,
    lockdown,
    option1,
    option2,
    seed,
    separate_walkers=True,
    output_path=None,
    title=None,
    show_autocorrelation=False,
    logit_indices=(),
):
    if param_names[0] == "BETA_TRANSFORMED":
        mcmc_samples = np.asarray(_inverse_transform_first_param(mcmc_samples))
        param_names = ["BETA"] + list(param_names[1:])
    mcmc_samples = np.asarray(
        _to_physical_space(mcmc_samples, logit_indices=logit_indices)
    )
    if show_autocorrelation:
        tau, n_steps, segment = _trace_autocorrelation(mcmc_samples)
        param_names = [
            (
                f"{name} [{value:.1f} {'v' if value <= n_steps / 50 else 'x'}]"
                if np.isfinite(value) and value > 0
                else f"{name} (tau=N/A)"
            )
            for name, value in zip(param_names, tau)
        ]
        diagnostic_title = (
            f"N/50 = {n_steps / 50:.1f} (N={n_steps} retained steps; {segment})"
            + (
                ", converged"
                if np.all(np.isfinite(tau) & (tau > 0) & (tau <= n_steps / 50))
                else ""
            )
        )
        title = f"{title}\n{diagnostic_title}" if title else diagnostic_title
    _, n_walkers, n_params = mcmc_samples.shape
    n_rows = max(4, (n_params + 3) // 4)
    # make directory Figures/mcmc_traces_{pathogen}_{lockdown}_{option1}_{option2}_{seed}
    if separate_walkers:
        os.makedirs(
            f"Figures/mcmc_traces_DESnooker_{pathogen}_{lockdown}_{option1}_{option2}_{seed}",
            exist_ok=True,
        )
        for j in range(n_walkers):
            fig, ax = plt.subplots(n_rows, 4, figsize=(10, 1.5 * n_rows))
            for i in range(n_params):
                ax[i // 4, i % 4].plot(mcmc_samples[:, j, i], color="k")
                ax[i // 4, i % 4].set_title(param_names[i])
            if title is not None:
                fig.suptitle(title)
            plt.tight_layout()
            plt.savefig(
                f"Figures/mcmc_traces_DESnooker_{pathogen}_{lockdown}_{option1}_{option2}_{seed}/walker_{j}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)
    else:
        fig, ax = plt.subplots(n_rows, 4, figsize=(10, 1.5 * n_rows))
        for i in range(n_params):
            for j in range(n_walkers):
                ax[i // 4, i % 4].plot(mcmc_samples[:, j, i], alpha=0.3)
            ax[i // 4, i % 4].set_title(param_names[i])
        if title is not None:
            fig.suptitle(title)
        plt.tight_layout()
        if output_path is None:
            output_path = f"Figures/mcmc_traces_DESnooker_{pathogen}_{lockdown}_{option1}_{option2}_{seed}all_walkers.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def _load_saved_chain(sample_path, log_prob_path, n_walkers):
    if not os.path.exists(sample_path) or not os.path.exists(log_prob_path):
        return None, None

    samples = np.genfromtxt(sample_path, delimiter=",")
    log_prob = np.genfromtxt(log_prob_path, delimiter=",")

    samples = np.atleast_2d(samples)
    log_prob = np.atleast_2d(log_prob)

    if samples.size == 0 or log_prob.size == 0:
        return None, None

    samples = samples.reshape(-1, n_walkers, samples.shape[-1])
    log_prob = log_prob.reshape(-1, n_walkers)
    return samples, log_prob


def load_initial_positions(
    key,
    sample_path,
    source_n_walkers,
    n_walkers,
    source_param_names,
    param_names,
    bounds,
    source_transform_first_param=False,
    transform_first_param=False,
    source_logit_indices=(),
    logit_indices=(),
):
    """Copy named parameters from the last ensemble; draw new ones within bounds.

    Saved chains are in sampling space, unlike the physical-space result pickles.
    When reducing the walker count, select without replacement from the last
    complete source ensemble. When increasing it, retain all source walkers and
    add copies with independent perturbations of up to 3% of the ensemble's
    physical parameter spread (a small bounds-based spread for constant columns).
    New parameters use independent uniform draws over their physical bounds.
    """
    if len(set(source_param_names)) != len(source_param_names) or len(
        set(param_names)
    ) != len(param_names):
        raise ValueError("Source and target parameter names must be unique.")
    missing = set(source_param_names) - set(param_names)
    if missing:
        raise ValueError(
            f"Target model is missing source parameters: {sorted(missing)}"
        )
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.shape != (len(param_names), 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("Each target parameter must have finite, increasing bounds.")
    if (source_transform_first_param or transform_first_param) and (
        not source_param_names
        or source_param_names[0] != "BETA"
        or not param_names
        or param_names[0] != "BETA"
    ):
        raise ValueError(
            "Beta transformation requires BETA to be the first source and target parameter."
        )
    if source_n_walkers <= 0 or n_walkers <= 0:
        raise ValueError("Source and target walker counts must be positive.")
    samples = np.loadtxt(sample_path, delimiter=",", ndmin=2)
    if (
        samples.shape[1] != len(source_param_names)
        or samples.shape[0] % source_n_walkers
    ):
        raise ValueError(
            f"Source chain has incompatible dimensions: {sample_path} (expected {source_n_walkers} walkers and {len(source_param_names)} parameters)"
        )
    if samples.shape[0] == 0:
        raise ValueError("The source must contain a complete ensemble.")
    source_positions = samples[-source_n_walkers:]
    selection_key, extra_key, jitter_key, parameter_key = jax.random.split(key, 4)
    indices = np.asarray(
        jax.random.choice(
            selection_key,
            source_n_walkers,
            (min(n_walkers, source_n_walkers),),
            replace=False,
        )
    )
    if n_walkers > source_n_walkers:
        extra_indices = np.asarray(
            jax.random.choice(
                extra_key,
                source_n_walkers,
                (n_walkers - source_n_walkers,),
                replace=True,
            )
        )
        indices = np.concatenate([indices, extra_indices])
    source_positions = source_positions[indices]
    source_positions = np.asarray(
        _to_physical_space(
            source_positions, source_transform_first_param, source_logit_indices
        )
    )
    positions = np.empty((n_walkers, len(param_names)))
    for index, name in enumerate(param_names):
        if name in source_param_names:
            positions[:, index] = source_positions[:, source_param_names.index(name)]
        else:
            parameter_key, subkey = jax.random.split(parameter_key)
            positions[:, index] = np.asarray(
                jax.random.uniform(
                    subkey,
                    (n_walkers,),
                    minval=bounds[index, 0],
                    maxval=bounds[index, 1],
                )
            )
    physical_positions = positions.copy()
    positions = np.asarray(
        _to_sampling_space(positions, transform_first_param, logit_indices)
    ).copy()
    sampling_bounds = np.asarray(
        _to_sampling_space(bounds.T, transform_first_param, logit_indices)
    ).T
    if not np.isfinite(positions).all() or np.any(
        (positions < sampling_bounds[:, 0]) | (positions > sampling_bounds[:, 1])
    ):
        raise ValueError(
            "Loaded positions must be finite and within the target parameter bounds."
        )
    if n_walkers > source_n_walkers:
        copied = np.array([name in source_param_names for name in param_names])
        spread = 0.03 * np.std(physical_positions[:source_n_walkers], axis=0)
        spread = np.where(spread > 0, spread, 0.001 * (bounds[:, 1] - bounds[:, 0]))
        parents = physical_positions[source_n_walkers:]
        lower = np.maximum(bounds[:, 0], parents - spread)
        upper = np.minimum(bounds[:, 1], parents + spread)
        additions = np.asarray(
            jax.random.uniform(
                jitter_key,
                parents.shape,
                minval=lower,
                maxval=upper,
            )
        ).copy()
        additions[:, ~copied] = parents[:, ~copied]
        additions = np.asarray(
            _to_sampling_space(additions, transform_first_param, logit_indices)
        )
        if not np.isfinite(additions).all():
            raise ValueError(
                "Perturbed walker positions must be finite in sampling space."
            )
        positions[source_n_walkers:] = additions
    return positions


def latin_hypercube_initial_positions(
    seed, n_walkers, bounds, transform_first_param=False, logit_indices=()
):
    """Draw one walker per Latin hypercube stratum over the physical parameter bounds.

    Positions are returned in sampling space.
    """
    from scipy.stats import qmc

    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("Each parameter must have finite, increasing bounds.")
    sampler = qmc.LatinHypercube(d=bounds.shape[0], seed=seed)
    positions = qmc.scale(sampler.random(n_walkers), bounds[:, 0], bounds[:, 1])
    positions = np.asarray(
        _to_sampling_space(positions, transform_first_param, logit_indices)
    )
    if not np.isfinite(positions).all():
        raise ValueError("Latin hypercube positions must be finite in sampling space.")
    return positions


def run_burn_in_for_pathogen(
    key,
    pathogen,
    lockdown,
    option1,
    option2,
    seed,
    NAG,
    prefix,
    n_walkers,
    burn_in_schedule,
    census_age_pop,
    initial_pos,
    transform_first_param=False,
    progress_interval=1,
    trace_dir=None,
    param_names=None,
    source_option1=None,
    logit_indices=(),
):
    """Ramp one newly enabled feature, then return the final stage.

    Intermediate samples are not saved, but each stage can be plotted to
    trace_dir. A single stage is saved as trace_dir + ".png" instead.
    An interrupted ramp restarts from the source calibration.
    """
    if "bb" in option1 and "ximm" in option1:
        raise ValueError(
            "Beta-binomial and cross-immunity targets must be fit separately."
        )
    if source_option1 is None:
        raise ValueError("source_option1 is required to select the fade-in option.")
    fade_option = _fade_in_option(option1, source_option1)
    scale_name = {
        "bb": "rho_scale",
        "ximm": "coupling_scale",
        "mty": "mty_scale",
        None: "scale",
    }[fade_option]
    if not burn_in_schedule or burn_in_schedule[-1][0] != 1.0:
        raise ValueError(f"Burn-in must finish at {scale_name}=1.")
    previous_scale = -1.0
    for scale, steps in burn_in_schedule:
        if not np.isfinite(scale) or not 0 <= scale <= 1 or scale < previous_scale:
            raise ValueError(
                "Burn-in scales must increase monotonically within [0, 1]."
            )
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError(
                "Each burn-in stage must have a positive integer step count."
            )
        previous_scale = scale
    if trace_dir is not None:
        if param_names is None:
            raise ValueError("Parameter names are required for burn-in trace plots.")
        if len(burn_in_schedule) == 1:
            os.makedirs(os.path.dirname(trace_dir) or ".", exist_ok=True)
        else:
            os.makedirs(trace_dir, exist_ok=True)
            for filename in os.listdir(trace_dir):
                if (
                    filename.startswith("stage_")
                    and f"_{scale_name}_" in filename
                    and filename.endswith(".png")
                ):
                    os.remove(os.path.join(trace_dir, filename))

    history_samples = None
    for stage, (scale, steps) in enumerate(burn_in_schedule, start=1):
        print(
            f"{pathogen}: burn-in stage {stage}/{len(burn_in_schedule)}, {scale_name}={scale:g}, steps={steps}",
            flush=True,
        )
        with Pool(
            processes=(n_walkers + 1) // 2,
            initializer=_init_worker,
            initargs=(
                pathogen,
                lockdown,
                option1,
                option2,
                NAG,
                census_age_pop,
                transform_first_param,
                scale if fade_option == "ximm" else 1.0,
                scale if fade_option == "bb" else 1.0,
                scale if fade_option == "mty" else 1.0,
            ) + ((logit_indices,) if logit_indices else ()),
        ) as pool:
            sampler = run_emcee(
                key,
                pathogen,
                lockdown,
                option1,
                option2,
                seed,
                NAG=NAG,
                startx=initial_pos[0],
                initial_pos=initial_pos,
                prefix=prefix,
                num_walkers=n_walkers,
                num_steps=steps,
                census_age_pop=census_age_pop,
                pool=pool,
                history_samples=history_samples,
                transform_first_param=transform_first_param,
                startx_in_sampling_space=True,
                progress_interval=progress_interval,
                logit_indices=logit_indices,
            )
        # Coordinates alone force recalculation of log probabilities at the new scale.
        initial_pos = sampler.get_last_sample().coords
        history_samples = sampler.get_chain()[-2:]
        if trace_dir is not None:
            plot_traces(
                sampler.get_chain(),
                param_names,
                pathogen,
                lockdown,
                option1,
                option2,
                seed,
                separate_walkers=False,
                output_path=(
                    trace_dir + ".png"
                    if len(burn_in_schedule) == 1
                    else os.path.join(
                        trace_dir, f"stage_{stage:02d}_{scale_name}_{scale:g}.png"
                    )
                ),
                title=f"{pathogen} burn-in stage {stage}/{len(burn_in_schedule)}: {scale_name}={scale:g}",
                logit_indices=logit_indices,
            )
        print(
            f"{pathogen}: {scale_name}={scale:g}, acceptance={np.mean(sampler.acceptance_fraction):.4f}",
            flush=True,
        )
    return sampler


def _maximum_likelihood_sample(
    samples, log_prob, transform_first_param=False, logit_indices=()
):
    log_likelihood = np.asarray(log_prob) - np.asarray(
        _sampling_log_jacobian(samples, transform_first_param, logit_indices)
    )
    valid = np.isfinite(log_likelihood) & np.all(np.isfinite(samples), axis=-1)
    if not np.any(valid):
        raise ValueError("The chain contains no finite likelihood samples.")
    best_idx = np.unravel_index(
        np.argmax(np.where(valid, log_likelihood, -np.inf)), log_likelihood.shape
    )
    return samples[best_idx]


def load_refined_chain_or_burnin(
    burnin_sample_path,
    burnin_log_prob_path,
    refined_sample_path,
    refined_log_prob_path,
    n_walkers,
    chunk_size,
    thinning_factor,
    *,
    reinitialize=False,
    transform_first_param=False,
    logit_indices=(),
):
    saved_samples, saved_log_prob = _load_saved_chain(
        refined_sample_path, refined_log_prob_path, n_walkers
    )
    if saved_samples is None:
        if reinitialize:
            raise FileNotFoundError(
                "--re-initialize requires existing non-empty refined sample and "
                f"log-probability files: {refined_sample_path}, {refined_log_prob_path}"
            )
        burnin_samples = np.genfromtxt(burnin_sample_path, delimiter=",")
        burnin_samples = np.atleast_2d(burnin_samples)
        burnin_samples = burnin_samples.reshape(-1, n_walkers, burnin_samples.shape[-1])
        burnin_log_prob = np.genfromtxt(burnin_log_prob_path, delimiter=",")
        burnin_log_prob = np.atleast_2d(burnin_log_prob).reshape(-1, n_walkers)
        best_sample = _maximum_likelihood_sample(
            burnin_samples, burnin_log_prob, transform_first_param, logit_indices
        )
        return burnin_samples, burnin_log_prob, best_sample, 0

    best_sample = _maximum_likelihood_sample(
        saved_samples, saved_log_prob, transform_first_param, logit_indices
    )
    thinned_size = chunk_size // thinning_factor
    completed_chunks = saved_samples.shape[0] // thinned_size
    return saved_samples, saved_log_prob, best_sample, completed_chunks


if __name__ == "__main__":
    source_n_walkers = 32
    source_transform_first_param = True
    NAG = 7
    prefix = ""

    burn_in_schedule = [
        (0.10, 500),
        (0.20, 500),
        (0.30, 500),
        (0.40, 500),
        (0.50, 500),
        (0.60, 500),
        (0.70, 500),
        (0.80, 500),
        (0.90, 500),
        (1.00, 500),
    ]
    TRANSFORM_FIRST_PARAM = True
    run_label = "_betat" if TRANSFORM_FIRST_PARAM else ""

    import argparse

    parser = argparse.ArgumentParser(
        description="Continue calibration from an evosax fit by default, or fade in one feature from an MCMC chain."
    )
    add_control_arguments(parser)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--logit-parameters",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Sample these named parameters in logit space (bounds must lie within [0, 1]); plots and result pickles remain in physical space.",
    )
    parser.add_argument(
        "--source-logit-parameters",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Named parameters stored in logit space in the source MCMC chain.",
    )
    parser.add_argument(
        "--start-from-evosax",
        dest="start_from_evosax",
        action="store_true",
        default=True,
        help="Start walkers around the evosax fit (the default unless another initialization is selected).",
    )
    parser.add_argument(
        "--start-from-mcmc",
        dest="start_from_evosax",
        action="store_false",
        default=True,
        help="Start from an MCMC chain using the specified model controls.",
    )
    parser.add_argument(
        "--fade-in",
        "--fade_in",
        dest="fade_in",
        choices=(
            "none",
            "mistry_population",
            "beta_binomial_overdispersion",
            "cross_immunity_pathogen",
        ),
        default=None,
        help="Ramp in this enabled feature from an MCMC chain using the other specified controls.",
    )
    parser.add_argument(
        "--source-sample-path",
        help="Path to the source refined chain; defaults to the legacy emcee filename.",
    )
    parser.add_argument(
        "--source-n-walkers",
        type=int,
        default=source_n_walkers,
        help="Number of walkers in the source chain (default: 32).",
    )
    parser.add_argument(
        "--source-untransformed",
        action="store_true",
        help="The source chain stores beta in physical rather than transformed space.",
    )
    parser.add_argument(
        "--lhs-init",
        action="store_true",
        help="Initialize walkers from a Latin hypercube sample over all parameter bounds and skip the burn-in stage.",
    )
    parser.add_argument(
        "--main-seed",
        type=int,
        default=261206,
        help="Main seed for random number generation (default: 261206).",
    )
    parser.add_argument(
        "--re-initialize",
        action="store_true",
        help="Reposition walkers around the maximum-likelihood point in the existing "
        "refined chain, preserving its samples and continuing the chunk count.",
    )
    parser.add_argument(
        "--burn-in-length",
        type=int,
        default=1000,
        help="Length of the burn-in period for MCMC (default: 1000).",
    )
    args = parser.parse_args()
    try:
        controls = controls_from_args(args)
        if args.start_from_evosax and args.fade_in is not None:
            parser.error("--start-from-evosax cannot be combined with --fade-in")
        if args.start_from_evosax and args.lhs_init:
            parser.error("--start-from-evosax cannot be combined with --lhs-init")
        if args.fade_in is not None and args.lhs_init:
            parser.error("--fade-in cannot be combined with --lhs-init")
        start_from_evosax = (
            args.start_from_evosax is not False
            and args.fade_in is None
            and not args.lhs_init
        )
        source_controls = _source_controls_for_fade_in(controls, args.fade_in)
    except ValueError as exc:
        parser.error(str(exc))
    pathogen, lockdown, option1, option2 = controls.legacy_options()
    param_names, bounds = parameters_names_bounds(
        pathogen, lockdown, option1, option2, NAG=NAG
    )
    source_param_names, source_bounds = parameters_names_bounds(
        pathogen, lockdown, source_controls.option1, option2, NAG=NAG
    )
    try:
        logit_indices = _logit_parameter_indices(
            param_names, bounds, args.logit_parameters, TRANSFORM_FIRST_PARAM
        )
        source_logit_indices = _logit_parameter_indices(
            source_param_names, source_bounds, args.source_logit_parameters,
            not args.source_untransformed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    logit_label = _logit_run_label(param_names, logit_indices)
    run_label += logit_label
    if controls.fixed_age_index is not None and controls.fixed_age_index >= NAG:
        parser.error("--fixed_age_index must be less than the number of age groups")
    if controls.improved_covid_exclusion:
        from data_processing import validate_covid_exclusion_data

        try:
            validate_covid_exclusion_data(
                dedup=controls.deduplicate,
                dpx=controls.exclude_duplicates,
                sac=controls.school_age_children,
                hosp=True,
                NAG=NAG,
            )
        except ValueError as exc:
            parser.error(str(exc))
    pathogens, option2s, seeds = [pathogen], [option2], [args.seed]
    source_option1 = source_controls.option1
    if controls.school_age_children:
        from Parameters.census_population import CENSUS_AGE_POP_sac as CENSUS_AGE_POP
    else:
        from Parameters.census_population import CENSUS_AGE_POP
    source_n_walkers = args.source_n_walkers
    if args.source_untransformed:
        source_transform_first_param = False
    if source_n_walkers <= 0:
        parser.error("--source-n-walkers must be positive")
    lhs_init = args.lhs_init
    lhs_label = "_lhs" if lhs_init else ""
    main_seed = args.main_seed
    progress_interval = 100
    if "bb" in option1 and "ximm" in option1:
        parser.error("beta-binomial and cross-immunity targets must be fit separately")
    fade_option = None
    if not lhs_init:
        try:
            fade_option = _fade_in_option(option1, source_option1)
        except ValueError as exc:
            parser.error(str(exc))
    ramp_label = (
        "_mtyscale"
        if (
            ("mty" in option1)
            and not ((args.fade_in is None) or (args.fade_in == "none"))
        )
        else ""
    ) + (
        "_rhoscale"
        if (
            ("bb" in option1)
            and not ((args.fade_in is None) or (args.fade_in == "none"))
        )
        else ""
    )
    if start_from_evosax:
        ramp_label += "_evosax"
        burn_in_schedule = [(1.0, args.burn_in_length)]
    if lhs_init:
        run_label += lhs_label

    for pathogen, option2 in zip(pathogens, option2s):
        print(f"Checking likelihood input data for {pathogen}...", flush=True)
        try:
            get_emcee_model(
                pathogen,
                lockdown,
                option1,
                option2,
                NAG=NAG,
                transform_first_param=TRANSFORM_FIRST_PARAM,
                logit_indices=logit_indices,
            )
        except (OSError, ValueError) as exc:
            parser.error(f"Likelihood data preflight failed for {pathogen}: {exc}")
        print(f"Likelihood data preflight passed for {pathogen}.", flush=True)

    # Red-blue moves require at least twice as many walkers as parameters.
    n_params = max(
        len(parameters_names_bounds(pathogen, lockdown, option1, option2, NAG=NAG)[0])
        for pathogen, option2 in zip(pathogens, option2s)
    )
    n_walkers = max(32, 2 * n_params)
    print(f"Using {n_walkers} walkers for up to {n_params} parameters.", flush=True)

    os.makedirs("Outputs", exist_ok=True)
    for pathogen, option2, seed in zip(pathogens, option2s, seeds):
        if lhs_init or args.re_initialize:
            break
        key = jax.random.PRNGKey(main_seed)
        burnin_sample_path = (
            f"Outputs/mcmc_samples_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_burnin.csv"
        )
        burnin_log_prob_path = (
            f"Outputs/mcmc_log_prob_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_burnin.csv"
        )

        if os.path.exists(burnin_sample_path) and os.path.exists(burnin_log_prob_path):
            print(
                f"Found existing burn-in files for {pathogen}. Skipping burn-in and moving to refinement."
            )
            continue
        source_sample_path = args.source_sample_path or (
            f"Outputs/mcmc_samples_DESnooker_emcee{pathogen}_{lockdown}_"
            f"{source_option1}_{option2}_{seed}"
            f"{'_betat' if source_transform_first_param else ''}"
            f"{_logit_run_label(source_param_names, source_logit_indices)}_refined.csv"
        )
        param_names, bounds = parameters_names_bounds(
            pathogen, lockdown, option1, option2, NAG=NAG
        )
        key, initial_key = jax.random.split(key)
        if start_from_evosax:
            initial_pos = _evosax_initial_positions(
                initial_key,
                pathogen,
                seed,
                lockdown,
                option1,
                option2,
                n_walkers,
                bounds,
                transform_first_param=TRANSFORM_FIRST_PARAM,
                param_names=param_names,
                logit_indices=logit_indices,
            )
            print(f"Starting {pathogen} from the evosax fit.", flush=True)
        else:
            source_param_names, _ = parameters_names_bounds(
                pathogen, lockdown, source_option1, option2, NAG=NAG
            )
            initial_pos = load_initial_positions(
                initial_key,
                source_sample_path,
                source_n_walkers,
                n_walkers,
                source_param_names,
                param_names,
                bounds,
                source_transform_first_param=source_transform_first_param,
                transform_first_param=TRANSFORM_FIRST_PARAM,
                source_logit_indices=source_logit_indices,
                logit_indices=logit_indices,
            )
            print(f"Starting {pathogen} from {source_sample_path}", flush=True)
        trace_param_names = (
            ["BETA_TRANSFORMED"] + param_names[1:]
            if TRANSFORM_FIRST_PARAM
            else param_names
        )
        burnin_trace_dir = f"Figures/mcmc_burnin_traces_DESnooker_{prefix}{pathogen}_{lockdown}_{option1}_{option2}_{seed}{run_label}{ramp_label}"
        burnin_sampler = run_burn_in_for_pathogen(
            key,
            pathogen,
            lockdown,
            option1,
            option2,
            seed,
            NAG,
            prefix,
            n_walkers,
            burn_in_schedule,
            CENSUS_AGE_POP,
            initial_pos,
            transform_first_param=TRANSFORM_FIRST_PARAM,
            progress_interval=progress_interval,
            trace_dir=burnin_trace_dir,
            param_names=trace_param_names,
            source_option1=source_option1,
            logit_indices=logit_indices,
        )
        acceptance_fraction = np.mean(burnin_sampler.acceptance_fraction)
        print(f"Acceptance fraction: {acceptance_fraction:.4f}")
        samples = burnin_sampler.get_chain()
        log_prob = burnin_sampler.get_log_prob()
        np.savetxt(
            burnin_sample_path, samples.reshape(-1, samples.shape[-1]), delimiter=","
        )
        np.savetxt(burnin_log_prob_path, log_prob, delimiter=",")

    n_samples = 1000000
    chunk_size = 10000
    thinning_factor = 100
    total_chunks = n_samples // chunk_size

    refined_state = {}
    pools = {}

    for pathogen, option2, seed in zip(pathogens, option2s, seeds):
        key = jax.random.PRNGKey(main_seed)
        burnin_sample_path = (
            f"Outputs/mcmc_samples_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_burnin.csv"
        )
        burnin_log_prob_path = (
            f"Outputs/mcmc_log_prob_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_burnin.csv"
        )
        refined_sample_path = (
            f"Outputs/mcmc_samples_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_refined.csv"
        )
        refined_log_prob_path = (
            f"Outputs/mcmc_log_prob_DESnooker_{prefix}{pathogen}_{lockdown}_"
            f"{option1}_{option2}_{seed}{run_label}{ramp_label}_refined.csv"
        )

        if lhs_init and not args.re_initialize:
            current_samples, current_log_prob = _load_saved_chain(
                refined_sample_path, refined_log_prob_path, n_walkers
            )
            if current_samples is None:
                _, bounds = parameters_names_bounds(
                    pathogen, lockdown, option1, option2, NAG=NAG
                )
                initial_pos = latin_hypercube_initial_positions(
                    seed,
                    n_walkers,
                    bounds,
                    transform_first_param=TRANSFORM_FIRST_PARAM,
                    logit_indices=logit_indices,
                )
                current_samples = initial_pos[np.newaxis]
                current_log_prob = None
                best_sample = initial_pos[0]
                completed_chunks = 0
            else:
                best_sample = _maximum_likelihood_sample(
                    current_samples, current_log_prob, TRANSFORM_FIRST_PARAM, logit_indices
                )
                completed_chunks = current_samples.shape[0] // (
                    chunk_size // thinning_factor
                )
        else:
            current_samples, current_log_prob, best_sample, completed_chunks = (
                load_refined_chain_or_burnin(
                    burnin_sample_path,
                    burnin_log_prob_path,
                    refined_sample_path,
                    refined_log_prob_path,
                    n_walkers,
                    chunk_size,
                    thinning_factor,
                    reinitialize=args.re_initialize,
                    transform_first_param=TRANSFORM_FIRST_PARAM,
                    logit_indices=logit_indices,
                )
            )

        if args.re_initialize:
            print(
                f"Re-initializing {pathogen} around the maximum-likelihood "
                "sample from the existing refined chain.",
                flush=True,
            )
        elif completed_chunks == 0 and lhs_init:
            print(f"Starting refined chain from Latin hypercube sample for {pathogen}.")
        elif completed_chunks == 0:
            print(f"Starting refined chain from burn-in for {pathogen}.")
        else:
            print(
                f"Resuming refined chain for {pathogen} from chunk {completed_chunks}."
            )

        refined_state[pathogen] = {
            "key": key,
            "option2": option2,
            "seed": seed,
            "burnin_sample_path": burnin_sample_path,
            "burnin_log_prob_path": burnin_log_prob_path,
            "refined_sample_path": refined_sample_path,
            "refined_log_prob_path": refined_log_prob_path,
            "current_samples": current_samples,
            "current_log_prob": current_log_prob,
            "completed_chunks": completed_chunks,
            "best_sample": best_sample,
            "reinitialize": args.re_initialize,
        }
        pools[pathogen] = Pool(
            processes=(n_walkers + 1) // 2,
            initializer=_init_worker,
            initargs=(
                pathogen,
                lockdown,
                option1,
                option2,
                NAG,
                CENSUS_AGE_POP,
                TRANSFORM_FIRST_PARAM,
                1.0,
                1.0,
                1.0,
                logit_indices,
            ),
        )

    for chunk_n in range(total_chunks):
        for pathogen in pathogens:
            state = refined_state[pathogen]
            if chunk_n < state["completed_chunks"]:
                continue

            if (chunk_n == 0 and not lhs_init) or state["reinitialize"]:
                initial_pos = None
                history_samples = None
            else:
                initial_pos = state["current_samples"][-1]
                history_samples = state["current_samples"]

            psampler = run_emcee(
                state["key"],
                pathogen,
                lockdown,
                option1,
                state["option2"],
                state["seed"],
                NAG=NAG,
                startx=state["best_sample"],
                initial_pos=initial_pos,
                spread=1e-4,
                sigma=1e-5,
                num_walkers=n_walkers,
                num_steps=chunk_size,
                census_age_pop=CENSUS_AGE_POP,
                pool=pools[pathogen],
                history_samples=history_samples,
                transform_first_param=TRANSFORM_FIRST_PARAM,
                startx_in_sampling_space=True,
                progress_interval=progress_interval,
                logit_indices=logit_indices,
            )
            state["reinitialize"] = False

            acceptance_fraction = np.mean(psampler.acceptance_fraction)
            print(
                f"Acceptance fraction ({pathogen}, chunk {chunk_n} of {total_chunks}): {acceptance_fraction:.4f}"
            )

            new_samples = psampler.get_chain()
            new_log_prob = psampler.get_log_prob()
            # Include the final generation so chunk restarts retain the endpoint.
            new_samples = new_samples[thinning_factor - 1 :: thinning_factor]
            new_log_prob = new_log_prob[thinning_factor - 1 :: thinning_factor]

            if chunk_n == 0 and not args.re_initialize:
                state["current_samples"] = new_samples
                state["current_log_prob"] = new_log_prob
            else:
                state["current_samples"] = np.concatenate(
                    [state["current_samples"], new_samples], axis=0
                )
                state["current_log_prob"] = np.concatenate(
                    [state["current_log_prob"], new_log_prob], axis=0
                )

            np.savetxt(
                state["refined_sample_path"],
                state["current_samples"].reshape(
                    -1, state["current_samples"].shape[-1]
                ),
                delimiter=",",
            )
            np.savetxt(
                state["refined_log_prob_path"], state["current_log_prob"], delimiter=","
            )

            best_params = np.asarray(
                _maximum_likelihood_sample(
                    state["current_samples"],
                    state["current_log_prob"],
                    TRANSFORM_FIRST_PARAM,
                    logit_indices,
                ),
                dtype=np.float64,
            )
            state["best_sample"] = best_params
            log_likelihood = np.asarray(state["current_log_prob"]) - np.asarray(
                _sampling_log_jacobian(
                    state["current_samples"], TRANSFORM_FIRST_PARAM, logit_indices
                )
            )
            best_neg_log_likelihood = float(
                -np.max(
                    np.where(np.isfinite(log_likelihood), log_likelihood, -np.inf)
                )
            )
            best_params_to_save = np.asarray(
                _to_physical_space(best_params, TRANSFORM_FIRST_PARAM, logit_indices),
                dtype=np.float64,
            )
            results_dir = f"Data/Processed/results{str(state['seed'])[:6]}"
            os.makedirs(results_dir, exist_ok=True)
            emcee_results_path = f"{results_dir}/emcee_{prefix}{pathogen}{lockdown}{option1}{state['option2']}{state['seed']}{lhs_label}.pickle"
            with open(emcee_results_path, "wb") as f:
                pickle.dump(
                    {
                        "final_population": np.asarray([best_params_to_save]),
                        "final_fitness": np.asarray([best_neg_log_likelihood]),
                    },
                    f,
                )

            param_names, _ = parameters_names_bounds(
                pathogen, lockdown, option1, state["option2"], NAG=NAG
            )
            if TRANSFORM_FIRST_PARAM:
                param_names = ["BETA_TRANSFORMED"] + param_names[1:]
            plot_traces(
                state["current_samples"],
                param_names,
                pathogen,
                lockdown,
                option1,
                state["option2"],
                state["seed"],
                separate_walkers=False,
                show_autocorrelation=True,
                logit_indices=logit_indices,
                output_path=(
                    f"Figures/mcmc_traces_DESnooker_{pathogen}_{lockdown}_{option1}_{state['option2']}_{state['seed']}{logit_label}{lhs_label}all_walkers.png"
                    if lhs_init or logit_indices
                    else None
                ),
            )

    print("Closing processing pools...")
    for p in pools.values():
        p.close()
        p.join()
