# import jax.numpy as np

import pickle
import re
import sys
from dataclasses import dataclass, fields

import contact_model as cm
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from control_parameters import ControlParameters


class FakeOpt:
    def __init__(self, x):
        self.x = x


@jax.tree_util.register_pytree_node_class
@dataclass
class ModelParameters:
    """Model inputs; obs_multiplier is currently a neutral, unused time series."""

    full_points: jax.Array | np.ndarray
    aging_rate: jax.Array | np.ndarray
    birth_rate: jax.Array | np.ndarray
    contact_matrix: jax.Array | np.ndarray
    beta: jax.Array | float
    wane: jax.Array | np.ndarray
    s_rel: jax.Array | np.ndarray
    i_rel: jax.Array | np.ndarray
    p_obs: jax.Array | np.ndarray
    obs_age: jax.Array | np.ndarray
    relative_contact: jax.Array | np.ndarray
    vax_rate: jax.Array | np.ndarray
    maternal_immunity: jax.Array | np.ndarray
    rec_up: jax.Array | np.ndarray
    rec_same: jax.Array | np.ndarray
    import_strength: jax.Array | np.ndarray
    obs_multiplier: jax.Array | np.ndarray

    def __post_init__(self):
        for name in (
            "birth_rate",
            "relative_contact",
            "vax_rate",
            "maternal_immunity",
            "import_strength",
            "obs_multiplier",
        ):
            if getattr(self, name).shape[0] != self.full_points.shape[0]:
                raise ValueError(
                    f"Time-varying parameter '{name}' must match full_points along its first axis"
                )

    def tree_flatten(self):
        return tuple(getattr(self, field.name) for field in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        # JAX may reconstruct trees with abstract or batched leaves.
        instance = cls.__new__(cls)
        for field, value in zip(fields(cls), children):
            setattr(instance, field.name, value)
        return instance


###### Utility functions ######


def date_to_t(date, start_date=pd.to_datetime("1970-01-01")):
    """
    Convert date to time index
    """
    date_time = pd.to_datetime(date)
    return (date_time - start_date).days


def t_to_date(t, start_date=pd.to_datetime("1970-01-01")):
    """
    Convert time index to date
    """
    return start_date + pd.DateOffset(days=t)


def real_to_p(number):
    """
    Map real number to (0,1) interval
    """
    return 1 / (1 + np.exp(-number))


def p_to_real(probability):
    """
    Map (0,1) interval to real number
    """
    return np.log(probability / (1 - probability))


def increment_to_vec(increment, length):
    """
    Convert increment to vector
    """
    return np.array([max(0, 1 - i * increment) for i in range(length)])


def to_increment(vec):
    """
    Convert vector to increment, or just return value
    """
    if isinstance(vec, np.ndarray):
        return 1 - vec[1]
    else:
        return vec


def calculate_population_size(values, N_S=3, NAG=7):
    """
    Calculate population size from model output
    """
    population_size = jnp.sum(values[1:-NAG].reshape(2 * N_S, NAG, -1), axis=0).T
    population_size = population_size.at[:, 0].add(values[0, :])
    return population_size


def age_detection(
    NAG,
    young_immunity,
    old_immunity,
    young_old,
    maternal_immunity=None,
    linear=True,
    min_obs=0.05,
    n_infant_groups=2,
):
    """
    Calculate age-specific relative probabilty of detection from parameters.
    young_immunity: immunity gained by aging an age group
    old_immunity: immunity lost by aging an age group
    young_old: half the ratio of young to old susceptibility
    maternal_immunity: extra protection given to infants (optional)
    """
    if maternal_immunity is None:
        x = np.arange(NAG)
        if not linear:
            OBS = np.minimum(1, 2 * young_old) * young_immunity**x + np.minimum(
                1, 2 * (1 - young_old)
            ) * old_immunity ** (NAG - 1 - x)
        elif linear:
            OBS = np.max(
                (
                    min_obs * np.ones(NAG),
                    np.minimum(1, 2 * young_old) - young_immunity * x,
                    np.minimum(1, 2 * (1 - young_old)) - old_immunity * (NAG - 1 - x),
                ),
                axis=0,
            )
    else:
        x = np.arange(NAG - n_infant_groups)
        OBS_noninfant = np.max(
            (
                min_obs * np.ones(NAG - n_infant_groups),
                np.minimum(1, 2 * young_old) - young_immunity * x,
                np.minimum(1, 2 * (1 - young_old))
                - old_immunity * (NAG - 1 - n_infant_groups - x),
            ),
            axis=0,
        )
        OBS_infant = np.max(
            (
                min_obs * np.ones(n_infant_groups),
                np.min(
                    (
                        np.ones(n_infant_groups),
                        np.minimum(1, 2 * young_old)
                        - 2
                        * (maternal_immunity - 0.5)
                        * np.arange(n_infant_groups, 0, -1),
                    ),
                    axis=0,
                ),
            ),
            axis=0,
        )
        OBS = np.concatenate((OBS_infant, OBS_noninfant))
    return OBS / np.max(OBS)


# DIS_INF_RATIO = 0.29/0.43 is the ratio of protection against disease to protection against infection from Basta et al 2008
# MIN_EFF = 0.39 is the maximum lower CI of vaccine effectiveness in adults, so ESP (protection against infection and illness in adults, terminology from Basta et al 2008) should be at least this large - from CDC
# CHILD_EFF_RATIO = 1.54 is the ratio of vaccine effectiveness in children to that in adults, so ESP should be at most 1/CHILD_EFF_RATIO
def constrained_immunity(
    extra_immunity,
    first_immunity,
    first_dis_inf_factor,
    DIS_INF_RATIO=0.674,
    MIN_EFF=0.39,
    CHILD_EFF_RATIO=1.54,
):
    """
    Convert free parameters between 0 and 1 to immunity parameters constrained by flu vaccine data
    """
    total_eff = MIN_EFF + extra_immunity * (1 / CHILD_EFF_RATIO - MIN_EFF)
    child_eff = (1 - CHILD_EFF_RATIO * total_eff) / (1 - total_eff)
    base_immunity = child_eff + first_immunity * (1 - child_eff)
    S1 = base_immunity**first_dis_inf_factor
    D1 = base_immunity ** (1 - first_dis_inf_factor)

    factor = (
        (1 - DIS_INF_RATIO)
        + jnp.sqrt(1 + DIS_INF_RATIO**2 + 2 * DIS_INF_RATIO * (1 - 2 * total_eff))
    ) / 2
    S2 = S1 * (1 - total_eff) / factor
    D2 = D1 * factor
    return jnp.array([1, S1, S2]), jnp.array([1, D1, D2])


def pathogen_parameters(
    pathogen,
    import_multiplier=1e-9,
    incidence_data=False,
    smoothed=False,
    skip_incidence=False,
    hosp=True,
    NAG=7,
    dedup=False,
    dpx=False,
    sac=True,
    improved_covid_exclusion=False,
):
    if improved_covid_exclusion and not skip_incidence:
        from data_processing import validate_covid_exclusion_data

        validate_covid_exclusion_data(dedup=dedup, dpx=dpx, sac=sac, hosp=hosp, NAG=NAG)
        if incidence_data:
            raise ValueError(
                "Improved COVID exclusion is not available for legacy incidence files"
            )
    ARRIVALS = jnp.asarray(
        np.genfromtxt("Data/Processed/arrivals_daily.csv", delimiter=",")
    )
    if "RSV" in pathogen:
        REC_UP = jnp.array([1 / 4.9, 1 / 4.1, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 4.1])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt("Data/Processed/RSV_positivity_daily.csv", delimiter=",")
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/RSV_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_RSV_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_RSV_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_RSV_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_RSV_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_RSV_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_RSV_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "InfluenzaA" in pathogen:
        REC_UP = jnp.array([1 / 3.0, 1 / 3.0, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 3.0])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/InfluenzaA_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/Influenza_A_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_InfluenzaA_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_InfluenzaA_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_InfluenzaA_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_InfluenzaA_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_InfluenzaA_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_InfluenzaA_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "InfluenzaB" in pathogen:
        REC_UP = jnp.array([1 / 3.0, 1 / 3.0, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 3.0])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/InfluenzaB_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/Influenza_B_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_InfluenzaB_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_InfluenzaB_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_InfluenzaB_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_InfluenzaB_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_InfluenzaB_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_InfluenzaB_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "Parainfluenza3" in pathogen:
        REC_UP = jnp.array([1 / 3.0, 1 / 3.0, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 3.0])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/Parainfluenza3_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/Influenza_A_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_Parainfluenza3_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_Parainfluenza3_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Parainfluenza3_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Parainfluenza3_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Parainfluenza3_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Parainfluenza3_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "Adenovirus" in pathogen:
        REC_UP = jnp.array([1 / 3.0, 1 / 3.0, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 3.0])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/Adenovirus_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/Influenza_A_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_Adenovirus_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_Adenovirus_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Adenovirus_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Adenovirus_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Adenovirus_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Adenovirus_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "Metapneumovirus" in pathogen:
        REC_UP = np.array([1 / 4.9, 1 / 4.1, 0.0])  # based on RSV - Okiro 2010
        REC_SAME = np.array([0.0, 0.0, 1 / 4.1])  # based on RSV - Okiro 2010
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/Metapneumovirus_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/RSV_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
        if incidence_data:
            if incidence_data == "Old":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_unsalvage_panel_positive_Metapneumovirus_matched_noncovid_ARI_hospitalizations_proportional_incidence.csv",
                        index_col=0,
                    ).values
                )
            elif incidence_data == "orig":
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_ARI_Metapneumovirus_incidence_age_daily.csv",
                        index_col=0,
                    )
                )
            elif smoothed:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Metapneumovirus_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily_smoothed.csv",
                        index_col=0,
                    ).values
                )
            else:
                data = jnp.asarray(
                    pd.read_csv(
                        "Data/Processed/KPSC_panel_proportion_positive_ARI_nonCOVID_Metapneumovirus_incidence_age"
                        + ["", "_hosp"][hosp]
                        + "_daily.csv",
                        index_col=0,
                    ).values
                )
        elif not improved_covid_exclusion and not skip_incidence:
            positives = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Metapneumovirus_positive_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
            total_tests = jnp.asarray(
                pd.read_csv(
                    "Data/Processed/KPSC_panel_Metapneumovirus_total_counts"
                    + ["", "_hospday"][hosp]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"][sac]
                    + ["", "_dedup"][dedup]
                    + ["", "_dpx"][dpx]
                    + ".csv",
                    header=None,
                ).values
            )
    elif "test" in pathogen:
        REC_UP = jnp.array([1 / 3.0, 1 / 3.0, 0.0])
        REC_SAME = jnp.array([0.0, 0.0, 1 / 3.0])
        IMPORT_STRENGTH = (
            import_multiplier
            * ARRIVALS
            * jnp.asarray(
                np.genfromtxt(
                    "Data/Processed/Metapneumovirus_positivity_daily.csv", delimiter=","
                )
            )
        )
        p_time_to_obs = jnp.asarray(
            pd.read_csv(
                "Data/Processed/Influenza_A_incubation_admittance_distribution.csv",
                delimiter=",",
                header=None,
            ).values
        )
    if skip_incidence:
        return REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs
    if improved_covid_exclusion:
        from data_processing import covid_exclusion_panel_counts

        total_tests, positives = (
            jnp.asarray(counts.values)
            for counts in covid_exclusion_panel_counts(pathogen)
        )
    # join positives and total_tests into a single array with shape (time, age_group, 2)
    if not incidence_data:
        data = jnp.stack((total_tests, positives), axis=-1)
    return REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, data


# @partial(jax.jit, static_argnames=['pathogen','lockdown','option1','option2'])

# jax-safe importations for x_to_params
from new_vax import flu_eff_vax_rate, rsv_eff_vax_rate, rsv_maternal_immunity
from Parameters.times_and_contacts import FF as defaultFF
from Parameters.times_and_contacts import TT as defaultTT


def x_to_params(
    x,
    pathogen,
    lockdown=None,
    option1=None,
    option2=None,
    fixed_params=None,
    import_multiplier=1e-9,
    end_date="2025-05-01",
    print_params=False,
    rescale=None,
    return_contact=False,
    NAG=7,
    wrong_aging=False,
    birth_rate_multiplier=1.0,
    coupling_scale=1.0,
):
    """Map fitted parameters to ModelParameters, optionally with contact multipliers.

    Multiply each new interaction contribution by the shared coupling_scale so
    the existing burn-in schedule ramps all enabled interactions together.
    """
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        if pathogen.fixed_age_index is not None and pathogen.fixed_age_index >= NAG:
            raise ValueError("fixed_age_index must be less than NAG")
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    true_NAG = 7
    if "months" in option1:
        NAG = true_NAG = 65
    elif "split" in option1:
        NAG = true_NAG = 8
    if fixed_params is None:
        if "months" in option1:
            from Parameters.census_population import AGING_RATE_months as AGING_RATE
        elif NAG > 7:
            from Parameters.census_population import AGING_RATE_split as AGING_RATE
        elif "sac" in option1:
            from Parameters.census_population import AGING_RATE_sac as AGING_RATE
        else:
            from Parameters.census_population import AGING_RATE
        if wrong_aging:
            AGING_RATE = AGING_RATE.at[4].set(1 / (22 * 365))
        if "months" in option1:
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
                    + ["", "_mod"]["cmod" in option2]
                    + ["", "_split"][NAG > 7]
                    + ["", "_sac"]["sac" in option1]
                    + "_contact_all_"
                    + ["US_Census", "Mistry"]["mty" in option1]
                    + ".csv",
                    delimiter=",",
                    header=None,
                ).values
            )
        BIRTH_RATE = birth_rate_multiplier * jnp.asarray(
            np.genfromtxt("Data/Processed/birth_rate_daily.csv", delimiter=",")
        )
        if pathogen == "sim":
            _, _, IMPORT_STRENGTH, _ = pathogen_parameters(
                "test",
                import_multiplier=import_multiplier,
                skip_incidence=True,
                sac="sac" in option1,
                dedup="dedup" in option1,
                dpx="dpx" in option1,
            )
        else:
            REC_UP, REC_SAME, IMPORT_STRENGTH, _ = pathogen_parameters(
                pathogen,
                import_multiplier=import_multiplier,
                skip_incidence=True,
                sac="sac" in option1,
                dedup="dedup" in option1,
                dpx="dpx" in option1,
            )
    else:
        FULL_POINTS, AGING_RATE, BIRTH_RATE, CONTACT_MATRIX = fixed_params[:4]
        REC_UP, REC_SAME, IMPORT_STRENGTH = fixed_params[-3:]

    if "clike" in option2:
        with np.printoptions(threshold=np.inf, linewidth=np.inf):
            print(CONTACT_MATRIX[12])
            print(CONTACT_MATRIX[-4])
        print(option2)
        match = re.search(r"(\d)clike(\d)", option2)
        print(match, match.group(1), match.group(2))
        if match:
            i = int(match.group(1))
            j = int(match.group(2))
            if true_NAG == 65:
                age_map = [
                    jnp.arange(0, 3),
                    jnp.arange(3, 12),
                    jnp.arange(12, 5 * 12),
                ] + [
                    jnp.array([5 * 12 + k]) for k in range(7 + ("split" in option1) - 3)
                ]
                target_idx = age_map[i]
                source_idx = age_map[j]
                source_rows = CONTACT_MATRIX[source_idx[0], :]
                if source_rows.ndim == 1:
                    source_rows = source_rows[None, :]
                if source_rows.shape[0] == 1 and target_idx.shape[0] > 1:
                    source_rows = jnp.repeat(source_rows, target_idx.shape[0], axis=0)
                print(target_idx, source_idx)
                print(source_rows)
                CONTACT_MATRIX = CONTACT_MATRIX.at[target_idx, :].set(source_rows)
            else:
                CONTACT_MATRIX = CONTACT_MATRIX.at[i, :].set(CONTACT_MATRIX[j, :])
        with np.printoptions(threshold=np.inf, linewidth=np.inf):
            print(CONTACT_MATRIX[12])
            print(CONTACT_MATRIX[-4])
    if "cboost" in option2:
        match = re.search(r"cboost(\d+)", option2)
        CBOOST = int(match.group(1))
        if true_NAG == 65:
            print("Contact boost:", CBOOST)
            CONTACT_MATRIX = CONTACT_MATRIX.at[12 : 5 * 12, 12 : 5 * 12].set(
                CONTACT_MATRIX[12 : 5 * 12, 12 : 5 * 12] * CBOOST
            )
        else:
            CONTACT_MATRIX = CONTACT_MATRIX.at[2, 2].set(CONTACT_MATRIX[2, 2] * CBOOST)

    if rescale is not None:
        x = rescale[:, 0] + x * (rescale[:, 1] - rescale[:, 0])

    N_S = 3
    EPOCH = pd.to_datetime("1970-01-01")
    END = pd.to_datetime(end_date)
    FULL_PERIOD = pd.date_range(start=EPOCH, end=END, freq="D")
    FULL_POINTS = jnp.array(date_to_t(FULL_PERIOD))

    def match_full_period(values):
        if len(values) == 0:
            raise ValueError("Birth rate and import strength must not be empty")
        if len(values) < len(FULL_POINTS):
            missing = len(FULL_POINTS) - len(values)
            repeats = (missing + min(365, len(values)) - 1) // min(365, len(values))
            values = jnp.concatenate(
                (values, jnp.tile(values[-365:], repeats)[:missing])
            )
        return values[: len(FULL_POINTS)]

    BIRTH_RATE = match_full_period(BIRTH_RATE)
    IMPORT_STRENGTH = match_full_period(IMPORT_STRENGTH)

    n = 0
    if pathogen == "sim":
        REC_UP = jnp.array([x[n], x[n + 1], 0.0])
        REC_SAME = jnp.array([0.0, 0.0, x[n + 1]])
        n += 2
    if "fixbetap" in option2:
        match = re.search(r"fixbetap(\d+)", option2)
        BETA = int(match.group(1)) / (10 ** len(match.group(1)))
    else:
        BETA = x[n]
        n += 1
    if "seasp" in option2:
        match = re.search(r"seasp(\d+)", option2)
        SEASONALITY = int(match.group(1)) / (10 ** len(match.group(1)))
    else:
        SEASONALITY = x[n]
        n += 1
    if "phasep" in option2:
        match = re.search(r"phasep(\d+)", option2)
        OFFSET = int(match.group(1)) / (10 ** len(match.group(1)))
    else:
        OFFSET = x[n]
        n += 1
    MATERNAL_IMMUNITY = jnp.zeros((len(FULL_POINTS), N_S))
    if "wane" in option1:
        WANE = jnp.array([0.0, x[n], x[n + 1]])
        n += 2
    elif "SIRS" in option1:
        WANE = jnp.array([0.0, x[n], 0.0])
        n += 1
    else:
        WANE = jnp.array([0.0, 0.0, x[n]])
        n += 1
    if "SIRS" in option1:
        S_REL = jnp.zeros(N_S)
        S_REL = S_REL.at[0].set(1)
        pobsrel = jnp.ones(N_S)
    elif (
        ("Influenza" in pathogen) and ("free" not in pathogen) and ("nr" not in option2)
    ):
        srel, pobsrel = constrained_immunity(x[n], x[n + 1], x[n + 2])
        S_REL = srel
        n += 3
    elif (
        (pathogen == "RSV")
        or ((pathogen == "Metapneumovirus") and ("rsvdrel" in option2))
    ) and ("nr" not in option2):
        S_REL = jnp.array([1, x[n], x[n] * x[n + 1]])
        pobsrel = jnp.array([1, 0.46, 0.31])  # Henderson 1979
        n += 2
    else:
        S_REL = jnp.array([1, x[n], x[n] * x[n + 1]])
        pobsrel = jnp.array([1, x[n + 2], x[n + 2] * x[n + 3]])
        n += 4
    if ("flexage" not in option2) and ("maxagep" not in option2):
        P_OBS = x[n] * pobsrel
        n += 1
    else:
        P_OBS = pobsrel
    if "kirel" in option1:
        K_CLASS = x[n]
        K_AGE = x[n + 1]
        CLASS_MATRIX = jnp.tile(jnp.arange(N_S).reshape(-1, 1), (1, NAG))
        AGE_MATRIX = jnp.tile(jnp.arange(NAG).reshape(1, -1), (N_S, 1))
        I_REL = jnp.exp(-K_CLASS * CLASS_MATRIX - K_AGE * AGE_MATRIX)
        n += 2
    elif "fullirel" in option1:
        I_REL_CLASS = jnp.array([1, x[n], x[n] * x[n + 1]])
        I_REL_AGE = jnp.array([1] + [x[n + 2 + i] for i in range(NAG - 1)])
        I_REL = I_REL_CLASS[:, None] * I_REL_AGE[None, :]
        n += 2 + NAG - 1
    elif "irel" in option1:
        I_REL = jnp.array([1, x[n], x[n] * x[n + 1]])
        n += 2
    else:
        I_REL = jnp.array([1, 1, 1])
    if "maxmimm" in option1:
        MIMM = 1
        MATERNAL_IMMUNITY = MATERNAL_IMMUNITY.at[:, -1].set(MIMM)
    elif "totalmimm" in option1:
        MIMM = 1
        MATERNAL_IMMUNITY = MATERNAL_IMMUNITY.at[:, :].set(MIMM)
    elif "mimm" in option1:
        MIMM = x[n]
        MATERNAL_IMMUNITY = MATERNAL_IMMUNITY.at[:, -1].set(MIMM)
        n += 1
    if "RSV" in pathogen:
        MATERNAL_IMMUNITY = jnp.minimum(
            1,
            MATERNAL_IMMUNITY
            + rsv_maternal_immunity(
                FULL_POINTS, lookup_correction=("clu" in option1)
            ).reshape(-1, 1),
        )
    if "pathogen" not in option1:
        if lockdown.split("ODip", 1)[0] == "Default":
            FF = defaultFF
            TT = defaultTT
            PIECEWISE_CONTACT = jax.vmap(
                lambda t: cm.piecewise(t, TT, FF, steepness=0.2)
            )(FULL_POINTS)
            RELATIVE_CONTACT = PIECEWISE_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
        elif lockdown.split("ODip", 1)[0] == "FlexStepwise":
            TT = jnp.array(
                [
                    date_to_t(EPOCH),
                    date_to_t("2020-03-19"),
                    date_to_t("2020-03-19") + x[n] * 365,
                    date_to_t("2020-03-19") + (x[n] + x[n + 1]) * 365,
                    date_to_t("2020-03-19") + (x[n] + x[n + 1] + x[n + 2]) * 365,
                ]
            )
            # Fs - element 2 must be bigger than element 1, element 3 must be smaller than element 2, element 4 must be bigger than element 2
            F1 = x[n + 3]  # value between 0 and 1 (first lockdown)
            F2 = (
                F1 + x[n + 4] - F1 * x[n + 4]
            )  # value between x[n+3] and 1 (inter-lockdown)
            F3 = F2 * x[n + 5]  # value less than F2 (second lockdown)
            F4 = F2 + x[n + 6] - F2 * x[n + 6]  # value between F2 and 1 (post-lockdown)
            FF = jnp.array([1, F1, F2, F3, F4])
            PIECEWISE_CONTACT = jax.vmap(
                lambda t: cm.piecewise(t, TT, FF, steepness=0.2)
            )(FULL_POINTS)
            RELATIVE_CONTACT = PIECEWISE_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 7
        elif lockdown == "Mobility":
            mobility_change, mobility_start, mobility_end = cm.get_mobility_data()
            FF = [
                x[n],
                x[n + 1],
            ]
            contact_factor = 1 + FF[0] * mobility_change
            MOBILITY_CONTACT = jnp.ones(len(FULL_POINTS))
            MOBILITY_CONTACT = MOBILITY_CONTACT.at[
                mobility_start : mobility_end + 1
            ].set(contact_factor)
            MOBILITY_CONTACT = MOBILITY_CONTACT.at[mobility_end + 1 :].set(FF[1])
            RELATIVE_CONTACT = MOBILITY_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 2
        elif lockdown == "Mobility2":
            mobility_change, mobility_start, mobility_end = cm.get_mobility_data()
            FF = [
                x[n],
                x[n + 1],
                x[n + 2],
            ]
            contact_factor = 1 + FF[0] * mobility_change + FF[1] * mobility_change**2
            MOBILITY_CONTACT = jnp.ones(len(FULL_POINTS))
            MOBILITY_CONTACT = MOBILITY_CONTACT.at[
                mobility_start : mobility_end + 1
            ].set(contact_factor)
            MOBILITY_CONTACT = MOBILITY_CONTACT.at[mobility_end + 1 :].set(FF[2])
            RELATIVE_CONTACT = MOBILITY_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 3
        elif lockdown == "Taube":
            mobility_change, mobility_start, mobility_end = cm.get_mobility_data()
            contact_factor = (
                2.63692872
                + 1.96488539 * mobility_change
                + -0.03890451 * mobility_change**2
            ) / 2.63692872
            MOBILITY_CONTACT = jnp.ones(len(FULL_POINTS))
            MOBILITY_CONTACT = MOBILITY_CONTACT.at[
                mobility_start : mobility_end + 1
            ].set(contact_factor)
            RELATIVE_CONTACT = MOBILITY_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
        elif "ExponentialFixed" in lockdown:
            FF = [1, 0.2]
            TT = [date_to_t(EPOCH), date_to_t("2020-03-19")]
            RR = [
                0.005,
            ]
            EXPONENTIAL_CONTACT = cm.exponential_recovery(FULL_POINTS, TT, FF, RR)
            RELATIVE_CONTACT = EXPONENTIAL_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
        elif "ExponentialInOut" in lockdown:
            FF = [1, x[n]]
            TT = [date_to_t(EPOCH), date_to_t("2020-01-20"), date_to_t("2020-03-19")]
            RR = [
                x[n + 1],
            ]
            EXPONENTIAL_CONTACT = cm.exponential_in_and_out(FULL_POINTS, TT, FF, RR)
            RELATIVE_CONTACT = EXPONENTIAL_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 2
        elif "ExponentialByAge" in lockdown:
            match = re.search(r"\d", lockdown)
            age_partition = int(match.group()) if match else 6
            FF = [1, x[n]]
            TT = [date_to_t(EPOCH), date_to_t("2020-03-19")]
            RR = jnp.array(
                [
                    [
                        x[n + 1],
                        x[n + 2],
                    ],
                ]
            )
            EXPONENTIAL_CONTACT = cm.exponential_recovery_byage(
                FULL_POINTS, TT, FF, RR, age_partition=age_partition, NAG=NAG
            )
            RELATIVE_CONTACT = EXPONENTIAL_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(
                    2 * jnp.pi * ((FULL_POINTS.reshape(-1, 1) - 274) / 365 - OFFSET)
                )
            )
            n += 3
        elif "Exponential2" in lockdown:
            FF = [1, x[n], x[n + 1]]
            TT = [
                date_to_t(EPOCH),
                date_to_t("2020-03-19"),
                date_to_t("2020-03-19") + x[n + 2] * 365,
            ]
            RR = [x[n + 3], x[n + 4]]
            EXPONENTIAL_CONTACT = cm.exponential_recovery(FULL_POINTS, TT, FF, RR)
            RELATIVE_CONTACT = EXPONENTIAL_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 5
        elif "Exponential" in lockdown:
            FF = [1, x[n]]
            TT = [date_to_t(EPOCH), date_to_t("2020-03-19")]
            RR = [
                x[n + 1],
            ]
            EXPONENTIAL_CONTACT = cm.exponential_recovery(FULL_POINTS, TT, FF, RR)
            RELATIVE_CONTACT = EXPONENTIAL_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 2
        elif lockdown == "Sigmoid":
            FF = [1, x[n]]
            TT = [
                date_to_t(EPOCH),
                date_to_t("2020-03-19"),
                date_to_t("2020-03-19") + x[n + 1] * 365,
            ]
            RR = [
                x[n + 2],
            ]
            SIGMOID_CONTACT = cm.sigmoid_recovery(FULL_POINTS, TT, FF, RR)
            RELATIVE_CONTACT = SIGMOID_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 3
        elif lockdown == "RSV0415":
            TT = jnp.array(
                [
                    date_to_t("1970-01-01"),
                    date_to_t("2020-03-19"),
                    date_to_t("2020-09-30"),
                    date_to_t("2021-08-18"),
                    date_to_t("2022-06-15"),
                ]
            )
            F1 = x[n]  # value between 0 and 1 (first lockdown)
            F2 = (
                F1 + x[n + 1] - F1 * x[n + 1]
            )  # value between F1 and 1 (inter-lockdown)
            F3 = F2 * x[n + 2]  # value less than F2 (second lockdown)
            F4 = F2 + x[n + 3] - F2 * x[n + 3]  # value between F2 and 1 (post-lockdown)
            FF = jnp.array([1, F1, F2, F3, F4])
            PIECEWISE_CONTACT = jax.vmap(
                lambda t: cm.piecewise(t, TT, FF, steepness=0.2)
            )(FULL_POINTS)
            RELATIVE_CONTACT = PIECEWISE_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 4
        elif lockdown == "PolicyDates":
            TT = np.array(
                [
                    date_to_t(EPOCH),
                    date_to_t("2020-03-19"),  # Newsom announces stay-at-home order
                    date_to_t(
                        "2021-04-27"
                    ),  # CDC amends mask guidance to allow vaccinated individuals to go maskless
                    date_to_t("2021-12-15"),  # CDC reinstates mask guidance
                    date_to_t("2022-03-01"),
                ]
            )  # End of mask mandate in California
            F1 = x[n]  # value between 0 and 1 (first lockdown)
            F2 = (
                F1 + x[n + 1] - F1 * x[n + 1]
            )  # value between F1 and 1 (inter-lockdown)
            F3 = F2 * x[n + 2]  # value less than F2 (second lockdown)
            F4 = F2 + x[n + 3] - F2 * x[n + 3]  # value between F2 and 1 (post-lockdown)
            FF = jnp.array([1, F1, F2, F3, F4])
            PIECEWISE_CONTACT = jax.vmap(
                lambda t: cm.piecewise(t, TT, FF, steepness=0.2)
            )(FULL_POINTS)
            RELATIVE_CONTACT = PIECEWISE_CONTACT * (
                1
                + SEASONALITY
                * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
            )
            n += 4
    if re.search(r"\d{6}", lockdown):
        try:
            with open(
                "Data/Processed/DE_cm_opt_" + str(lockdown) + ".pickle", "rb"
            ) as f:
                opt = pickle.load(f)
        except:
            with open(
                "Data/Processed/DE_cm_opt_" + str(lockdown) + "intermediate.pickle",
                "rb",
            ) as f:
                opt = pickle.load(f)
        x_lockdown = opt.x
        TT = jnp.array(
            [
                date_to_t(EPOCH),
                date_to_t("2020-03-19"),
                date_to_t("2020-03-19") + x_lockdown[0] * 365,
                date_to_t("2020-03-19") + (x_lockdown[0] + x_lockdown[1]) * 365,
                date_to_t("2020-03-19")
                + (x_lockdown[0] + x_lockdown[1] + x_lockdown[2]) * 365,
            ]
        )
        # Fs - element 2 must be bigger than element 1, element 3 must be smaller than element 2, element 4 must be bigger than element 2
        F1 = x_lockdown[3]  # value between 0 and 1 (first lockdown)
        F2 = (
            F1 + x_lockdown[4] - F1 * x_lockdown[4]
        )  # value between F1 and 1 (inter-lockdown)
        F3 = F2 * x_lockdown[5]  # value less than F2 (second lockdown)
        F4 = (
            F2 + x_lockdown[6] - F2 * x_lockdown[6]
        )  # value between F2 and 1 (post-lockdown)
        FF = jnp.array([1, F1, F2, F3, F4])
        PIECEWISE_CONTACT = jax.vmap(lambda t: cm.piecewise(t, TT, FF, steepness=0.2))(
            FULL_POINTS
        )
        RELATIVE_CONTACT = PIECEWISE_CONTACT * (
            1 + SEASONALITY * jnp.cos(2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET))
        )
        if pathogen != "sim":
            n += 7
    elif "pathogen" in option1:
        RELATIVE_CONTACT = fixed_params[9]
    if "ODipTune" in lockdown:
        FO = FF[1] + x[n] - FF[1] * x[n]
        dipdates = jnp.array(
            [date_to_t(EPOCH), date_to_t("2021-12-15"), date_to_t("2022-03-01")]
        )
        dipvalues = jnp.array([1, FO, 1])
        ODIP_CONTACT = jax.vmap(
            lambda t: cm.piecewise(t, dipdates, dipvalues, steepness=0.2)
        )(FULL_POINTS)
        RELATIVE_CONTACT = (
            ODIP_CONTACT[:, None] * RELATIVE_CONTACT
            if RELATIVE_CONTACT.ndim == 2
            else ODIP_CONTACT * RELATIVE_CONTACT
        )
    elif "ODipLinear" in lockdown:
        FO = 0.5 + 0.75 * FF[1]
        # FO = jnp.clip(FO, 0, 1)
        dipdates = jnp.array(
            [date_to_t(EPOCH), date_to_t("2021-12-15"), date_to_t("2022-03-01")]
        )
        dipvalues = jnp.array([1, FO, 1])
        ODIP_CONTACT = jax.vmap(
            lambda t: cm.piecewise(t, dipdates, dipvalues, steepness=0.2)
        )(FULL_POINTS)
        RELATIVE_CONTACT = (
            ODIP_CONTACT[:, None] * RELATIVE_CONTACT
            if RELATIVE_CONTACT.ndim == 2
            else ODIP_CONTACT * RELATIVE_CONTACT
        )
    elif "ODipp" in lockdown:
        match = re.search(r"ODipp(\d+)", lockdown)
        digits = match.group(1)
        minimum = 1.0 if digits == "1000" else int(digits) / (10 ** len(digits))
        FO = minimum + (1 - minimum) * FF[1]
        dipdates = jnp.array(
            [date_to_t(EPOCH), date_to_t("2021-12-15"), date_to_t("2022-03-01")]
        )
        dipvalues = jnp.array([1, FO, 1])
        ODIP_CONTACT = jax.vmap(
            lambda t: cm.piecewise(t, dipdates, dipvalues, steepness=0.2)
        )(FULL_POINTS)
        RELATIVE_CONTACT = (
            ODIP_CONTACT[:, None] * RELATIVE_CONTACT
            if RELATIVE_CONTACT.ndim == 2
            else ODIP_CONTACT * RELATIVE_CONTACT
        )
    elif (
        "ODipEqual" in lockdown or "ODipEqualTrue" in lockdown
    ):  # legacy ODip, inverse of original lockdown
        FO = 1 - FF[1]
        dipdates = jnp.array(
            [date_to_t(EPOCH), date_to_t("2021-12-15"), date_to_t("2022-03-01")]
        )
        dipvalues = jnp.array([1, FO, 1])
        ODIP_CONTACT = jax.vmap(
            lambda t: cm.piecewise(t, dipdates, dipvalues, steepness=0.2)
        )(FULL_POINTS)
        RELATIVE_CONTACT = (
            ODIP_CONTACT[:, None] * RELATIVE_CONTACT
            if RELATIVE_CONTACT.ndim == 2
            else ODIP_CONTACT * RELATIVE_CONTACT
        )
    if "no_lockdown" in lockdown:
        RELATIVE_CONTACT = 1 + SEASONALITY * jnp.cos(
            2 * jnp.pi * ((FULL_POINTS - 274) / 365 - OFFSET)
        )
    if "months" in option1:
        true_OBS_AGE = jnp.zeros(true_NAG)
        NAG = 7 + ("split" in option1)
    if ("maxagep" in option2) & ("dynamic" not in option1):
        if "fixage" in option2:
            match = re.search(r"fixage(\d+)", option2)
            fixed_age_index = int(match.group(1))
        elif ("RSV" in pathogen) and not ("old" in option2):
            fixed_age_index = 0
        else:
            fixed_age_index = NAG - 1
        # search for numbers after maxagep in option2, that number divided by 100 is the value of OBS_AGE for the fixed age group
        match = re.search(r"maxagep(\d+)", option2)
        digits = match.group(1)
        obs_age_max = 1.0 if digits == "1000" else int(digits) / (10 ** len(digits))
        OBS_AGE = jnp.array([0.0] * NAG)
        OBS_AGE = OBS_AGE.at[fixed_age_index].set(obs_age_max)
        # at all other indexes, use x[n:n+NAG-1] in order
        other_indices = jnp.concatenate(
            [jnp.arange(0, fixed_age_index), jnp.arange(fixed_age_index + 1, NAG)]
        )
        OBS_AGE = OBS_AGE.at[other_indices].set(obs_age_max * x[n : n + NAG - 1])
        n += NAG - 1
    elif ("flexage" in option2) & ("dynamic" not in option1):
        OBS_AGE = x[n : n + NAG]
        n += NAG
    elif "dynamic" in option1:
        OBS_AGE = fixed_params[7]
    if "months" in option1:
        true_OBS_AGE = true_OBS_AGE.at[0:3].set(OBS_AGE[0])
        true_OBS_AGE = true_OBS_AGE.at[3:12].set(OBS_AGE[1])
        true_OBS_AGE = true_OBS_AGE.at[12 : 12 * 5].set(OBS_AGE[2])
        if "split" in option1:
            adult_obs_age = OBS_AGE[3:]
        else:
            adult_obs_age = OBS_AGE[jnp.array([3, 4, 4, 5, 6])]
        true_OBS_AGE = true_OBS_AGE.at[12 * 5 :].set(adult_obs_age)
    else:
        true_OBS_AGE = OBS_AGE
    if ("Influenza" in pathogen) and ("nvax" not in option1):
        protection_param = S_REL * P_OBS
        max_eff = (protection_param[-2] - protection_param[-1]) / protection_param[-2]
        VAX_RATE = flu_eff_vax_rate(
            FULL_POINTS, max_eff, lookup_correction=("clu" in option1)
        )
        # if NAG is greater than 7, duplicate the fifth row (index 4) to fill out the additional age groups
        if true_NAG == 8:
            VAX_RATE = jnp.concatenate(
                (
                    VAX_RATE[:, :5],
                    jnp.tile(VAX_RATE[:, 4:5], (1, NAG - 7)),
                    VAX_RATE[:, 5:],
                ),
                axis=1,
            )
        elif true_NAG == 65:
            VAX_RATE = jnp.concatenate(
                (
                    jnp.tile(VAX_RATE[:, 0:1], (1, 3)),
                    jnp.tile(VAX_RATE[:, 1:2], (1, 9)),
                    jnp.tile(VAX_RATE[:, 2:3], (1, 12 * 4)),
                    VAX_RATE[:, 3:5],
                    jnp.tile(VAX_RATE[:, 4:5], (1, 1)),
                    VAX_RATE[:, 5:],
                ),
                axis=1,
            )
        elif "sac" in option1:
            VAX_RATE = jnp.concatenate(
                (VAX_RATE[:, :3], VAX_RATE[:, 4:5], VAX_RATE[:, 4:]), axis=1
            )
    elif (("RSV" in pathogen) and ("nvax" not in option1)) or ("rsvvax" in option1):
        protection_param = S_REL * P_OBS
        max_eff0 = 1 - protection_param[-1]
        max_eff1 = (protection_param[-2] - protection_param[-1]) / protection_param[-2]
        VAX_RATE = rsv_eff_vax_rate(
            FULL_POINTS, max_eff0, max_eff1, lookup_correction=("clu" in option1)
        )
        if true_NAG == 8:
            VAX_RATE = jnp.concatenate(
                (
                    VAX_RATE[:, :5],
                    jnp.tile(VAX_RATE[:, 4:5], (1, NAG - 7)),
                    VAX_RATE[:, 5:],
                ),
                axis=1,
            )
        elif true_NAG == 65:
            VAX_RATE = jnp.concatenate(
                (
                    jnp.tile(VAX_RATE[:, 0:1], (1, 3)),
                    jnp.tile(VAX_RATE[:, 1:2], (1, 9)),
                    jnp.tile(VAX_RATE[:, 2:3], (1, 12 * 4)),
                    VAX_RATE[:, 3:5],
                    jnp.tile(VAX_RATE[:, 4:5], (1, 1)),
                    VAX_RATE[:, 5:],
                ),
                axis=1,
            )
        elif "sac" in option1:
            VAX_RATE = jnp.concatenate(
                (VAX_RATE[:, :3], VAX_RATE[:, 4:5], VAX_RATE[:, 4:]), axis=1
            )
    else:
        if "months" in option1:
            VAX_RATE = jnp.zeros((len(FULL_POINTS), true_NAG))
        else:
            VAX_RATE = jnp.zeros((len(FULL_POINTS), NAG))
    if "ximm" in option1:
        # get next three letters after "ximm"
        ximm_virus = option1.split("ximm")[1][:3]
        smoothed_incidence = pd.read_csv(
            f"Data/Processed/proportional_incidence_scaled_{ximm_virus}.csv",
            index_col=0,
            parse_dates=True,
        )
        smoothed_incidence = smoothed_incidence.reindex(FULL_PERIOD)
        if not np.isfinite(smoothed_incidence.to_numpy()).all():
            raise ValueError(
                f"Cross-immunity incidence for {ximm_virus} must be finite for every simulation day."
            )
        ximm = x[n]
        VAX_RATE = VAX_RATE + smoothed_incidence.to_numpy() * ximm * coupling_scale
        n += 1

    # if relative contact is 1-dimensional, copy it across all age groups
    if RELATIVE_CONTACT.ndim == 1:
        if "months" in option1:
            RELATIVE_CONTACT = jnp.sqrt(
                jnp.tile(RELATIVE_CONTACT.reshape(-1, 1), (1, true_NAG))
            )
        else:
            RELATIVE_CONTACT = jnp.sqrt(
                jnp.tile(RELATIVE_CONTACT.reshape(-1, 1), (1, NAG))
            )

    if I_REL.ndim == 1:
        I_REL = jnp.tile(
            I_REL.reshape(-1, 1), (1, true_NAG if "months" in option1 else NAG)
        )

    if "daycare" in option2:
        parent_labor = [
            60.98262489901673,
            61.5063564713625,
            60.84281207451028,
            60.768041939091475,
            60.5037381418266,
            61.10016011287247,
            61.148622423778086,
            62.99393722242363,
            63.99372275576328,
            63.5827420015764,
            64.12485171621293,
            64.66696143084945,
            66.22302672280338,
            67.85271452382989,
            68.58049720957207,
        ]
        parent_labor = jnp.asarray(parent_labor) / 100
        relative_parent_labor = parent_labor - 0.64124852  # scale by 2020 value
        # times are epoch then first of each year from 2010 to 2024
        parent_labor_times = jnp.array(
            [
                date_to_t(pd.to_datetime(d))
                for d in [f"{y}-01-01" for y in range(2010, 2025)]
            ]
        )
        # interpolate relative_parent_labor to FULL_POINTS
        relative_parent_labor_interp = jnp.interp(
            FULL_POINTS, parent_labor_times, relative_parent_labor
        )
        # scale all contact between the first four age groups by relative_parent_labor_interp
        # x[n] is the proportion of all contacts between these age groups that occur in daycare
        # if daycare is followed by p, then a number, set the value of DAYCARE to be that number divided by 10
        match = re.search(r"daycarep(\d+)", option2)
        if match:
            DAYCARE = int(match.group(1)) / 10
        else:
            DAYCARE = x[n]
            n += 1
        RELATIVE_CONTACT = RELATIVE_CONTACT.at[:, 1:4].set(
            RELATIVE_CONTACT[:, 1:4]
            * (1 + DAYCARE * relative_parent_labor_interp.reshape(-1, 1))
        )

    params = ModelParameters(
        full_points=FULL_POINTS,
        aging_rate=AGING_RATE,
        birth_rate=BIRTH_RATE,
        contact_matrix=CONTACT_MATRIX,
        beta=BETA,
        wane=WANE,
        s_rel=S_REL,
        i_rel=I_REL,
        p_obs=P_OBS,
        obs_age=true_OBS_AGE,
        relative_contact=RELATIVE_CONTACT,
        vax_rate=VAX_RATE,
        maternal_immunity=MATERNAL_IMMUNITY,
        rec_up=REC_UP,
        rec_same=REC_SAME,
        import_strength=IMPORT_STRENGTH,
        obs_multiplier=jnp.ones_like(FULL_POINTS),
    )

    if print_params:
        param_names = [
            "BETA",
            "WANE",
            "SEASONALITY",
            "OFFSET",
            "S_REL",
            "I_REL",
            "P_OBS",
            "OBS_AGE",
        ]
        if "daycare" in option2:
            param_names += ["DAYCARE"]
        if lockdown != "Taube":
            param_names += ["FF"]
            if "ODip" in lockdown:
                param_names += ["FO"]
            if "Mobility" not in lockdown:
                param_names += ["TT"]
            if "Exponential" in lockdown or "Sigmoid" in lockdown:
                param_names += ["RR"]
        for i in range(len(param_names)):
            if param_names[i] == "TT" and "Mobility" not in lockdown:
                print(
                    "TT: "
                    + [
                        t_to_date(t).strftime("%Y-%m-%d") for t in eval(param_names[i])
                    ].__str__()
                )
            else:
                print(param_names[i] + ": " + eval(param_names[i]).__str__())
        if "mimm" in option1 or "maxmimm" in option1:
            print("MATERNAL_IMMUNITY: " + MIMM.__str__())

    if "ODip" in lockdown:
        contact_multiplier = ODIP_CONTACT
    else:
        contact_multiplier = 1

    if return_contact:
        if "Exponential" in lockdown:
            return params, contact_multiplier * EXPONENTIAL_CONTACT
        if "Sigmoid" in lockdown:
            return params, SIGMOID_CONTACT * contact_multiplier
        elif "Mobility" in lockdown or "Taube" in lockdown:
            return params, MOBILITY_CONTACT * contact_multiplier
        else:
            return params, PIECEWISE_CONTACT * contact_multiplier
    else:
        return params


def parameters_names_bounds(pathogen, lockdown=None, option1=None, option2=None, NAG=7):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        if pathogen.fixed_age_index is not None and pathogen.fixed_age_index >= NAG:
            raise ValueError("fixed_age_index must be less than NAG")
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    bounds_dict = {"WANE2": [0, 1e-2]}
    if "seasp" not in option2:
        bounds_dict["SEASONALITY"] = [0, 1]
    if "phasep" not in option2:
        bounds_dict["OFFSET"] = [0, 1]
    if "fixbetap" not in option2:
        if "betaboundp" not in option2:
            bounds_dict["BETA"] = [0, 1]
        else:
            match = re.search(r"betaboundp(\d+)", option2)
            upper_bound = int(match.group(1)) / (10 ** len(match.group(1)))
            bounds_dict["BETA"] = [0, upper_bound]
    if "wane" in option1:
        bounds_dict["WANE1"] = [0, 1e-2]
    if option1 == "nb":
        bounds_dict["OVERDISPERSION"] = [-5, 10]
    elif ("mimm" in option1) & ("maxmimm" not in option1):
        bounds_dict["MATERNAL_IMMUNITY"] = [0, 1]
    if "SIRS" not in option1:
        if (
            ("Influenza" in pathogen)
            and ("free" not in pathogen)
            and ("nr" not in option2)
        ):
            bounds_dict["EXTRA_IMMUNITY"] = [0, 1]
            bounds_dict["FIRST_IMMUNITY"] = [0.1, 1]
            bounds_dict["FIRST_DIS_INF_FACTOR"] = [0, 1]
        elif (
            ("RSV" in pathogen)
            or (("Metapneumovirus" in pathogen) and ("rsvdrel" in option2))
        ) and ("nr" not in option2):
            bounds_dict["S_REL1"] = bounds_dict["S_REL2"] = [
                0.1 * ("unimmlim" not in option1),
                1,
            ]
        else:
            bounds_dict["S_REL1"] = bounds_dict["S_REL2"] = bounds_dict[
                "D_REL1"
            ] = bounds_dict["D_REL2"] = [0.1 * ("unimmlim" not in option1), 1]
    if "kirel" in option1:
        bounds_dict["K_CLASS"] = bounds_dict["K_AGE"] = [0, 1]
    elif "fullirel" in option1:
        bounds_dict["I_REL_CLASS1"] = bounds_dict["I_REL_CLASS2"] = [0.1, 1]
        for i in range(1, NAG):
            bounds_dict[f"I_REL_AGE{i}"] = [0, 1]
    elif "irel" in option1:
        bounds_dict["I_REL1"] = bounds_dict["I_REL2"] = [0.1, 1]
    if "dynamic" not in option1 and "pp" not in option2:
        if "months" in option1:
            NAG = 7 + ("split" in option1)
            true_NAG = 65
        if "flexage" in option2:
            if option2 == "flexage":
                upper_bound = 0.005
            else:
                # Extract decimal value from option2 (e.g., "flexagep01" -> 0.01, "flexagep5" -> 0.5)
                match = re.search(r"flexagep(\d+)", option2)
                if match:
                    upper_bound = int(match.group(1)) / (10 ** len(match.group(1)))
                else:
                    upper_bound = 0.01
            for i in range(1, NAG + 1):
                bounds_dict[f"AGE_OBS_{i}"] = [0, upper_bound]
        elif "maxagep" in option2:
            if "fixage" in option2:
                match = re.search(r"fixage(\d+)", option2)
                fixed_age_index = int(match.group(1))
            elif ("RSV" in pathogen) and not ("old" in option2):
                fixed_age_index = 0
            else:
                fixed_age_index = NAG - 1
            for i in range(NAG):
                if i != fixed_age_index:
                    bounds_dict[f"AGE_OBS_{i + 1}"] = [0, 1]
    if "pp" in option2:
        if option2 == "ppflexage":
            lower_bound = 0.05
        else:
            # Extract decimal value from option2 (e.g., "flexagep01" -> 0.01, "flexagep5" -> 0.5)
            match = re.search(r"ppflexagep(\d+)", option2)
            if match:
                lower_bound = int(match.group(1)) / (10 ** len(match.group(1)))
            else:
                lower_bound = 0.05
        for i in range(1, NAG + 1):
            bounds_dict[f"AGE_OBS_{i}"] = [lower_bound, 1]
    if "pathogen" not in option1:
        if lockdown == "Mobility":
            bounds_dict["F1"] = bounds_dict["F2"] = [0, 2]
        elif lockdown == "Mobility2":
            bounds_dict["F1"] = bounds_dict["F2"] = bounds_dict["F3"] = [0, 2]
        elif ("Exponential" in lockdown) and ("ByAge" not in lockdown):
            if "Max" in lockdown:
                if "Maxp" in lockdown:
                    match = re.search(r"Maxp(\d+)", lockdown)
                    upper_bound = int(match.group(1)) / (10 ** len(match.group(1)))
                else:
                    upper_bound = 0.7
                bounds_dict["F1"] = [0, upper_bound]
            else:
                bounds_dict["F1"] = [0, 1]
            bounds_dict["R1"] = [0.002, 0.01]
        elif "ExponentialByAge" in lockdown:
            bounds_dict["F1"] = [0, 1]
            bounds_dict["R1"] = bounds_dict["R2"] = [0.001, 0.01]
        elif lockdown == "Exponential2":
            bounds_dict["F1"] = bounds_dict["F2"] = [0, 1]
            bounds_dict["DT1"] = [0, 2]
            bounds_dict["R1"] = bounds_dict["R2"] = [0.002, 0.05]
        elif lockdown == "Sigmoid":
            bounds_dict["F1"] = [0, 1]
            bounds_dict["DT1"] = [0, 3]
            bounds_dict["R1"] = [0.002, 0.01]
        elif lockdown == "RSV0415":
            bounds_dict["F1"] = bounds_dict["F2"] = bounds_dict["F3"] = bounds_dict[
                "F4"
            ] = [0, 1]
        elif (lockdown != "Taube") and (lockdown.split("ODip", 1)[0] != "Default"):
            bounds_dict["DT1"] = bounds_dict["DT2"] = bounds_dict["DT3"] = bounds_dict[
                "F1"
            ] = bounds_dict["F2"] = bounds_dict["F3"] = bounds_dict["F4"] = [0, 1]
        if "ODipTune" in lockdown:
            bounds_dict["FO"] = [0, 1]
    if "ximm" in option1:
        bounds_dict["XIMM"] = [0, 0.05]
    if ("daycare" in option2) and ("daycarep" not in option2):
        bounds_dict["DAYCARE"] = [0, 1]
    if "bb" in option1:
        bounds_dict["RHO"] = [0, 0.5]
    # reorder bounds_dict to match order in x
    bounds_dict = {
        key: bounds_dict[key]
        for key in [
            "BETA",
            "SEASONALITY",
            "OFFSET",
            "WANE1",
            "WANE2",
            "IMPORT_RATE",
            "EXTRA_IMMUNITY",
            "FIRST_IMMUNITY",
            "FIRST_DIS_INF_FACTOR",
            "S_REL1",
            "S_REL2",
            "D_REL1",
            "D_REL2",
            "K_CLASS",
            "K_AGE",
            "I_REL_CLASS1",
            "I_REL_CLASS2",
            "I_REL_AGE1",
            "I_REL_AGE2",
            "I_REL_AGE3",
            "I_REL_AGE4",
            "I_REL_AGE5",
            "I_REL_AGE6",
            "I_REL_AGE7",
            "I_REL_AGE8",
            "I_REL_AGE9",
            "I_REL1",
            "I_REL2",
            "P_OBS",
            "MATERNAL_IMMUNITY",
            "F1",
            "F2",
            "F3",
            "F4",
            "DT1",
            "DT2",
            "DT3",
            "R1",
            "R2",
            "FO",
            "OVERDISPERSION",
            "AGE_OBS_YOUNG",
            "AGE_OBS_OLD",
            "AGE_OBS_YOUNG_OLD",
            "AGE_OBS_MATERNAL",
            "AGE_OBS_1",
            "AGE_OBS_2",
            "AGE_OBS_3",
            "AGE_OBS_4",
            "AGE_OBS_5",
            "AGE_OBS_6",
            "AGE_OBS_7",
            "AGE_OBS_8",
            "AGE_OBS_9",
            "XIMM",
            "DAYCARE",
            "RHO",
        ]
        if key in bounds_dict
    }
    bounds = jnp.array(list(bounds_dict.values()))
    param_names = list(bounds_dict.keys())

    return param_names, bounds


def parameters_from_DE(
    pathogen,
    lockdown=None,
    option1=None,
    option2=None,
    seed=None,
    lockdown_x=None,
    import_multiplier=1e-9,
    NAG=7,
    dedup=True,
    dpx=False,
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        dedup = pathogen.deduplicate
        dpx = pathogen.exclude_duplicates
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    if seed is None:
        raise ValueError("seed is required")
    base_path = "Data/Processed/results" + str(seed)[:6] + "/"
    filename_pattern = pathogen + lockdown + option1 + option2 + str(seed) + ".pickle"
    opt = None
    prefix = ""
    for test_prefix in [
        "DE_opt_",
        "evosax_DE_",
        "scipy_DE_",
        "evosax_DiffusionEvolution_",
    ]:
        filepath = base_path + test_prefix + filename_pattern
        try:
            with open(filepath, "rb") as f:
                opt = pickle.load(f)
            print(f"Loaded: {test_prefix}{filename_pattern}")
            prefix = test_prefix
            break
        except FileNotFoundError:
            continue

    if opt is None:
        if prefix != "":
            print(f"File not found with prefix: {prefix}")
        else:
            print(
                "File not found with any of the prefixes (DE_opt_, evosax_DE_, scipy_DE_, evosax_DiffusionEvolution_)"
            )
        sys.exit()

    # Detect file type and extract results accordingly
    if prefix == "evosax_DE_":
        # evosax_DE format
        x = opt["final_population"][np.argmin(opt["final_fitness"])]
    else:
        # scipy.optimize.differential_evolution format
        if opt.success:
            print("Optimization converged")
        else:
            print("Optimization did not converge")
            print(opt.message)
            print(opt.x)
            sys.exit()
        x = opt.x

    if "split" in option1:
        from Parameters.census_population import AGING_RATE_split as AGING_RATE
    elif "sac" in option1:
        from Parameters.census_population import AGING_RATE_sac as AGING_RATE
    else:
        from Parameters.census_population import AGING_RATE
    REC_UP, REC_SAME, IMPORT_STRENGTH, p_time_to_obs, tests = pathogen_parameters(
        pathogen,
        import_multiplier=import_multiplier,
        NAG=NAG,
        dedup=dedup,
        dpx=dpx,
        sac=("sac" in option1),
        improved_covid_exclusion=("cvx" in option1),
    )
    CONTACT_MATRIX = jnp.asarray(
        pd.read_csv(
            "Data/Processed/contact_matrices/KP"
            + ["", "_split"]["split" in option1]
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

    end_date = "2025-05-01"
    EPOCH = pd.to_datetime("1970-01-01")
    END = pd.to_datetime(end_date)
    FULL_PERIOD = pd.date_range(start=EPOCH, end=END, freq="D")
    FULL_POINTS = np.array(date_to_t(FULL_PERIOD))

    param_names, bounds = parameters_names_bounds(
        pathogen, lockdown, option1, option2, NAG=NAG
    )

    if lockdown_x is not None:
        for i, name in enumerate(param_names):
            if name in lockdown_x.keys():
                x[i] = lockdown_x[name]
        bounds = jnp.array([[0, 1]] * NAG)
    params = x_to_params(
        x,
        pathogen,
        lockdown,
        option1,
        option2,
        NAG=NAG,
        fixed_params=(
            FULL_POINTS,
            AGING_RATE,
            BIRTH_RATE,
            CONTACT_MATRIX,
            REC_UP,
            REC_SAME,
            IMPORT_STRENGTH,
        ),
        import_multiplier=import_multiplier,
    )

    return params, param_names, bounds, tests, p_time_to_obs


def load_optimization_results(
    prefix, pathogen, seed, lockdown=None, option1=None, option2=None
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    if re.search(r"\d{6}", lockdown):
        lockdown_search = "FlexStepwise"
    else:
        lockdown_search = lockdown

    base_path = "Data/Processed/results" + str(seed)[:6] + "/"
    filename_pattern = (
        "_" + pathogen + lockdown_search + option1 + option2 + str(seed) + ".pickle"
    )

    prefix = prefix.removesuffix("_")

    # Try both DE_opt and evosax_DE prefixes
    opt = None
    if prefix == "":
        for test_prefix in [
            "emcee_median",
            "emcee",
            "DE_opt",
            "evosax_DE",
            "scipy_DE",
            "evosax_DiffusionEvolution",
            "jaxopt_polish",
        ]:
            filepath = base_path + test_prefix + filename_pattern
            try:
                with open(filepath, "rb") as f:
                    opt = pickle.load(f)
                print(f"Loaded: {test_prefix}{filename_pattern}")
                prefix = test_prefix
                break
            except FileNotFoundError:
                continue
    else:
        if "skip_resampling" in prefix:
            prefix = "evosax_DE"
        filepath = base_path + prefix + filename_pattern
        try:
            with open(filepath, "rb") as f:
                opt = pickle.load(f)
            print(f"Loaded: {prefix}{filename_pattern}")
        except FileNotFoundError:
            print(f"File not found: {prefix}{filename_pattern}")

    if opt is None:
        print(base_path + filename_pattern)
        print(
            "File not found with any of the tested prefixes (DE_opt_, scipy_DE_, evosax_DE_, evosax_DiffusionEvolution_)"
        )
        sys.exit()

    # Detect file type and extract results accordingly
    if ("evosax" in prefix) or ("emcee" in prefix):
        # evosax_DE format
        x = opt["final_population"][np.argmin(opt["final_fitness"])]
        neg_log_likelihood = np.min(opt["final_fitness"])
        if "evosax" in prefix:
            print(
                "std of final fitness: "
                + str(jnp.std(opt["final_fitness"]))
                + "mean of final fitness: "
                + str(jnp.mean(opt["final_fitness"]))
                + "ratio: "
                + str(
                    jnp.std(opt["final_fitness"])
                    / jnp.abs(jnp.mean(opt["final_fitness"]))
                )
            )
            if jnp.std(opt["final_fitness"]) <= 0.01 * jnp.abs(
                jnp.mean(opt["final_fitness"])
            ):
                print("evosax converged according to scipy criteria")
            else:
                print("evosax did not converge according to scipy criteria")
    elif "jaxopt_polish" in prefix:
        x = opt["final_x"]
        neg_log_likelihood = None
    # scipy.optimize.differential_evolution format
    elif ("scipy_DE" in prefix) or ("DE_opt" in prefix):
        if opt.success:
            print("Optimization converged")
        else:
            print("Optimization did not converge")
            print(opt.message)
            print(opt.x)
            sys.exit()
        x = opt.x
        neg_log_likelihood = opt.fun
    return prefix, x, neg_log_likelihood


import glob


def load_mcmc_chain(
    pathogen,
    seed,
    lockdown=None,
    option1=None,
    option2=None,
    prefix="",
    prune=0,
    just_chain=False,
    betat=False,
    lhs=False,
    n_walkers=None,
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    base_name = f"{pathogen}_{lockdown}_{option1}_{option2}_{seed}"
    p_mid = prefix if prefix else "*"
    betat_suffix = "_betat" if betat else ""
    bb_suffix = "_rhoscale" if ("bb" in option1) else ""
    lhs_suffix = "_lhs" if lhs else ""
    legacy_suffix = betat_suffix + bb_suffix + lhs_suffix
    if "mty" in option1:
        suffixes = [
            betat_suffix + lhs_suffix + "_mtyscale" + ("" if lhs else bb_suffix),
            legacy_suffix,
        ]
    else:
        suffixes = [legacy_suffix]
    suffixes = [suffix + "_evosax" for suffix in suffixes] + suffixes
    patterns = [
        pattern
        for suffix in suffixes
        for pattern in (
            f"Outputs/mcmc_samples_DESnooker_{p_mid}{base_name}{suffix}_refined.csv",
            f"Outputs/mcmc_samples_DESnooker_{p_mid}{base_name}{suffix}_refined_nonadaptive.csv",
            f"Outputs/mcmc_samples_DE*ove_{p_mid}{base_name}{suffix}_refined.csv",
        )
    ]
    # Output labels now describe only the ramps and initialization modes that
    # actually ran.  Keep exact legacy matches first, then cover renamed
    # variants (and their no-ramp form) without assuming every option bit adds
    # a suffix.
    patterns.extend(
        [
            f"Outputs/mcmc_samples_DESnooker_{p_mid}{base_name}*_refined.csv",
            f"Outputs/mcmc_samples_DESnooker_{p_mid}{base_name}*_refined_nonadaptive.csv",
        ]
    )
    filepath_chain = next((m for p in patterns for m in glob.glob(p)), None)
    if not filepath_chain:
        print(f"Results file not found for {base_name}")
        print(patterns)
        return None
    filepath_logprob = filepath_chain.replace("mcmc_samples_", "mcmc_log_prob_")

    if n_walkers is None:
        n_walkers = 32 if "DESnooker" in filepath_chain else 64
    start_idx = prune * n_walkers

    try:
        chain = np.genfromtxt(filepath_chain, delimiter=",")[start_idx:]
    except OSError:
        print(f"Error reading chain file: {filepath_chain}")
        return None

    if betat:
        chain[:, 0] = 1.0 / (1.0 - chain[:, 0])

    if just_chain:
        return chain

    try:
        logprobs = np.genfromtxt(filepath_logprob, delimiter=",").flatten()[start_idx:]
    except OSError:
        print(f"MCMC log probability file not found: {filepath_logprob}")
        return None

    return prefix, chain, logprobs


def load_random_mcmc_result(
    pathogen,
    seed,
    lockdown=None,
    option1=None,
    option2=None,
    prefix="",
    prune=0,
    n_walkers=64,
):
    _, chain, logprobs = load_mcmc_chain(
        pathogen,
        seed,
        lockdown,
        option1,
        option2,
        prefix=prefix,
        prune=prune,
        n_walkers=n_walkers,
    )
    random_idx = np.random.choice(chain.shape[0])
    x = chain[random_idx]
    neg_log_likelihood = -logprobs[random_idx]
    return prefix, x, neg_log_likelihood


# unified x from DE, i.e. x is same length regardless of model options. assume option2=flexage, lockdown=FlexStepwise
def consistent_x_from_DE(
    pathogen,
    lockdown=None,
    option1=None,
    option2=None,
    seed=None,
    prefix="",
    NAG=7,
    x_DE=None,
):
    if isinstance(pathogen, ControlParameters):
        if any(value is not None for value in (lockdown, option1, option2)):
            raise ValueError(
                "Do not combine ControlParameters with legacy option strings"
            )
        pathogen, lockdown, option1, option2 = pathogen.legacy_options()
    if seed is None:
        raise ValueError("seed is required")
    if x_DE is None:
        _, x_DE, _ = load_optimization_results(
            prefix, pathogen, seed, lockdown, option1, option2
        )
    REC_UP, _, _, _ = pathogen_parameters(
        pathogen,
        import_multiplier=1e-9,
        skip_incidence=True,
        dedup=("dedup" in option1),
        dpx=("dpx" in option1),
        NAG=NAG,
    )
    x_consistent = jnp.zeros(
        12
        + 2
        * (
            lockdown == "Exponential"
            or "ExponentialODip" in lockdown
            or "ExponentialInOutODip" in lockdown
        )
        + 3 * (lockdown == "Sigmoid" or lockdown == "ExponentialByAge")
        + 4 * (lockdown == "RSV0415" or lockdown.split("ODip", 1)[0] == "FlexStepwise")
        + NAG
    )
    x_consistent = x_consistent.at[0:2].set([REC_UP[0], REC_UP[1]])  # REC
    x_consistent = x_consistent.at[2:5].set(x_DE[0:3])  # BETA, SEASONALITY, OFFSET
    n = 3
    obs_age_start = 12
    if "wane" in option1:
        x_consistent = x_consistent.at[5:7].set(x_DE[3:5])  # WANE1, WANE2
        n += 2
    else:
        x_consistent = x_consistent.at[6].set(x_DE[3])  # WANE2
        n += 1
    if ("Influenza" in pathogen) and ("free" not in pathogen) and ("nr" not in option2):
        srel, pobsrel = constrained_immunity(x_DE[n], x_DE[n + 1], x_DE[n + 2])
        S_REL1 = srel[1]
        S_REL2 = srel[2] / srel[1]
        D_REL1 = pobsrel[1]
        D_REL2 = pobsrel[2] / pobsrel[1]
        x_consistent = x_consistent.at[7:11].set(
            jnp.array([S_REL1, S_REL2, D_REL1, D_REL2])
        )
        n += 3
    elif ("RSV" in pathogen) and ("nr" not in option2):
        x_consistent = x_consistent.at[7:9].set(x_DE[n : n + 2])  # S_REL1, S_REL2
        x_consistent = x_consistent.at[9:11].set(
            jnp.array([0.46, 0.31 / 0.46])
        )  # D_REL1, D_REL2
        n += 2
    else:
        x_consistent = x_consistent.at[7:11].set(
            x_DE[n : n + 4]
        )  # S_REL1, S_REL2, D_REL1, D_REL2
        n += 4
    if "maxmimm" in option1:
        x_consistent = x_consistent.at[11].set(1)  # maternal immunity
    elif "mimm" in option1:
        x_consistent = x_consistent.at[11].set(x_DE[n])  # maternal immunity
        n += 1
    if lockdown == "Exponential":
        x_consistent = x_consistent.at[12:14].set(x_DE[n : n + 2])  # F1, R1
        n += 2
        obs_age_start = 14
    elif lockdown == "ExponentialFixed":
        x_consistent = x_consistent.at[12:14].set([0.2, 0.005])  # F1, R1
        obs_age_start = 12
    elif "ExponentialByAge" in lockdown:
        x_consistent = x_consistent.at[12:15].set(x_DE[n : n + 3])  # F1, R1, R2
        n += 3
        obs_age_start = 15
    elif "Exponential" in lockdown:
        x_consistent = x_consistent.at[12:14].set(x_DE[n : n + 2])  # F1, R1
        n += 2
        obs_age_start = 14
    elif lockdown == "Sigmoid":
        x_consistent = x_consistent.at[12:15].set(x_DE[n : n + 3])  # F1, DT1, R1
        n += 3
        obs_age_start = 15
    elif lockdown == "RSV0415":
        x_consistent = x_consistent.at[12:16].set(x_DE[n : n + 4])  # F1, F2, F3, F4
        n += 4
        obs_age_start = 16
    elif (
        lockdown.split("ODip", 1)[0] == "FlexStepwise"
    ):  # this should only happen for the RSV fit
        x_consistent = x_consistent.at[12:16].set(
            [0.7761238, 0.9229197, 0.796961, 0.9991904]
        )
        n += 4
        obs_age_start = 16
    if "maxagep" in option2:
        match = re.search(r"maxagep(\d+)", option2)
        digits = match.group(1)
        obs_age_max = 1.0 if digits == "1000" else int(digits) / (10 ** len(digits))
        OBS_AGE = jnp.zeros(NAG)
        if "fixage" in option2:
            match = re.search(r"fixage(\d+)", option2)
            fixed_age_index = int(match.group(1))
            OBS_AGE = OBS_AGE.at[:fixed_age_index].set(
                obs_age_max * x_DE[n : n + fixed_age_index]
            )
            OBS_AGE = OBS_AGE.at[fixed_age_index].set(obs_age_max)
            OBS_AGE = OBS_AGE.at[fixed_age_index + 1 :].set(
                obs_age_max * x_DE[n + fixed_age_index : n + NAG - 1]
            )
        elif ("RSV" in pathogen) and not ("old" in option2):
            OBS_AGE = OBS_AGE.at[0].set(obs_age_max)
            OBS_AGE = OBS_AGE.at[1:].set(obs_age_max * x_DE[n : n + NAG - 1])
        else:
            OBS_AGE = OBS_AGE.at[:-1].set(obs_age_max * x_DE[n : n + NAG - 1])
            OBS_AGE = OBS_AGE.at[-1].set(obs_age_max)
    else:
        OBS_AGE = x_DE[n : n + NAG]
    x_consistent = x_consistent.at[obs_age_start : obs_age_start + NAG].set(
        OBS_AGE
    )  # AGE_OBS_1 to AGE_OBS_7
    return x_consistent


def get_first_infection_bounds(pathogen):
    if "Influenza" in pathogen:
        return [0, 1]
    elif "Adenovirus" in pathogen:
        return [0.7, 0.9]
    else:
        return [0.8, 1]


def get_attack_rate_bounds(pathogen):
    if "Influenza" in pathogen:
        return [0.05, 0.2]
    else:
        return [0, 0.5]


####### Generating interesting quantities from ODE results #######
def calculate_R0_from_params(params, census_age_pop):
    AGING_RATE, CONTACT_MATRIX, BETA, REC_UP = (
        params.aging_rate,
        params.contact_matrix,
        params.beta,
        params.rec_up,
    )
    V = np.diag(REC_UP[0] + AGING_RATE) - np.diag(AGING_RATE[:-1], k=-1)
    F = BETA * CONTACT_MATRIX * census_age_pop[:, None] / census_age_pop[None, :]
    R0 = jnp.max(jnp.linalg.eigvals(F @ jnp.linalg.inv(V)))
    return R0.real


def calculate_R0_from_values(beta, gamma, contact_matrix, census_age_pop, aging_rate):
    V = np.diag(gamma + aging_rate) - np.diag(aging_rate[:-1], k=-1)
    F = beta * contact_matrix * census_age_pop[:, None] / census_age_pop[None, :]
    R0 = jnp.max(jnp.linalg.eigvals(F @ jnp.linalg.inv(V)))
    return R0.real


def susceptibility(solution, params=None, S_REL=None, N_C=2, NAG=7, N_S=3):
    """
    Generate susceptibility by age group from ODE solutions
    """
    if S_REL is None:
        S_REL = params.s_rel
    shaped_solution = solution.ys.T[1:, :].reshape((2 * N_S + 1, NAG, -1))
    susceptible = shaped_solution[0 : 2 * N_S : 2, :, :]
    sus = np.sum(S_REL[:, None, None] * susceptible[:, :, :], axis=0).T
    return sus


def sum_age_to(expected_obs, max_month, AGE_GROUPS):
    results = []
    for i in range(len(AGE_GROUPS)):
        group = AGE_GROUPS[i]
        # Create a mask for columns in the age group range
        col_indices = jnp.arange(expected_obs.shape[1])
        mask = (col_indices >= group[0]) & (col_indices <= group[-1])
        # Use jnp.where to select columns instead of boolean indexing
        summed = jnp.sum(jnp.where(mask[None, :], expected_obs, 0), axis=1)
        result = jnp.where(
            group[-1] <= max_month, summed, expected_obs[:, i - 3 + max_month]
        )
        results.append(result)
    summed_obs = jnp.stack(results)
    return summed_obs.T


if __name__ == "__main__":
    extra_immunity = 0
    first_immunity = 0.1
    first_dis_inf_factor = 1
    S_REL, D_REL = constrained_immunity(
        extra_immunity, first_immunity, first_dis_inf_factor, MIN_EFF=0.6
    )
    print("S_REL: ", S_REL)
    print("D_REL: ", D_REL)
