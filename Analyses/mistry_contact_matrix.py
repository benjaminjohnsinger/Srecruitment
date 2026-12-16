"""Generate KPSC school-age contact matrices from country-level Mistry data.

Run from the repository root with ``python Analyses/mistry_contact_matrix.py``.
The output country names are taken directly from the input file names.
"""

from pathlib import Path

import numpy as np


RAW_DIR = Path("Data/Raw/Mistry_contact_matrices")
OUTPUT_DIR = Path("Data/Processed/contact_matrices")
MATRIX_SUFFIX = "_country_level_M_overall_contact_matrix_85.csv"
POPULATION_SUFFIX = "_country_level_age_distribution_85.csv"


def mistry_age_weights(population, kp_age_groups):
    """Return participant and contact age mappings for 85 Mistry age groups."""
    population = np.asarray(population)
    if population.shape != (85,) or not np.all(np.isfinite(population)):
        raise ValueError("Mistry population must contain 85 finite age counts")
    if np.any(population <= 0):
        raise ValueError("Mistry population age counts must be positive")

    monthly_population = np.append(population.repeat(12) / 12, np.zeros(15 * 12))
    monthly_population /= monthly_population.sum()
    overlap = np.zeros((len(kp_age_groups), 85))
    for index, group in enumerate(kp_age_groups):
        months = np.asarray(group, dtype=int)
        overlap[index] = np.bincount(
            np.minimum(months // 12, 84), weights=monthly_population[months], minlength=85
        )

    if np.any(overlap.sum(axis=1) == 0) or np.any(overlap.sum(axis=0) == 0):
        raise ValueError("Age groups must each contain a positive population")
    age_map = overlap / overlap.sum(axis=0)
    age_inc = overlap / overlap.sum(axis=1)[:, np.newaxis]
    return age_inc, age_map


def generate_country_matrices(raw_dir, output_dir, kp_age_groups):
    """Write the all-contact matrix for each country with matching inputs."""
    matrices = {
        path.name.removesuffix(MATRIX_SUFFIX): path
        for path in raw_dir.glob(f"*{MATRIX_SUFFIX}")
    }
    populations = {
        path.name.removesuffix(POPULATION_SUFFIX): path
        for path in (raw_dir / "age_distributions").glob(f"*{POPULATION_SUFFIX}")
    }
    if not matrices or matrices.keys() != populations.keys():
        raise ValueError(
            "Country inputs do not match: "
            f"missing matrices={sorted(populations.keys() - matrices.keys())}, "
            f"missing populations={sorted(matrices.keys() - populations.keys())}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for country in sorted(matrices):
        matrix = np.loadtxt(matrices[country], delimiter=",")
        population = np.loadtxt(populations[country], delimiter=",")
        if matrix.shape != (85, 85) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"Invalid contact matrix: {matrices[country]}")
        if population.shape != (85, 2) or not np.array_equal(
            population[:, 0], np.arange(85)
        ):
            raise ValueError(f"Invalid age distribution: {populations[country]}")
        age_inc, age_map = mistry_age_weights(population[:, 1], kp_age_groups)
        result = age_inc @ matrix @ age_map.T
        np.savetxt(
            output_dir / f"KP_sac_contact_all_Mistry_{country}.csv",
            result,
            delimiter=",",
        )
    return len(matrices)


if __name__ == "__main__":
    from Parameters.census_population import AGE_GROUPS_sac

    count = generate_country_matrices(RAW_DIR, OUTPUT_DIR, AGE_GROUPS_sac)
    print(f"Generated contact matrices for {count} countries in {OUTPUT_DIR}")
