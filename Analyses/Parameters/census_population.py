## Test population parameters
## Rough estimates of population size and age distribution

import jax.numpy as jnp
import numpy as np
import pandas as pd

## Population size and age distribution

# SC_COUNTY_POPS = {"Los Angeles":10081570,"Kern":887641,"Orange":3168044,"San Diego":3316073,"San Bernardino":2149031,"Riverside":2411439,"Ventura":847263}

POP_SIZE = 4024493 # KPSC insured population size in 2015

AGE_POP = jnp.asarray(pd.read_csv('Data/Processed/US_Census_population_by_age.csv', header=None).values) # US in 2022
MISTRY_AGE_POP = jnp.repeat(jnp.asarray(pd.read_csv('Data/Raw/United_States_subnational_California_age_distribution_85.csv', header=None).values)[:,1], 12)/12

def define_age_groups(boundaries):
    return [jnp.arange(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]

AGE_GROUPS = define_age_groups([0, 3, 12, 5*12, 8*12, 40*12, 65*12, 100*12])
AGE_GROUPS_MISTRY = define_age_groups([0, 3, 12, 5*12, 8*12, 40*12, 65*12, 85*12])
AGE_GROUPS_split = define_age_groups([0, 3, 12, 5*12, 8*12, 18*12, 40*12, 65*12, 100*12])
AGE_GROUPS_MISTRY_split = define_age_groups([0, 3, 12, 5*12, 8*12, 18*12, 40*12, 65*12, 85*12])
AGE_GROUPS_sac = define_age_groups([0, 3, 12, 5*12, 18*12, 40*12, 65*12, 100*12])
AGE_GROUPS_MISTRY_sac = define_age_groups([0, 3, 12, 5*12, 18*12, 40*12, 65*12, 85*12])
AGE_GROUPS_months = define_age_groups([i for i in range(5*12)] + [5*12, 8*12, 18*12, 40*12, 65*12, 100*12])
AGE_GROUPS_MISTRY_months = define_age_groups([i for i in range(5*12)] + [5*12, 8*12, 18*12, 40*12, 65*12, 85*12])

MEDIAN_AGE = [jnp.median(group) for group in AGE_GROUPS]
MEDIAN_AGE_split = [jnp.median(group) for group in AGE_GROUPS_split]
MEDIAN_AGE_sac = [jnp.median(group) for group in AGE_GROUPS_sac]
AGE_GROUP_NAMES = ['<3m','3-11m','1-4y','5-7y','8-39y','40-64y','>=65y']
AGE_GROUP_NAMES_split = ['<3m','3-11m','1-4y','5-7y','8-17y','18-39y','40-64y','>=65y']
AGE_GROUP_NAMES_sac = ['<3m','3-11m','1-4y','5-17y','18-39y','40-64y','>=65y']
AGE_GROUP_NAMES_months = [f'{i}m' for i in range(5*12)] + ['5-7y','8-17y','18-39y','40-64y','>=65y']

def calculate_age_proportions(age_pop, age_groups):
    return jnp.array([jnp.sum(age_pop[group]) for group in age_groups])/jnp.sum(age_pop)

AGE_PROPORTION = calculate_age_proportions(AGE_POP, AGE_GROUPS)
AGE_PROPORTION_split = calculate_age_proportions(AGE_POP, AGE_GROUPS_split)
AGE_PROPORTION_sac = calculate_age_proportions(AGE_POP, AGE_GROUPS_sac)
AGE_PROPORTION_months = calculate_age_proportions(AGE_POP, AGE_GROUPS_months)
MISTRY_AGE_PROPORTION = calculate_age_proportions(MISTRY_AGE_POP, AGE_GROUPS_MISTRY)
MISTRY_AGE_PROPORTION_split = calculate_age_proportions(MISTRY_AGE_POP, AGE_GROUPS_MISTRY_split)
MISTRY_AGE_PROPORTION_sac = calculate_age_proportions(MISTRY_AGE_POP, AGE_GROUPS_MISTRY_sac)
MISTRY_AGE_PROPORTION_months = calculate_age_proportions(MISTRY_AGE_POP, AGE_GROUPS_MISTRY_months)

CENSUS_AGE_POP = AGE_PROPORTION*POP_SIZE
CENSUS_AGE_POP_split = AGE_PROPORTION_split*POP_SIZE
CENSUS_AGE_POP_sac = AGE_PROPORTION_sac*POP_SIZE
CENSUS_AGE_POP_months = AGE_PROPORTION_months*POP_SIZE

MISTRY_AGE_POP = MISTRY_AGE_PROPORTION*POP_SIZE
MISTRY_AGE_POP_split = MISTRY_AGE_PROPORTION_split*POP_SIZE
MISTRY_AGE_POP_sac = MISTRY_AGE_PROPORTION_sac*POP_SIZE
MISTRY_AGE_POP_months = MISTRY_AGE_PROPORTION_months*POP_SIZE

# Oldest aging rate informed by US life expectancy at birth.
# This leads to a more stable age distribution and population size compared to life expectancy at 65.
def calculate_aging_rate(age_groups, oldest_span):
    rates = [len(group)/12*365 for group in age_groups]
    rates[-1] = oldest_span*365
    return 1/jnp.array(rates)

AGING_RATE = calculate_aging_rate(AGE_GROUPS, 12.43)
AGING_RATE_split = calculate_aging_rate(AGE_GROUPS_split, 12.43)
AGING_RATE_sac = calculate_aging_rate(AGE_GROUPS_sac, 12.43)
AGING_RATE_months = calculate_aging_rate(AGE_GROUPS_months, 12.43)