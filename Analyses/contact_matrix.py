# import jax.numpy as jnp
import numpy as np

## Load data
# Load synthetic contact matrices from Prem et al. 2021
PREM_HOME = np.genfromtxt(
    "Data/Processed/contact_matrices/Prem_contact_USA_home.csv", delimiter=","
)
PREM_WORK = np.genfromtxt(
    "Data/Processed/contact_matrices/Prem_contact_USA_work.csv", delimiter=","
)
PREM_SCHOOL = np.genfromtxt(
    "Data/Processed/contact_matrices/Prem_contact_USA_school.csv", delimiter=","
)
PREM_OTHERS = np.genfromtxt(
    "Data/Processed/contact_matrices/Prem_contact_USA_others.csv", delimiter=","
)
PREM_ALL = np.genfromtxt(
    "Data/Processed/contact_matrices/Prem_contact_USA_all.csv", delimiter=","
)
# Load population by each age in months from 0 to 1199
AGE_POP = np.genfromtxt("Data/Processed/US_Census_population_by_age.csv", delimiter=",")
AGE_POP_norm = AGE_POP / np.sum(AGE_POP)

# Mistry data for California
MISTRY_HOME = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_F_household_setting_85.csv",
    delimiter=",",
)
MISTRY_WORK = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_F_work_setting_85.csv",
    delimiter=",",
)
MISTRY_SCHOOL = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_F_school_setting_85.csv",
    delimiter=",",
)
MISTRY_OTHERS = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_F_community_setting_85.csv",
    delimiter=",",
)
MISTRY_ALL = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_M_overall_contact_matrix_85.csv",
    delimiter=",",
)
MISTRY_POP_raw = np.genfromtxt(
    "Data/Raw/United_States_subnational_California_age_distribution_85.csv",
    delimiter=",",
)
MISTRY_POP_yearly = MISTRY_POP_raw[:, 1]
MISTRY_POP_monthly = MISTRY_POP_yearly.repeat(12) / 12
# append zeros to get from age 85 to 100
MISTRY_POP_monthly = np.append(MISTRY_POP_monthly, np.zeros((100 - 85) * 12))
MISTRY_POP_norm = MISTRY_POP_monthly / np.sum(MISTRY_POP_monthly)

## Define matrix to map between age groups
# Define age groups
PREM_AGE_GROUPS = [range(i * 5 * 12, (i + 1) * 5 * 12) for i in range(15)]
PREM_AGE_GROUPS.append(range(75 * 12, 100 * 12))
# KP_AGE_GROUPS = [np.arange(0,3),np.arange(3,12),np.arange(12,5*12),np.arange(5*12,8*12),np.arange(8*12,40*12),np.arange(40*12,65*12),np.arange(65*12,100*12)]
from Parameters.census_population import AGE_GROUPS_sac as KP_AGE_GROUPS

MISTRY_AGE_GROUPS = [range(i * 12, (i + 1) * 12) for i in range(84)]
MISTRY_AGE_GROUPS.append(range(84 * 12, 100 * 12))

PITZER_AGE_GROUPS = [
    range(6),
    range(6, 12),
    range(12, 2 * 12),
    range(2 * 12, 3 * 12),
    range(3 * 12, 4 * 12),
    range(4 * 12, 5 * 12),
    range(5 * 12, 10 * 12),
    range(10 * 12, 15 * 12),
    range(15 * 12, 20 * 12),
    range(20 * 12, 25 * 12),
    range(25 * 12, 30 * 12),
    range(30 * 12, 35 * 12),
    range(35 * 12, 40 * 12),
    range(40 * 12, 45 * 12),
    range(45 * 12, 50 * 12),
    range(50 * 12, 55 * 12),
    range(55 * 12, 60 * 12),
    range(60 * 12, 65 * 12),
    range(65 * 12, 70 * 12),
    range(70 * 12, 75 * 12),
    range(75 * 12, 80 * 12),
    range(80 * 12, 85 * 12),
    range(85 * 12, 90 * 12),
    range(90 * 12, 95 * 12),
    range(95 * 12, 120 * 12),
]
MIKE_AGE_GROUPS = [
    range(4 * 12),
    range(4 * 12, 6 * 12),
    range(6 * 12, 18 * 12),
    range(18 * 12, 120 * 12),
]

NAG = len(KP_AGE_GROUPS)
KP_AGE_POP = np.array([np.sum(AGE_POP[group]) for group in KP_AGE_GROUPS])
KP_AGE_POP = KP_AGE_POP / np.sum(KP_AGE_POP)
# NAG = len(MIKE_AGE_GROUPS)

# Create matrix of population overlap between age groups
RAW_OVERLAP = np.zeros((NAG, len(MISTRY_AGE_GROUPS)))
for age in range(1200):
    RAW_OVERLAP[
        np.where([age in group for group in KP_AGE_GROUPS])[0][0],
        np.where([age in group for group in MISTRY_AGE_GROUPS])[0][0],
    ] += MISTRY_POP_norm[age]
# Columns sum to 1
AGE_MAP = RAW_OVERLAP / np.sum(RAW_OVERLAP, axis=0)
# Rows sum to 1
AGE_INC = RAW_OVERLAP / np.sum(RAW_OVERLAP, axis=1)[:, np.newaxis]

## Transform contact matrices to KP age groups
KP_HOME = np.dot(np.dot(AGE_INC, MISTRY_HOME), AGE_MAP.T)
KP_WORK = np.dot(np.dot(AGE_INC, MISTRY_WORK), AGE_MAP.T)
KP_OTHERS = np.dot(np.dot(AGE_INC, MISTRY_OTHERS), AGE_MAP.T)
KP_ALL = np.dot(np.dot(AGE_INC, MISTRY_ALL), AGE_MAP.T)
KP_SCHOOL = np.dot(np.dot(AGE_INC, MISTRY_SCHOOL), AGE_MAP.T)

# # For school contacts, the first PREM age group (<5y) should be mapped entirely
# # to the 1-4y KP age group (index 2), since infants (<3m, 3-11m) don't attend school/daycare.
# # Build a modified AGE_MAP for school contacts where the first PREM column's weight
# # is shifted entirely to the third KP age group (index 2).
# AGE_MAP_SCHOOL = AGE_MAP.copy()
# AGE_MAP_SCHOOL[:, 0] = 0.0
# AGE_MAP_SCHOOL[2, 0] = 1.0
# AGE_INC_SCHOOL = AGE_INC.copy()
# AGE_INC_SCHOOL[0, :] = 0.0
# AGE_INC_SCHOOL[1, :] = 0.0

# KP_SCHOOL = np.dot(np.dot(AGE_INC_SCHOOL,PREM_SCHOOL),AGE_MAP_SCHOOL.T)

# # print(KP_HOME + KP_WORK + KP_SCHOOL + KP_OTHERS - KP_ALL)

# # # Shift contacts between first two age groups to the third age group
# # print(KP_HOME)
# for i in range(2):
#     infant_contacts = KP_HOME[i,0] + KP_HOME[i,1]
#     KP_HOME[i,2] += infant_contacts
#     KP_HOME[i,0] = 0
#     KP_HOME[i,1] = 0
# # print(KP_HOME)

# KP_ALL = KP_HOME + KP_WORK + KP_SCHOOL + KP_OTHERS

# # average number of contacts per person per day
# avg_contacts = np.sum(KP_ALL.T * KP_AGE_POP)
# print(f'Average number of contacts per person per day (Prem et al. 2021, USA, KPSC age groups): {avg_contacts:.2f}')

# ## Plot contact matrices
import matplotlib.pyplot as plt

# # Derive age group boundaries in years from KP_AGE_GROUPS
kp_boundaries = sorted(
    set([int(age) / 12 for group in KP_AGE_GROUPS for age in [group[0], group[-1] + 1]])
)
# print(kp_boundaries)
# # Define age group boundaries in years for PREM
# prem_boundaries = [i * 5 for i in range(17)]  # 0, 5, 10, ..., 75, 80
mistry_boundaries = sorted(
    set(
        [
            int(age) / 12
            for group in MISTRY_AGE_GROUPS
            for age in [group[0], group[-1] + 1]
        ]
    )
)

fig, ax = plt.subplots(1, 1, figsize=(4, 4))
im = ax.pcolormesh(
    kp_boundaries,
    kp_boundaries,
    KP_ALL,
    shading="auto",
    cmap="viridis",
    vmin=0,
    vmax=10,
)
ax.set_title("All contacts")
ax.set_aspect("equal")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Age (years)")
ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
fig.colorbar(im, ax=ax, label="Average contacts per person per day")
plt.tight_layout()
plt.savefig(
    "Figures/contact_matrix_KP_sac_all_Mistry.png", dpi=300, bbox_inches="tight"
)

fig, ax = plt.subplots(4, 2, figsize=(7, 9))

ax[0, 0].pcolormesh(mistry_boundaries, mistry_boundaries, MISTRY_HOME, shading="auto")
ax[0, 0].set_title("Mistry home")
ax[0, 0].set_aspect("equal")
ax[0, 1].pcolormesh(kp_boundaries, kp_boundaries, KP_HOME, shading="auto")
ax[0, 1].set_title("KP home")
ax[0, 1].set_aspect("equal")
ax[1, 0].pcolormesh(mistry_boundaries, mistry_boundaries, MISTRY_WORK, shading="auto")
ax[1, 0].set_title("Mistry work")
ax[1, 0].set_aspect("equal")
ax[1, 1].pcolormesh(kp_boundaries, kp_boundaries, KP_WORK, shading="auto")
ax[1, 1].set_title("KP work")
ax[1, 1].set_aspect("equal")
ax[2, 0].pcolormesh(mistry_boundaries, mistry_boundaries, MISTRY_SCHOOL, shading="auto")
ax[2, 0].set_title("Mistry school")
ax[2, 0].set_aspect("equal")
ax[2, 1].pcolormesh(kp_boundaries, kp_boundaries, KP_SCHOOL, shading="auto")
ax[2, 1].set_title("KP school")
ax[2, 1].set_aspect("equal")
ax[3, 0].pcolormesh(mistry_boundaries, mistry_boundaries, MISTRY_OTHERS, shading="auto")
ax[3, 0].set_title("Mistry others")
ax[3, 0].set_aspect("equal")
ax[3, 1].pcolormesh(kp_boundaries, kp_boundaries, KP_OTHERS, shading="auto")
ax[3, 1].set_title("KP others")
ax[3, 1].set_aspect("equal")

for row in ax:
    for axis in row:
        axis.set_xlabel("Age (years)")
        axis.set_ylabel("Age (years)")
        axis.xaxis.set_minor_locator(plt.MultipleLocator(5))
        axis.yaxis.set_minor_locator(plt.MultipleLocator(5))

plt.tight_layout()
plt.savefig("Figures/contact_matrices_Mistry_KP.png", dpi=300)


# Save contact matrices
np.savetxt(
    "Data/Processed/contact_matrices/KP_sac_contact_home_Mistry.csv",
    KP_HOME,
    delimiter=",",
)
np.savetxt(
    "Data/Processed/contact_matrices/KP_sac_contact_work_Mistry.csv",
    KP_WORK,
    delimiter=",",
)
np.savetxt(
    "Data/Processed/contact_matrices/KP_sac_contact_school_Mistry.csv",
    KP_SCHOOL,
    delimiter=",",
)
np.savetxt(
    "Data/Processed/contact_matrices/KP_sac_contact_others_Mistry.csv",
    KP_OTHERS,
    delimiter=",",
)
np.savetxt(
    "Data/Processed/contact_matrices/KP_sac_contact_all_Mistry.csv",
    KP_ALL,
    delimiter=",",
)
