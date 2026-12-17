#!/bin/bash
#SBATCH --job-name=flumore
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=24:00:00

# Array job specifications:
#SBATCH --array=0-9
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

module purge
module use /modules/modules/all/Core
module load GCCcore/14.3.0 OpenSSL/3 Python/3.13.5

echo $CUDA_VISIBLE_DEVICES

source ~/Srecruitment/jax_env/bin/activate

#   pathogen          seed   max_age  fix_age
jobs=(
    "InfluenzaA       261209 0.036 None"
    "InfluenzaB       261209 0.036 None"
    "InfluenzaA       261209 0.05 None"
    "InfluenzaB       261209 0.05 None"
    "InfluenzaA       261209 0.038 None"
    "InfluenzaB       261209 0.038 None"
    "InfluenzaA       261209 0.042 None"
    "InfluenzaB       261209 0.042 None"
    "InfluenzaA       261209 0.047 None"
    "InfluenzaB       261209 0.047 None"
)

control_args=(
    --lockdown_type Exponential
    --omicron_dip True
    --omicron_dip_floor 0.25
    --deduplicate False
    --exclude_duplicates True
    --improved_covid_exclusion True
    --school_age_children True
    --mistry_population True
    --vaccine_lookup_correction True
    --beta_binomial_overdispersion True
    --immunity_constraints True
    --import_multiplier 1e-9
    --opt_size 200
    --opt_rate1 4000
    --opt_rate2 0.7
)

python -u Analyses/fit_opt.py \
    "${control_args[@]}" \
    --pathogen "$(echo "${jobs[$SLURM_ARRAY_TASK_ID]}" | awk '{print $1}')" \
    --seed "$(echo "${jobs[$SLURM_ARRAY_TASK_ID]}" | awk '{print $2}')" \
    --max_age_proportion "$(echo "${jobs[$SLURM_ARRAY_TASK_ID]}" | awk '{print $3}')" \
    --fixed_age_index "$(echo "${jobs[$SLURM_ARRAY_TASK_ID]}" | awk '{print $4}')"