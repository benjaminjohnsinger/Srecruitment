#!/bin/bash
#SBATCH --job-name=hmpv
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=24:00:00

# Array job specifications:
#SBATCH --array=0-3
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

module purge
module use /modules/modules/all/Core
module load GCCcore/14.3.0 OpenSSL/3 Python/3.13.5

echo $CUDA_VISIBLE_DEVICES

source ~/Srecruitment/jax_env/bin/activate

max_age_proportions=(0.007 0.005 0.008 0.004)

control_args=(
    --pathogen Metapneumovirus
    --seed 260622
    --lockdown_type Exponential
    --omicron_dip True
    --omicron_dip_floor 0.25
    --deduplicate True
    --improved_covid_exclusion True
    --school_age_children True
    --mistry_population True
    --beta_binomial_overdispersion True
    --fixed_age_index 0
    --immunity_constraints True
    --import_multiplier 1e-9
    --opt_size 200
    --opt_rate1 2000
    --opt_rate2 0.7
)

python -u Analyses/fit_opt.py \
    "${control_args[@]}" \
    --max_age_proportion "${max_age_proportions[$SLURM_ARRAY_TASK_ID]}"