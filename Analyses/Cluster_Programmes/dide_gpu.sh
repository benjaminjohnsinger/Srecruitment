#!/bin/bash
#SBATCH --job-name=dpxclu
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

pathogens=("RSV" "Metapneumovirus" "Parainfluenza3" "Adenovirus" "InfluenzaA" "InfluenzaB" \
           "Metapneumovirus" "Metapneumovirus" "Metapneumovirus" "Metapneumovirus")
seeds=(261209 261209 261209 261209 261209 261209 \
       261209 261209 261209 261209)
maxage=(0.028 0.006 0.004 0.003 0.035 0.035 \
        0.007 0.005 0.008 0.004)
fixage=("None" 0 "None" "None" "None" "None" \
       0 0 0 0)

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
    --opt_rate1 1000
    --opt_rate2 0.7
)

python -u Analyses/fit_opt.py \
    "${control_args[@]}" \
    --pathogen "${pathogens[$SLURM_ARRAY_TASK_ID]}" \
    --max_age_proportion "${maxage[$SLURM_ARRAY_TASK_ID]}" \
    --fixed_age_index "${fixage[$SLURM_ARRAY_TASK_ID]}" \
    --seed "${seeds[$SLURM_ARRAY_TASK_ID]}"