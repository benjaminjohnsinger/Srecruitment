. /Users/bjs17/Documents/Srecruitment/.venv/bin/activate

#   pathogen          seed   max_age  fix_age
jobs=(
    "RSV              261209 0.028 None" # 5a08dc6c812c4749cf9031b51bcfccd7
    "InfluenzaB       261209 0.035 None" # b700809fa38b28aaf5a6153558b6d2a0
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
)

for TASK_N in "${!jobs[@]}"
do
    read -r pathogen seed maxage fixage <<< "${jobs[$TASK_N]}"
    hipercow task create --cores 32 --exclusive \
     -- hipercow/py/env/default/contents/venv-windows/Scripts/python.exe \
    Analyses/run_mcmc.py "${control_args[@]}" \
    --pathogen "$pathogen" \
    --max_age_proportion "$maxage" \
    --fixed_age_index "$fixage" \
    --seed "$seed"
done