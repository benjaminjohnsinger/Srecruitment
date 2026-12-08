. /Users/bjs17/Documents/Srecruitment/.venv/bin/activate

pathogens=("RSV" "Metapneumovirus" "Parainfluenza3" "Adenovirus" "InfluenzaA" "InfluenzaB" \
           "Metapneumovirus" "Metapneumovirus" "Metapneumovirus" "Metapneumovirus")
seeds=(261207 261207 261207 261207 261207 261207 \
       260622 260622 260622 260622)
maxage=(0.028 0.006 0.004 0.003 0.035 0.035 \
        0.007 0.005 0.008 0.004)
fixage=("None" 0 "None" "None" "None" "None" \
       0 0 0 0)

control_args=(
    --lockdown_type Exponential
    --omicron_dip True
    --omicron_dip_floor 0.25
    --deduplicate True
    --improved_covid_exclusion True
    --school_age_children True
    --mistry_population True
    --beta_binomial_overdispersion True
    --immunity_constraints True
    --start-from-evosax
)

for TASK_N in $(seq 0 1 $((${#pathogens[@]} - 1)))
do
    hipercow task create --cores 32 --exclusive \
     -- hipercow/py/env/default/contents/venv-windows/Scripts/python.exe \
    Analyses/run_mcmc.py "${control_args[@]}" \
    --pathogen "${pathogens[$TASK_N]}" \
    --max_age_proportion "${maxage[$TASK_N]}" \
    --fixed_age_index "${fixage[$TASK_N]}" \
    --seed "${seeds[$TASK_N]}"
done