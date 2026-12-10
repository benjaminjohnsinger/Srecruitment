. /Users/bjs17/Documents/Srecruitment/.venv/bin/activate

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

# 1c026cd10e1d5aedc39d1e3c8fd9b278
# c7f878211db9fa84ae7f2e47ca1272b8
# b71f02995fff2f35d81ee80724ea7edf
# 0edcd38ba486de21f24fd9d39c90fe1e
# 0c6a6e46b0dd74a992acb2c6b3a42708
# a7a2759aa2b50cec23ae2f6e4d6bccf2
# 56e3fff176148db279c758fc250b2e7d
# 6ddc682b5dedbc040e05735370e4a44e
# 3ef55b122d88895bb9cf7016ffd1ea8a
# 3216a412be0358f8baea22a577280f8c