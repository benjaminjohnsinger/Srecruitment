## BJS June 2025
## JAX and NumPyro compatible ODES

import jax
import jax.numpy as jnp

interp_fn = jax.vmap(jnp.interp, in_axes=(None, None, 1), out_axes=0)


def deltas(t, state, args):
    params = args
    FULL_POINTS = params.full_points
    AGING_RATE = params.aging_rate
    BIRTH_RATE = params.birth_rate
    CONTACT_MATRIX = params.contact_matrix
    BETA = params.beta
    WANE = params.wane
    S_REL = params.s_rel
    I_REL = params.i_rel
    P_OBS = params.p_obs
    OBS_AGE = params.obs_age
    RELATIVE_CONTACT = params.relative_contact
    VAX_RATE = params.vax_rate
    MATERNAL_IMMUNITY = params.maternal_immunity
    REC_UP = params.rec_up
    REC_SAME = params.rec_same
    IMPORT_STRENGTH = params.import_strength
    OBS_MULTIPLIER = params.obs_multiplier
    NAG = AGING_RATE.shape[0]
    N_S = S_REL.shape[0]
    delta = jnp.zeros((2 * N_S + 1, NAG))
    maternal = state[0]
    delta_maternal = 0
    shaped_state = state[1:].reshape((2 * N_S + 1, NAG))
    age_pops = jnp.sum(shaped_state[: 2 * N_S, :], axis=0).at[0].add(maternal)
    pop_size = jnp.sum(age_pops)
    infectious = shaped_state[1 : 2 * N_S : 2, :]
    susceptible = shaped_state[0 : 2 * N_S : 2, :]
    # ß# births
    birth_rate, maternal_immunity = calculate_birth_rate_and_maternal_immunity(
        t, FULL_POINTS, BIRTH_RATE, MATERNAL_IMMUNITY, NAG, susceptible
    )
    delta_maternal = delta_maternal + maternal_immunity * birth_rate * pop_size
    delta = delta.at[0, 0].add((1 - maternal_immunity) * birth_rate * pop_size)
    ## infections
    new_infections = calculate_infections(
        t,
        FULL_POINTS,
        CONTACT_MATRIX,
        BETA,
        S_REL,
        I_REL,
        RELATIVE_CONTACT,
        IMPORT_STRENGTH,
        age_pops,
        infectious,
        susceptible,
    )
    # update deltas for infections
    delta = delta.at[0 : 2 * N_S : 2, :].add(-new_infections)
    delta = delta.at[1 : 2 * N_S : 2, :].add(new_infections)
    # waning
    waners = WANE[1:, None] * susceptible[1:, :]
    delta = delta.at[2 : 2 * N_S : 2, :].add(-waners)
    delta = delta.at[0 : 2 * (N_S - 1) : 2, :].add(waners)
    # recovery
    recers_up = REC_UP[:-1, None] * infectious[:-1, :]
    recers_same = REC_SAME[:, None] * infectious
    delta = delta.at[1 : 2 * (N_S - 1) : 2, :].add(-recers_up)
    delta = delta.at[2 : 2 * N_S : 2, :].add(recers_up)
    delta = delta.at[1 : 2 * N_S : 2, :].add(-recers_same)
    delta = delta.at[0 : 2 * N_S : 2, :].add(recers_same)
    # aging
    agers = AGING_RATE[None, :] * shaped_state[: 2 * N_S, :]
    delta = delta.at[: 2 * N_S, :].add(-agers)
    delta = delta.at[: 2 * N_S, 1:].add(agers[:, :-1])
    # maternal compartment aging
    if NAG == 65:
        maternal_agers = (1 / ((3 / 12) * 365)) * maternal
        delta_maternal = delta_maternal - maternal_agers
        delta = delta.at[0, 3].add(maternal_agers)
    else:
        maternal_agers = AGING_RATE[0] * maternal
        delta_maternal = delta_maternal - maternal_agers
        delta = delta.at[0, 1].add(maternal_agers)
    # vaccination
    vrate = interp_fn(t, FULL_POINTS, VAX_RATE)
    # assume that S_VAX is the last susceptibility class
    vaxxers = vrate[None, :] * susceptible[:-1, :]
    delta = delta.at[0 : 2 * (N_S - 1) : 2, :].add(-vaxxers)
    delta = delta.at[2 * N_S - 2, :].add(jnp.sum(vaxxers, axis=0))
    # observations
    obs_multiplier = interp_fn(t, FULL_POINTS, OBS_MULTIPLIER)
    observed_new_incidence = P_OBS[:, None] * OBS_AGE[None, :] * obs_multiplier[None, :] * new_infections
    delta = delta.at[-1, :].add(jnp.sum(observed_new_incidence, axis=0))
    # concatenate maternal immunity delta to flattened delta
    overall_delta = jnp.concatenate((jnp.array([delta_maternal]), delta.flatten()))
    return overall_delta


def calculate_infections(
    t: float,
    full_points: jax.Array,
    contact_matrix: jax.Array,
    beta: float,
    s_rel: jax.Array,
    i_rel: jax.Array,
    relative_contact: jax.Array,
    import_strength: jax.Array,
    age_pops: jax.Array,
    infectious: jax.Array,
    susceptible: jax.Array,
) -> jax.Array:
    relative_contact_interp = interp_fn(t, full_points, relative_contact)
    import_strength_interp = jnp.interp(t, full_points, import_strength)
    CONTACT_t = (
        relative_contact_interp[:, None]
        * relative_contact_interp[None, :]
        * contact_matrix
    )
    infectious_by_age = jnp.sum(i_rel * infectious, axis=0)
    infectious_contact = jnp.dot(CONTACT_t, infectious_by_age / age_pops)
    import_contact = import_strength_interp * jnp.sum(CONTACT_t, axis=1)
    force_of_infection = beta * (infectious_contact + import_contact)
    # multiply by susceptibles in each age group and susceptibility class
    new_infections = s_rel[:, None] * force_of_infection[None, :] * susceptible
    return new_infections


def calculate_birth_rate_and_maternal_immunity(
    t: float,
    full_points: jax.Array,
    birth_rate: jax.Array,
    maternal_immunity: jax.Array,
    NAG: int,
    susceptible: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    birth_rate_interp = jnp.interp(t, full_points, birth_rate)
    maternal_immunity_interp = jnp.sum(
        interp_fn(t, full_points, maternal_immunity) * susceptible[:, NAG - 3]
    ) / jnp.sum(susceptible[:, NAG - 3])
    return birth_rate_interp, maternal_immunity_interp


def stochastic_deltas(t, state, args):
    FULL_POINTS = args.full_points
    AGING_RATE = args.aging_rate
    BIRTH_RATE = args.birth_rate
    CONTACT_MATRIX = args.contact_matrix
    BETA = args.beta
    WANE = args.wane
    S_REL = args.s_rel
    I_REL = args.i_rel
    P_OBS = args.p_obs
    OBS_AGE = args.obs_age
    RELATIVE_CONTACT = args.relative_contact
    VAX_RATE = args.vax_rate
    MATERNAL_IMMUNITY = args.maternal_immunity
    REC_UP = args.rec_up
    REC_SAME = args.rec_same
    IMPORT_STRENGTH = args.import_strength
    NAG = AGING_RATE.shape[0]
    N_S = S_REL.shape[0]
    n_states = 1 + (2 * N_S + 1) * NAG
    safe_state = jnp.maximum(state, 0.0)
    maternal = safe_state[0]
    shaped_state = safe_state[1:].reshape((2 * N_S + 1, NAG))
    age_pops = jnp.sum(shaped_state[: 2 * N_S, :], axis=0).at[0].add(maternal)
    pop_size = jnp.sum(age_pops)
    infectious = shaped_state[1 : 2 * N_S : 2, :]
    susceptible = shaped_state[0 : 2 * N_S : 2, :]

    # for a particular event type, make a block for G, keeping track of sources and destinations
    def make_transition_block(
        rates_2d: jax.Array,
        src_rows: jax.Array,
        src_cols: jax.Array,
        dst_rows: jax.Array | None,
        dst_cols: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array]:
        rates_flat = jnp.maximum(rates_2d.flatten(), 0.0)
        stds = jnp.sqrt(rates_flat)
        n_ev = rates_flat.shape[0]
        src_idx = 1 + src_rows.flatten() * NAG + src_cols.flatten()
        ev_idx = jnp.arange(n_ev)
        G_block = jnp.zeros((n_states, n_ev))
        G_block = G_block.at[src_idx, ev_idx].add(-stds)
        if dst_rows is not None:
            dst_idx = 1 + dst_rows.flatten() * NAG + dst_cols.flatten()
            G_block = G_block.at[dst_idx, ev_idx].add(stds)
        return G_block, stds

    # births - 2 events
    birth_rate, maternal_immunity = calculate_birth_rate_and_maternal_immunity(
        t, FULL_POINTS, BIRTH_RATE, MATERNAL_IMMUNITY, NAG, susceptible
    )
    birth_rate_maternal = jnp.maximum(maternal_immunity * birth_rate * pop_size, 0.0)
    birth_rate_susceptible = jnp.maximum(
        (1.0 - maternal_immunity) * birth_rate * pop_size, 0.0
    )
    G_birth = jnp.zeros((n_states, 2))
    G_birth = G_birth.at[0, 0].set(jnp.sqrt(birth_rate_maternal))
    G_birth = G_birth.at[1, 1].set(jnp.sqrt(birth_rate_susceptible))

    # infections - N_S * NAG events
    new_infections = calculate_infections(
        t,
        FULL_POINTS,
        CONTACT_MATRIX,
        BETA,
        S_REL,
        I_REL,
        RELATIVE_CONTACT,
        IMPORT_STRENGTH,
        age_pops,
        infectious,
        susceptible,
    )
    s_rows, a_cols = jnp.meshgrid(
        jnp.arange(0, 2 * N_S, 2), jnp.arange(NAG), indexing="ij"
    )
    i_rows = s_rows + 1

    observed_fraction = P_OBS[:, None] * OBS_AGE[None, :]
    unobserved_infection_rates = (1 - observed_fraction) * new_infections
    G_unobserved_infection, _ = make_transition_block(
        unobserved_infection_rates, s_rows, a_cols, i_rows, a_cols
    )
    observed_infection_rates = observed_fraction * new_infections
    G_observed_infection, observed_infection_stds = make_transition_block(
        observed_infection_rates, s_rows, a_cols, i_rows, a_cols
    )
    observations_idxs = 1 + (2 * N_S) * NAG + a_cols.flatten()
    G_observed_infection = G_observed_infection.at[
        observations_idxs, jnp.arange(N_S * NAG)
    ].add(observed_infection_stds)
    G_infection = jnp.hstack([G_observed_infection, G_unobserved_infection])

    # waning - (N_S - 1) * NAG events
    waners = WANE[1:, None] * susceptible[1:, :]
    wane_src_rows, wane_cols = jnp.meshgrid(
        jnp.arange(2, 2 * N_S, 2), jnp.arange(NAG), indexing="ij"
    )
    wane_dst_rows = wane_src_rows - 2
    G_waning, _ = make_transition_block(
        waners, wane_src_rows, wane_cols, wane_dst_rows, wane_cols
    )

    # recovery up - N_S * NAG events
    recers_up = REC_UP[:-1, None] * infectious[:-1, :]
    rup_src_rows, rup_cols = jnp.meshgrid(
        jnp.arange(1, 2 * (N_S - 1), 2), jnp.arange(NAG), indexing="ij"
    )
    rup_dst_rows = rup_src_rows + 1
    G_recovery_up, _ = make_transition_block(
        recers_up, rup_src_rows, rup_cols, rup_dst_rows, rup_cols
    )

    # recovery same - N_S * NAG events
    recers_same = REC_SAME[:, None] * infectious
    req_src_rows, req_cols = jnp.meshgrid(
        jnp.arange(1, 2 * N_S, 2), jnp.arange(NAG), indexing="ij"
    )
    req_dst_rows = req_src_rows - 1
    G_recovery_same, _ = make_transition_block(
        recers_same, req_src_rows, req_cols, req_dst_rows, req_cols
    )

    # aging - 2 * N_S * NAG events
    agers = AGING_RATE[None, :] * shaped_state[: 2 * N_S, :]
    aging_rows, aging_src_cols = jnp.meshgrid(
        jnp.arange(2 * N_S), jnp.arange(NAG), indexing="ij"
    )
    G_aging, aging_stds = make_transition_block(
        agers, aging_rows, aging_src_cols, None, None
    )
    not_oldest = (aging_src_cols < NAG - 1).flatten()
    aging_dst_cols = jnp.minimum(aging_src_cols + 1, NAG - 1)
    aging_dst_idx = 1 + aging_rows.flatten() * NAG + aging_dst_cols.flatten()
    G_aging = G_aging.at[aging_dst_idx, jnp.arange(2 * N_S * NAG)].add(
        jnp.where(not_oldest, aging_stds, 0.0)
    )

    # aging out of maternal compartment - 1 event
    G_maternal_aging = jnp.zeros((n_states, 1))
    maternal_aging = AGING_RATE[0] * maternal
    maternal_aging_std = jnp.sqrt(jnp.maximum(maternal_aging, 0.0))
    G_maternal_aging = G_maternal_aging.at[0, 0].set(-maternal_aging_std)
    G_maternal_aging = G_maternal_aging.at[1 + 0 * NAG + 1, 0].set(maternal_aging_std)

    # vaccination - (N_S - 1) * NAG events
    vrate = interp_fn(t, FULL_POINTS, VAX_RATE)
    vaxxers = vrate[None, :] * susceptible[:-1, :]
    vax_src_rows, vax_cols = jnp.meshgrid(
        jnp.arange(0, 2 * (N_S - 1), 2), jnp.arange(NAG), indexing="ij"
    )
    vax_dst_rows = jnp.full_like(vax_src_rows, 2 * N_S - 2)
    G_vaccination, _ = make_transition_block(
        vaxxers, vax_src_rows, vax_cols, vax_dst_rows, vax_cols
    )

    # concatenate G columns, shape = (n_states, total_events)
    return jnp.hstack(
        [
            G_birth,
            G_infection,
            G_waning,
            G_recovery_up,
            G_recovery_same,
            G_aging,
            G_maternal_aging,
            G_vaccination,
        ]
    )
