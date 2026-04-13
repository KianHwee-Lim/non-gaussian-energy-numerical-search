from main import (
    state_dim,
    cav_max_n,
    rng_state_seed,
    pure_or_mixed,
    Ug_family,
    get_Ug_generator,
    randomInitialStates,
)


# post-processing helper functions
def get_Ug_and_state_at_index(index):
    initial_state_generator = randomInitialStates(
        state_dim, cav_max_n, rng_state_seed, pure_or_mixed
    ).state_generator(skip_ahead=index)
    Ug_generator = get_Ug_generator(Ug_family, skip_ahead=index)

    Ug = next(Ug_generator)
    rho0_sys = next(initial_state_generator)
    return Ug, rho0_sys


def get_all_Ugs(N):
    """
    get the first N unitaries that we use
    """
    Ug_generator = get_Ug_generator(Ug_family)
    return [next(Ug_generator) for i in range(N)]


def get_all_states(N):
    """
    get the first N states that we use
    """

    initial_state_generator = randomInitialStates(
        state_dim, cav_max_n, rng_state_seed, pure_or_mixed
    ).state_generator()
    return [next(initial_state_generator) for i in range(N)]
