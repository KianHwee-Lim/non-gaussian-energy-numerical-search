from main import (
    state_dim,
    cav_max_n,
    rng_state_seed,
    pure_or_mixed,
    Ug_family,
    rng_Ug_seed,
    r_max,
    randomInitialStates,
    twoModeGaussianUnitaries,
)


def get_Ug_generator(Ug_family):
    Ug_sampler = twoModeGaussianUnitaries(state_dim, cav_max_n, rng_Ug_seed)
    if Ug_family == "random_Ug":
        return Ug_sampler.random_Ug_generator(r_max=r_max)
    elif Ug_family == "two_mode_squeezing":
        return Ug_sampler.two_mode_squeezing_generator(r_max=r_max)
    elif Ug_family == "haar_random_BS":
        return Ug_sampler.haar_random_BS_generator()
    else:
        raise ValueError("Unknown Ug_family: {}".format(Ug_family))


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
