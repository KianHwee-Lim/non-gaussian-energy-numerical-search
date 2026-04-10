from helperFns import *
from randomInitialStates import randomInitialStates
from twoModegaussianUnitaries import twoModeGaussianUnitaries
from numericalExperiment import run_exp


# GLOBAL VARIABLES
state_dim = 5
cav_max_n = 5 * state_dim
pure_or_mixed = "mixed"
rng_Ug_seed = 0
rng_state_seed = 0
r_max = 0.1
cut_off = 5
Ug_family = "random_Ug"
assert Ug_family in ["random_Ug", "two_mode_squeezing", "haar_random_BS"]


def get_Ug_generator(Ug_family, skip_ahead=0):
    if Ug_family == "random_Ug":
        Ug_generator = twoModeGaussianUnitaries(
            state_dim, cav_max_n, rng_Ug_seed
        ).random_Ug_generator(r_max=r_max, skip_ahead=skip_ahead)
    elif Ug_family == "two_mode_squeezing":
        Ug_generator = twoModeGaussianUnitaries(
            state_dim, cav_max_n, rng_Ug_seed
        ).two_mode_squeezing_generator(r_max=r_max, skip_ahead=skip_ahead)
    elif Ug_family == "haar_random_BS":
        Ug_generator = twoModeGaussianUnitaries(
            state_dim, cav_max_n, rng_Ug_seed
        ).haar_random_BS_generator(skip_ahead=skip_ahead)
    return Ug_generator


discarded_indices = []
counter_example_indices = []


def main():
    global cut_off
    a, x, p = create_bosonic_operators(cav_max_n)
    cached_oprs = (a, x, p)

    initial_state_generator = randomInitialStates(
        state_dim, cav_max_n, rng_state_seed, pure_or_mixed
    ).state_generator()
    Ug_generator = get_Ug_generator(Ug_family)

    counter = 0
    while counter < cut_off:
        Ug = next(Ug_generator)
        rho0_sys = next(initial_state_generator)
        Eng_prev, Eng_new, warning = run_exp(rho0_sys, Ug, cached_oprs=cached_oprs)
        if warning is True:
            cut_off += 1
            print("discarding this result cause of dimension issues")
            discarded_indices.append(counter)
            counter += 1
            print("discarded {} examples so far".format(len(discarded_indices)))
            continue
        if Eng_prev > Eng_new:
            counter += 1
            print("tested {} examples so far".format(counter))
        else:
            print("counter example detected for r_max = {}".format(r_max))
            counter_example_indices.append(counter)
            counter += 1


if __name__ == "__main__":
    main()
    print("discarded_indices are", discarded_indices)
    print("counter_example_indices are", counter_example_indices)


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
