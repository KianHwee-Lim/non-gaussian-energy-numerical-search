import os

# cap native-library threading inside each worker process
THREADS_PER_PROCESS = 1

os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_PROCESS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS_PER_PROCESS)
os.environ["MKL_NUM_THREADS"] = str(THREADS_PER_PROCESS)
os.environ["BLIS_NUM_THREADS"] = str(THREADS_PER_PROCESS)
os.environ["NUMEXPR_NUM_THREADS"] = str(THREADS_PER_PROCESS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(THREADS_PER_PROCESS)

from helperFns import *
from randomInitialStates import randomInitialStates
from twoModegaussianUnitaries import twoModeGaussianUnitaries
from numericalExperiment import run_exp
from joblib import Parallel, delayed
import sys
from threadpoolctl import threadpool_limits

# GLOBAL VARIABLES
# save_logs = False  # or True to save the logs of the run
save_logs = True
num_cpu = 15
total_num_of_exps = 60
state_dim = 6
cav_max_n = 5 * state_dim
pure_or_mixed = "mixed"
rng_Ug_seed = 0
rng_state_seed = 0
r_max = 0.1
Ug_family = "random_Ug"
assert Ug_family in ["random_Ug", "two_mode_squeezing", "haar_random_BS"]


###########
# Helpers #
###########
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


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


a, x, p = create_bosonic_operators(cav_max_n)
cached_oprs = (a, x, p)


def run_exp_index(i, Ug, rho0_sys):
    with threadpool_limits(limits=THREADS_PER_PROCESS):
        Eng_prev, Eng_new, warning = run_exp(rho0_sys, Ug, cached_oprs=cached_oprs)
    return (i, Eng_prev, Eng_new, warning)


def run_numerics(num_cpu):
    discarded_indices = []
    counter_example_indices = []

    initial_state_generator = randomInitialStates(
        state_dim, cav_max_n, rng_state_seed, pure_or_mixed
    ).state_generator()
    Ug_generator = get_Ug_generator(Ug_family)

    next_index = 0
    num_valid = 0

    def parallel_run(num_cpu):
        nonlocal next_index
        to_run = []
        for _ in range(num_cpu):
            if num_valid + len(to_run) < total_num_of_exps:
                Ug = next(Ug_generator)
                rho0_sys = next(initial_state_generator)
                to_run.append((next_index, Ug, rho0_sys))
                next_index += 1
            else:
                break

        res = Parallel(n_jobs=num_cpu, prefer="processes", verbose=50)(
            delayed(run_exp_index)(*args) for args in to_run
        )
        return res

    while num_valid < total_num_of_exps:
        results = parallel_run(num_cpu)
        for result in results:
            i, Eng_prev, Eng_new, warning = result
            if warning is True:
                print(
                    "discarding result at index {} cause of dimension issues".format(i)
                )
                discarded_indices.append(i)
                print("discarded {} examples so far".format(len(discarded_indices)))
                continue

            num_valid += 1

            if Eng_prev < Eng_new:
                print(
                    "counter example detected for r_max = {} at index = {}".format(
                        r_max, i
                    )
                )
                counter_example_indices.append(i)
            else:
                continue

        print("tested {} valid examples so far".format(num_valid))

    return (discarded_indices, counter_example_indices)


if __name__ == "__main__":
    if save_logs:
        f = open("r_max={:.3f}-log.txt".format(r_max), "w")
        original_stdout = sys.stdout
        sys.stdout = Tee(sys.stdout, f)
    else:
        f = None  # just for cleanup symmetry

    try:
        print("GLOBAL VARIABLES")
        print("state_dim =", state_dim)
        print("cav_max_n =", cav_max_n)
        print("pure_or_mixed =", pure_or_mixed)
        print("rng_Ug_seed =", rng_Ug_seed)
        print("rng_state_seed =", rng_state_seed)
        print("r_max =", r_max)
        print("total_num_of_exps =", total_num_of_exps)
        print("Ug_family =", Ug_family)
        print()

        discarded_indices, counter_example_indices = run_numerics(num_cpu=num_cpu)

        print()
        print("FINAL RESULTS")
        print("discarded_indices are", discarded_indices)
        print("counter_example_indices are", counter_example_indices)

    finally:
        if save_logs:
            sys.stdout = original_stdout
            f.close()
