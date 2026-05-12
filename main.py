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
save_logs = True  # or False
save_Eng_vals = True
state_dim = 15
cav_max_n = 5 * state_dim
r_max = 0.5
cut_off = 100000
rng_Ug_seed = 0
rng_state_seed = 0
num_cpu = 20
pure_or_mixed = "mixed"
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


def get_Ug_at_index(index):
    Ug_sampler = twoModeGaussianUnitaries(state_dim, cav_max_n, rng_Ug_seed)

    if Ug_family == "random_Ug":
        return Ug_sampler.Ug_at_index("random_Ug", index, r_max=r_max)
    elif Ug_family == "two_mode_squeezing":
        return Ug_sampler.Ug_at_index("two_mode_squeezing", index, r_max=r_max)
    elif Ug_family == "haar_random_BS":
        return Ug_sampler.Ug_at_index("haar_random_BS", index)
    else:
        raise ValueError("Unknown Ug_family: {}".format(Ug_family))


def get_state_at_index(index):
    state_sampler = randomInitialStates(
        state_dim, cav_max_n, rng_state_seed, pure_or_mixed
    )
    return state_sampler.state_at_index(index)


def get_Ug_and_state_at_index(index):
    Ug = get_Ug_at_index(index)
    rho0_sys = get_state_at_index(index)
    return Ug, rho0_sys


a, x, p = create_bosonic_operators(cav_max_n)
cached_oprs = (a, x, p)


def run_exp_index(i):
    with threadpool_limits(limits=THREADS_PER_PROCESS):
        Ug, rho0_sys = get_Ug_and_state_at_index(i)
        Eng_prev, Eng_new, warning = run_exp(rho0_sys, Ug, cached_oprs=cached_oprs)
    return (i, Eng_prev, Eng_new, warning)


def run_numerics(num_cpu):
    discarded_indices = []
    counter_example_indices = []

    next_index = 54380
    num_valid = 54380
    if save_Eng_vals is True:
        filename = "Eng_vals_before_after.csv"
        write_header = (not os.path.exists(filename)) or os.path.getsize(filename) == 0
        to_write = open(filename, "a")
        if write_header:
            to_write.write("index,before,after\n")
        to_write.flush()

    while num_valid < cut_off:
        batch_size = min(num_cpu, cut_off - num_valid)
        indices = list(range(next_index, next_index + batch_size))
        next_index += batch_size

        results = Parallel(n_jobs=num_cpu, prefer="processes", verbose=0)(
            delayed(run_exp_index)(i) for i in indices
        )

        for i, Eng_prev, Eng_new, warning in results:
            if save_Eng_vals:
                to_write.write(f"{i},{Eng_prev},{Eng_new}\n")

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

        print("tested {} valid examples so far".format(num_valid))
        if save_Eng_vals:
            to_write.flush()
    if save_Eng_vals:
        to_write.close()

    return (discarded_indices, counter_example_indices)


if __name__ == "__main__":
    if save_logs:
        f = open("r_max={:.3f}-log.txt".format(r_max), "a")
        original_stdout = sys.stdout
        sys.stdout = Tee(sys.stdout, f)
    else:
        f = None

    try:
        print("GLOBAL VARIABLES")
        print("save_logs =", save_logs)
        print("state_dim =", state_dim)
        print("cav_max_n =", cav_max_n)
        print("pure_or_mixed =", pure_or_mixed)
        print("rng_Ug_seed =", rng_Ug_seed)
        print("rng_state_seed =", rng_state_seed)
        print("r_max =", r_max)
        print("cut_off =", cut_off)
        print("num_cpu =", num_cpu)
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
