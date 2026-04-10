import numpy as np
import scipy
import qutip as qtp
import inspect


class randomInitialStates:
    @staticmethod
    def pad_dm(dm, new_dim):
        old_dim = dm.shape[0]
        if new_dim < old_dim:
            raise ValueError("new_dim must be >= current dimension")

        data = np.zeros((new_dim, new_dim), dtype=complex)
        data[:old_dim, :old_dim] = dm.full()
        to_return = qtp.Qobj(data, dims=[[new_dim], [new_dim]])
        return to_return

    def __init__(self, state_dim, cav_max_n, rng_state_seed, pure_or_mixed):
        """
        if pure_or_mixed is pure, the ket is taken from the Haar distribution. Else, the density matrix is taken from the hilbert-schmidt distribution
        """
        assert isinstance(state_dim, int)
        assert isinstance(cav_max_n, int)
        self.rng_state_seed = rng_state_seed
        self.cav_max_n = cav_max_n
        self.state_dim = state_dim
        self.pure_or_mixed = pure_or_mixed

    def state_generator(self, times=None, skip_ahead=0):
        if times is not None:
            assert skip_ahead < times
        pure_or_mixed = self.pure_or_mixed
        rng_state = np.random.default_rng(self.rng_state_seed)
        state_dim = self.state_dim
        cav_max_n = self.cav_max_n

        for i in range(skip_ahead):
            seed = rng_state.integers(0, 2**32 - 1)

        def create_rho0_sys():
            seed = rng_state.integers(0, 2**32 - 1)
            if pure_or_mixed == "pure":
                rho0_sys = qtp.rand_ket(
                    state_dim, distribution="haar", seed=seed
                ).proj()
            else:
                rho0_sys = qtp.rand_dm(state_dim, distribution="hs", seed=seed)
            rho0_sys = self.pad_dm(rho0_sys, cav_max_n)
            return rho0_sys

        if times is None:
            while True:
                yield create_rho0_sys()
        else:
            for _ in range(times):
                yield create_rho0_sys()
