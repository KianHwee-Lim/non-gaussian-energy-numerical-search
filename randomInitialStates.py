import numpy as np
import qutip as qtp


class randomInitialStates:
    @staticmethod
    def pad_dm(dm, new_dim):
        old_dim = dm.shape[0]
        if new_dim < old_dim:
            raise ValueError("new_dim must be >= current dimension")

        data = np.zeros((new_dim, new_dim), dtype=complex)
        data[:old_dim, :old_dim] = dm.full()
        return qtp.Qobj(data, dims=[[new_dim], [new_dim]])

    def __init__(self, state_dim, cav_max_n, rng_state_seed, pure_or_mixed):
        assert isinstance(state_dim, int)
        assert isinstance(cav_max_n, int)
        self.rng_state_seed = int(rng_state_seed)
        self.cav_max_n = cav_max_n
        self.state_dim = state_dim
        self.pure_or_mixed = pure_or_mixed

    def _seed_at_index(self, index):
        # deterministic, O(1), reproducible
        ss = np.random.SeedSequence([self.rng_state_seed, int(index)])
        return int(ss.generate_state(1, dtype=np.uint32)[0])

    def state_at_index(self, index):
        seed = self._seed_at_index(index)

        if self.pure_or_mixed == "pure":
            rho0_sys = qtp.rand_ket(
                self.state_dim, distribution="haar", seed=seed
            ).proj()
        else:
            rho0_sys = qtp.rand_dm(self.state_dim, distribution="hs", seed=seed)

        rho0_sys = self.pad_dm(rho0_sys, self.cav_max_n)
        return rho0_sys

    def state_generator(self, times=None, start_index=0):
        if times is None:
            i = start_index
            while True:
                yield self.state_at_index(i)
                i += 1
        else:
            for i in range(start_index, start_index + times):
                yield self.state_at_index(i)
