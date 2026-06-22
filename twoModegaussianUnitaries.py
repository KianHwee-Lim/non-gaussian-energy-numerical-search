import numpy as np
import scipy
import qutip as qtp
import inspect


class twoModeGaussianUnitaries:
    @staticmethod
    def _sample_squeezing_haar(seed, r_max):
        """
        Sample squeezing parameters (r, phi) uniformly with respect to the
        invariant measure on the squeezing manifold (SU(1,1)/U(1)),
        truncated to r <= r_max.

        Measure: dμ ∝ sinh(2r) dr dφ

        Parameters
        ----------
        r_max : float
            Maximum squeezing parameter.
        rng : numpy.random.Generator, optional
            Random number generator.

        Returns
        -------
        zeta : ndarray
            Complex squeezing parameters
        """
        rng_Ug = np.random.default_rng(seed)
        U = rng_Ug.random()
        phi = rng_Ug.uniform(0.0, 2 * np.pi)

        r = 0.5 * np.arccosh(1.0 + U * (np.cosh(2.0 * r_max) - 1.0))
        zeta = r * np.exp(1j * phi)
        return zeta

    def __init__(self, state_dim, cav_max_n, seed):
        assert isinstance(state_dim, int)
        assert isinstance(cav_max_n, int)
        assert cav_max_n >= state_dim

        a = qtp.destroy(cav_max_n)
        iden = qtp.identity(cav_max_n)
        a1 = qtp.tensor(a, iden)
        a2 = qtp.tensor(iden, a)

        self.a = a
        self.a_vec = [a1, a2]
        self.adag_vec = [a1.dag(), a2.dag()]
        self.cav_max_n = cav_max_n
        self.state_dim = state_dim
        self.rng_seed = int(seed)

        self.fn_dict = {
            name[len("_generate_") :]: func
            for name, func in inspect.getmembers(
                type(self), predicate=inspect.isfunction
            )
            if name.startswith("_generate_")
        }

    def _seed_at_index(self, index):
        ss = np.random.SeedSequence([self.rng_seed, int(index)])
        return int(ss.generate_state(1, dtype=np.uint32)[0])

    def _generate_haar_random_BS(self, *, seed):
        a_vec = self.a_vec
        adag_vec = self.adag_vec
        U_sp = scipy.stats.unitary_group(2, seed=seed).rvs(1)
        evals, evecs = scipy.linalg.eig(U_sp)
        evals = np.diag(evals)
        evals_H_sp = -1 * np.angle(evals)
        H_sp = evecs @ evals_H_sp @ evecs.conj().T

        H_hilbertspace = np.einsum("ij,i,j", H_sp, adag_vec, a_vec)
        U_hilbertspace = (-1j * H_hilbertspace).expm()
        return U_hilbertspace

    def _generate_two_mode_squeezing(self, *, seed, r_max):
        cav_max_n = self.cav_max_n
        zeta1 = self._sample_squeezing_haar(seed, r_max)
        zeta2 = self._sample_squeezing_haar(seed + 1, r_max)
        return qtp.tensor(
            qtp.squeeze(cav_max_n, zeta1),
            qtp.squeeze(cav_max_n, zeta2),
        )

    def _generate_random_Ug(self, *, seed, r_max):
        K1 = self._generate_haar_random_BS(seed=seed)
        K2 = self._generate_haar_random_BS(seed=seed + 1)
        S = self._generate_two_mode_squeezing(seed=seed + 2, r_max=r_max)
        return K1 * S * K2

    def Ug_at_index(self, family, index, *, r_max=None):
        seed = self._seed_at_index(index)

        if family == "random_Ug":
            return self._generate_random_Ug(seed=seed, r_max=r_max)
        elif family == "two_mode_squeezing":
            return self._generate_two_mode_squeezing(seed=seed, r_max=r_max)
        elif family == "haar_random_BS":
            return self._generate_haar_random_BS(seed=seed)
        else:
            raise ValueError(f"Unknown family: {family}")

    def random_Ug_generator(self, times=None, start_index=0, *, r_max):
        if times is None:
            i = start_index
            while True:
                yield self.Ug_at_index("random_Ug", i, r_max=r_max)
                i += 1
        else:
            for i in range(start_index, start_index + times):
                yield self.Ug_at_index("random_Ug", i, r_max=r_max)

    def two_mode_squeezing_generator(self, times=None, start_index=0, *, r_max):
        if times is None:
            i = start_index
            while True:
                yield self.Ug_at_index("two_mode_squeezing", i, r_max=r_max)
                i += 1
        else:
            for i in range(start_index, start_index + times):
                yield self.Ug_at_index("two_mode_squeezing", i, r_max=r_max)

    def haar_random_BS_generator(self, times=None, start_index=0):
        if times is None:
            i = start_index
            while True:
                yield self.Ug_at_index("haar_random_BS", i)
                i += 1
        else:
            for i in range(start_index, start_index + times):
                yield self.Ug_at_index("haar_random_BS", i)
