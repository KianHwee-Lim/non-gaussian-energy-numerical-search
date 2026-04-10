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
        # x = (1 / np.sqrt(2)) * (a + a.dag())
        # p = (1 / (np.sqrt(2) * 1j)) * (a - a.dag())
        a1 = qtp.tensor(a, iden)
        a2 = qtp.tensor(iden, a)
        self.a = a
        self.a_vec = [a1, a2]
        self.adag_vec = [a1.dag(), a2.dag()]
        self.cav_max_n = cav_max_n
        self.state_dim = state_dim
        self.rng_seed = seed
        self.fn_dict = {
            name[len("_generate_") :]: func
            for name, func in inspect.getmembers(
                type(self), predicate=inspect.isfunction
            )
            if name.startswith("_generate_")
        }

    def __create_rng(self, seed):
        return np.random.default_rng(seed)

    def __create_gaussian_unitary_generator(
        self, fn_name, fnargs_dict, times=None, skip_ahead=0
    ):
        if times is not None:
            assert skip_ahead < times
        assert fn_name in self.fn_dict.keys()
        fn = self.fn_dict[fn_name]
        rng_Ug = self.__create_rng(self.rng_seed)
        for i in range(skip_ahead):
            seed = rng_Ug.integers(0, 2**32 - 1)

        def generator():
            if times is None:
                while True:
                    seed = rng_Ug.integers(0, 2**32 - 1)
                    yield fn(self, seed=seed, **fnargs_dict)
            else:
                for i in range(times):
                    seed = rng_Ug.integers(0, 2**32 - 1)
                    yield fn(self, seed=seed, **fnargs_dict)

        return generator()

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
        squeeze_unitary = qtp.tensor(
            qtp.squeeze(cav_max_n, zeta1), qtp.squeeze(cav_max_n, zeta2)
        )
        return squeeze_unitary

    def _generate_random_Ug(self, *, seed, r_max):
        """
        Uses Bloch-Messiah decomposition
        """
        cav_max_n = self.cav_max_n
        K1 = self._generate_haar_random_BS(seed=seed)
        K2 = self._generate_haar_random_BS(seed=seed + 1)
        squeeze_unitary = self._generate_two_mode_squeezing(r_max=r_max, seed=seed + 2)
        return K1 * squeeze_unitary * K2

    def random_Ug_generator(self, times=None, skip_ahead=0, *, r_max):
        kwargs = {"r_max": r_max}
        generator = self.__create_gaussian_unitary_generator(
            "random_Ug", kwargs, times=times, skip_ahead=skip_ahead
        )
        return generator

    def two_mode_squeezing_generator(self, times=None, skip_ahead=0, *, r_max):
        kwargs = {"r_max": r_max}
        generator = self.__create_gaussian_unitary_generator(
            "two_mode_squeezing", kwargs, times=times, skip_ahead=skip_ahead
        )
        return generator

    def haar_random_BS_generator(self, times=None, skip_ahead=0):
        kwargs = {}
        generator = self.__create_gaussian_unitary_generator(
            "haar_random_BS", kwargs, times=times, skip_ahead=skip_ahead
        )
        return generator
