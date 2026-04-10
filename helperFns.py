import qutip as qtp
import numpy as np
import scipy
from scipy.optimize import brentq

# from scipy.integrate import simpson
# from types import SimpleNamespace
# from twoModegaussianUnitaries import twoModeGaussianUnitaries


# previously written helper functions
def get_cov_matrix(state, *, xp_commutator_err_tol=1e-3, xp_oprs=None):
    if state.type == "ket":
        state = qtp.ket2dm(state)
    state_dims = state.dims
    if xp_oprs is not None:
        x, p = xp_oprs
        assert x.dims == state_dims and p.dims == state_dims
    else:
        a = qtp.destroy(state_dims[0][0])
        adag = a.dag()
        x = 1 / np.sqrt(2) * (a + adag)
        p = 1 / (np.sqrt(2) * 1j) * (a - adag)
    xp_commutator_mean = qtp.expect(x * p - p * x, state)
    warning = None
    if not np.allclose(xp_commutator_mean, 1j):
        if np.abs(xp_commutator_mean - 1j) > xp_commutator_err_tol:
            print("Warning: |<[x,p]>-1j| exceeds error tolerance")
            warning = True
    mx = float(np.real_if_close(qtp.expect(x, state)))
    mp = float(np.real_if_close(qtp.expect(p, state)))
    dx = x - mx
    dp = p - mp

    Vxx = qtp.expect(0.5 * (dx * dx + dx * dx), state)  # = <dx^2>
    Vpp = qtp.expect(0.5 * (dp * dp + dp * dp), state)  # = <dp^2>
    Vxp = qtp.expect(0.5 * (dx * dp + dp * dx), state)

    V = np.array([[Vxx, Vxp], [Vxp, Vpp]], dtype=np.complex128)
    return (np.real_if_close(V), warning)


def thermal_entropy(nbar):
    if nbar <= 0:
        return 0.0
    return (nbar + 1) * np.log(nbar + 1) - nbar * np.log(nbar)


def nth_from_entropy(S_target):
    if S_target <= 0:
        return 0.0

    f = lambda n: thermal_entropy(n) - S_target

    # find a bracket
    lo, hi = 0.0, 1.0
    while f(hi) < 0:
        hi *= 2.0

    return brentq(f, lo, hi)


def nth_from_state(state):
    if state.type == "ket":
        state = qtp.ket2dm(state)
    Svn = qtp.entropy_vn(state)
    return nth_from_entropy(Svn)


def Eng_and_nth_and_Esq(state, *, xp_oprs=None, xp_commutator_err_tol=1e-3):
    covMat, warning = get_cov_matrix(
        state, xp_oprs=xp_oprs, xp_commutator_err_tol=xp_commutator_err_tol
    )
    detV = scipy.linalg.det(covMat)
    nth = nth_from_state(state)
    Esq = 0.5 * np.sum(np.sqrt(scipy.linalg.eigvalsh(covMat)) * np.array([1, -1])) ** 2
    return (warning, np.sqrt(detV) - 0.5 - nth, nth, Esq)


def create_bosonic_operators(cav_max_n):
    a = qtp.destroy(cav_max_n)
    x = (1 / np.sqrt(2)) * (a + a.dag())
    p = (1 / (np.sqrt(2) * 1j)) * (a - a.dag())
    return (a, x, p)
