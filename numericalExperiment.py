from helperFns import *


def run_exp(rho0_sys, Ug, cached_oprs=None):
    cav_max_n = rho0_sys.shape[0]
    if cached_oprs is None:
        a = qtp.destroy(cav_max_n)
        x = (1 / np.sqrt(2)) * (a + a.dag())
        p = (1 / (np.sqrt(2) * 1j)) * (a - a.dag())
    else:
        a, x, p = cached_oprs
    xp_oprs = (x, p)
    Eng_prev = Eng_and_nth_and_Esq(rho0_sys, xp_oprs=xp_oprs)[1]
    rho0_combined = qtp.tensor(rho0_sys, qtp.basis(cav_max_n, 0).proj())
    warning = None
    rho_f_combined = Ug * rho0_combined * Ug.dag()
    rho_f = rho_f_combined.ptrace(0)
    if not np.isclose(qtp.expect(a * a.dag() - a.dag() * a, rho_f), 1):
        print("Warning: |<[a,adag]>-1| exceeds error tolerance")
        warning = True
    warning2, Eng_new = Eng_and_nth_and_Esq(
        rho_f, xp_commutator_err_tol=0.01, xp_oprs=xp_oprs
    )[:2]
    warning = warning or warning2
    return (Eng_prev, Eng_new, warning)
