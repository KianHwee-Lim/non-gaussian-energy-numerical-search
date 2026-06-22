# Numerical Search for Counterexamples in Gaussian-State Energy Monotonicity

This repository contains the numerical experiments used to test the conjecture that a particular energetic witness of non-Gaussianity (hereby referred to as the _non-Gaussian energy_ $W_{\mathcal{N}\mathcal{G}}$) does not increase under Gaussian channels.

For each sample index, the code:

1. Generates a random two-mode Gaussian unitary ($U_G$).
2. Generates a random single-mode initial bosonic state ($\rho_0$).
3. Computes the non-Gaussian energy witness $W_{\mathcal{N}\mathcal{G}}$ for $\rho_0$ and also for $\rho_f$ defined by
   $$\rho_f = \mathrm{Tr}_2[U_G \left(\rho_0 \otimes |\mathrm{vac}\rangle\langle \mathrm{vac}| \right) U_G^\dagger]$$
4. Checks whether the inequality
   ${W_{\mathcal{N}\mathcal{G}}}[\rho_0] \ge {W_{\mathcal{N}\mathcal{G}}}[\rho_f]$
   is violated.
5. Any instance violating the above inequality is recorded as a counterexample.

In the above steps, some samples may be discarded when the truncated Hilbert-space dimension is insufficient to represent the generated state accurately. Such cases are recorded in the log file and excluded from the statistics. The generation of $U_G$ and $\rho_0$ is implemented in
`twoModeGaussianUnitaries.py`
and
`randomInitialStates.py`,
respectively. The code used in step 3 and 4 above can be found in `numericalExperiment.py`.

The sampling procedure is deterministic: both the random state and Gaussian unitary associated with a given index are generated reproducibly from fixed seeds. This allows individual samples to be revisited and independently verified. The function `get_Ug_and_state_at_index()` in `main.py` can be used to get $U_G$ and $\rho_0$ for the $i$-th experiment.

## Features

- Deterministic index-based sampling of random states and Gaussian unitaries.
- Optional logging of progress and detected counterexamples.
- Optional CSV export of energy values for every tested sample.

## Output

If `save_Eng_vals = True`, the script produces:

- `Eng_vals_before_after.csv`

  Contains the energy measure before and after the Gaussian transformation for every tested sample.

If `save_logs = True`, the script produces:

- `r_max=<value>-log.txt`

  Contains progress information, discarded samples, and any detected counterexamples.

## Installation and use

```bash
pip install -r requirements.txt
python main.py
```

## Reproducibility

All numerical experiments are controlled by the parameters defined near the top of the script:

- `state_dim`
- `cav_max_n`
- `r_max`
- `rng_Ug_seed`
- `rng_state_seed`
- `pure_or_mixed`
- `Ug_family`

Changing any of these parameters alters the ensemble being sampled. The code in `main.py` runs until `cut_off` valid samples have been tested. Samples discarded due to insufficient Hilbert-space truncation are not counted toward this total.

## Associated publication

[arXiv link]

The implementation reflects the numerical experiments used in the accompanying paper, which goes into more detail behind the $W_{\mathcal{N}\mathcal{G}}$ considered here.
