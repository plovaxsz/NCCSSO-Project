# Mathematical Derivations

This document records the discrete formulas used by the code.

## Two-point spectral triple

For $A=\mathbb{C}\oplus\mathbb{C}$, $\mathcal{H}=\mathbb{C}^2$, and

$$
D = \begin{pmatrix} 0 & m \\ m & 0 \end{pmatrix},
$$

one computes

$$
[D,a] = \begin{pmatrix} 0 & m(a_2-a_1) \\ m(a_1-a_2) & 0 \end{pmatrix}.
$$

Its operator norm is $|m|\,|a_1-a_2|$, hence the Connes distance is $d(1,2)=1/|m|$.

## Minisuperspace discretization

The finite-difference second derivative is

$$
-\frac{d^2}{da^2} \approx \frac{-\psi_{i-1}+2\psi_i-\psi_{i+1}}{\Delta a^2}.
$$

The discrete Hamiltonians are built as

$$
H_{ij} = T_{ij} + U(a_i)\delta_{ij}.
$$

The SUSY partner potentials are

$$
U_\pm(a)=W(a)^2 \pm W'(a).
$$

## Master constraint

The toy master constraint is

$$
\mathbf M = \sum_i C_i^\dagger C_i.
$$

Because each term is positive semidefinite, the full matrix is positive semidefinite.

## Gluing and anomaly measures

The gluing mismatch is

$$
\epsilon_{\text{glue}} = |r_{1,12}\psi_1-r_{2,12}\psi_2|.
$$

The cocycle obstruction is

$$
\epsilon_{\text{anom}} = |\alpha_{ij}+\alpha_{jk}+\alpha_{ki}|.
$$

## BRST toy model

The BRST nilpotency error is measured by

$$
\epsilon_{\mathrm{BRST}} = |Q^2|.
$$

## Semiclassical recovery

The classical recovery error is

$$
\Delta_{\mathrm{classical}} = |\langle \mathbf M \rangle - \mathbf M_{\mathrm{classical}}|.
$$
