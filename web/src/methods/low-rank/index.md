# Low-rank correction

GeMSLR solves with the interface matrix $C_l$ in place of the Schur complement
$S_l = C_l - E_l B_l^{-1} F_l$. The low-rank correction repairs the part of the error that slows
down FGMRES most. This page explains which matrix is approximated and how the setup computes it.

## The operator

Let $M_{l+1}^{-1}$ be the preconditioner of level $l+1$, an approximate inverse of $C_l$. The setup
works with

$$
G_l = I - \hat S_l M_{l+1}^{-1}, \qquad \hat S_l = C_l - E_l \tilde B_l^{-1} F_l .
$$

If the solve with $C_l$ were exact, this would be $E_l \tilde B_l^{-1} F_l C_l^{-1}$. A product with
$G_l$ needs one solve on level $l+1$, one solve with $\tilde B_l$ and three sparse products.
$\hat S_l$ is never formed.

Since $\hat S_l = (I - G_l) M_{l+1}$, its inverse is $M_{l+1}^{-1}(I - G_l)^{-1}$. An eigenvalue
$\gamma$ of $G_l$ is an eigenvalue $1/(1-\gamma)$ of $(I - G_l)^{-1}$, so eigenvalues near zero need
no correction. The setup computes an orthonormal basis $W_l$ of an invariant subspace of $G_l$ for
the eigenvalues with the largest modulus and $H_l = W_l^H G_l W_l$. With
$G_l \approx W_l H_l W_l^H$,

$$
\hat S_l^{-1} \approx M_{l+1}^{-1} \left( I + W_l \left[ (I - H_l)^{-1} - I \right] W_l^H \right).
$$

The setup stores $W_l$ and its product with the small matrix in brackets. Applying the correction
then takes two products with dense matrices of `rk` columns and one global sum of `rk` numbers.

## Algorithms

Let $k$ be the rank (`lr_rank1` on the top level, `lr_rank2` on the others) and $k_e = k \cdot$
`lr_rank_factor` the number of eigenvalues to compute.

**`TR`, Arnoldi with thick restarts.** A cycle builds an Arnoldi basis with $m = k_e \cdot$
`lr_arnoldi_factor` vectors, computes the Schur form of the projected matrix, and orders it by the
modulus of the eigenvalues. An eigenvalue has converged when its residual is below `lr_tol_eig`. The
next cycle starts with the Schur vectors of the converged eigenvalues and some of the others. The
setup stops when $k_e$ eigenvalues have converged or after `lr_maxits` cycles, and keeps at most $k$
converged ones. The rank that the drivers print can therefore be smaller than $k$.

**`STD`, Arnoldi without restarts.** One cycle of $m$ steps. It keeps the $k$ eigenvalues with the
largest modulus, converged or not.

**`SUB`, subspace iteration.** `lr_maxits` iterations with a block of $k_e$ vectors, orthogonalized
in each iteration.

The start vectors are random numbers from a generator with a fixed seed, so every run of a program
gives the same correction. For real matrices the computation stays real, and a complex conjugate pair is kept or
dropped together.

If a product in `TR`, `SUB` or a block version gives Inf or NaN, the level continues without a correction. This points to an ILU
factorization with very small pivots, see [column matching](/methods/matching/).

## Block versions

With `lr_block_size` $p > 1$ the setup applies $G_l$ to $p$ vectors at a time. The sparse products
and the triangular solves then handle $p$ right-hand sides together, and the ranks exchange fewer
and larger messages. `TR` becomes a block Krylov-Schur method and `STD` a block Arnoldi method. The
computed subspace is not the same as with single vectors.
[Options](/guide/options/#low-rank-setup-with-blocks-of-vectors) says when to use it.

## Correction of A

The rank `lr_rank_a` adds one more correction around the whole preconditioner. It uses the same
algorithms with $G = I - A M^{-1}$, where $M^{-1}$ is the complete preconditioner:

$$
A^{-1} \approx M^{-1} \left( I + W \left[ (I - H)^{-1} - I \right] W^H \right).
$$

It also works with `BJ`, where there is no Schur complement. `TESTS/parallel/inputs_bj_ilu` is block
Jacobi with a correction of rank 20.

## Choosing the rank

The correction matters most for indefinite problems. These are the FGMRES iterations of three 32 ×
32 × 32 problems for different ranks, with 4 ranks and tolerance `1e-8`:

| Rank | shift 0 | shift 0.1 | shift 0.2 | Low-rank fill |
|---:|---:|---:|---:|---:|
| 0 | 9 | 89 | – | 0 |
| 8 | 8 | 27 | – | 0.51 |
| 16 | 8 | 25 | – | 1.02 |
| 32 | 8 | 24 | 35 | 2.04 |
| 64 | 8 | 24 | 33 | 4.07 |

A dash means no convergence in 200 iterations. The fill is the size of the correction divided by the
nonzeros of the matrix.

The matrix with shift 0.1 has 10 negative eigenvalues and the one with shift 0.2 has 35. Without a
shift the matrix is positive definite and the correction saves little. The drivers print the
times of the low-rank setup and of the ILU setup separately.

<References :entries="['xu-et-al-2022', 'dillon-et-al-2018', 'stewart-2002', 'zhou-saad-2008', 'halko-martinsson-tropp-2011']" />
