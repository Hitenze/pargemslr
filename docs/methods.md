# Methods

- [GeMSLR](#gemslr)
- [Preconditioners](#preconditioners)
- [Low-rank correction](#low-rank-correction)
- [ILU factorizations](#ilu-factorizations)
- [Partitioning and orderings](#partitioning-and-orderings)
- [References](#references)

## GeMSLR

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gemslr-dark.svg">
  <img alt="Two levels of GeMSLR" src="figures/gemslr-light.svg">
</picture>

A graph partitioner splits the unknowns into subdomains. Numbering the interior unknowns of the
subdomains first and the interface unknowns last gives

```math
A_l = \begin{pmatrix} B_l & F_l \\ E_l & C_l \end{pmatrix}, \qquad A_{l+1} = C_l ,
```

where $B_l$ is block diagonal with one block per subdomain. The interface matrix $C_l$ is
partitioned in the same way, and so on until it is small or the maximum number of levels is
reached. A solve with $A_l$ is

```math
A_l^{-1} =
\begin{pmatrix} I & -B_l^{-1} F_l \\ & I \end{pmatrix}
\begin{pmatrix} B_l^{-1} & \\ & S_l^{-1} \end{pmatrix}
\begin{pmatrix} I & \\ -E_l B_l^{-1} & I \end{pmatrix},
\qquad S_l = C_l - E_l B_l^{-1} F_l .
```

GeMSLR replaces $B_l^{-1}$ by local ILU factorizations and never forms the Schur complement
$S_l$. With $G_l = E_l B_l^{-1} F_l C_l^{-1}$ we have $S_l = (I - G_l) C_l$, and a low-rank
approximation $G_l \approx W_l H_l W_l^H$ with orthonormal $W_l$ gives

```math
S_l^{-1} \approx C_l^{-1} \left( I + W_l \left[ (I - H_l)^{-1} - I \right] W_l^H \right) .
```

The solve with $C_l$ is the same solve one level below. In the figure, the forward sweep
eliminates the interior unknowns, the lower level solves with $C$ and the low-rank correction, and
the backward sweep recovers the interior unknowns. See [1] and [2].

[GeMSLR](../web/src/methods/gemslr/index.md) explains the levels, the setup and the solve in detail.

## Preconditioners

| `global_precond` | Method |
|---|---|
| `GEMSLR` | GeMSLR as above. |
| `ESCHUR` | The Schur complement of the top level is formed explicitly with a partial ILUT, using the rows that each rank already has. A low-rank correction can be added, and the lower levels are GeMSLR. |
| `BJ` | Block Jacobi with an ILU or a local GeMSLR on each rank. |

`ESCHUR` needs more than one rank. With one rank it switches to `GEMSLR`. When the ranks are not coupled
at all there is no Schur complement, and it is the same as `BJ`.

By default the Schur complement of the top level is solved with a few steps of an inner FGMRES
(`inner_iteration`). The preconditioner is then not a fixed operator, and the outer solver must be
a flexible method.

More on [block Jacobi and ESCHUR](../web/src/methods/schur/index.md) and on
[flexible GMRES](../web/src/methods/fgmres/index.md).

## Low-rank correction

Three algorithms compute $W_l$ and $H_l$. They only need products with $G_l$.

| `lr_arnoldi_option` | Algorithm |
|---|---|
| `TR` | Arnoldi with thick restarts. It stops when enough eigenvalues have converged. |
| `STD` | Arnoldi without restarts. |
| `SUB` | Subspace iteration. |

With `lr_block_size` > 1 the parallel GeMSLR uses block versions of them: a block thick-restart
Arnoldi (Krylov-Schur) [3, 4], a block Arnoldi without restarts, and a subspace iteration with
block products [5].

[Low-rank correction](../web/src/methods/low-rank/index.md) derives the operator and describes the
algorithms.

## ILU factorizations

- **ILUT:** a row-based ILU with a drop tolerance and a maximum number of nonzeros per row.
- **ILUK:** ILU with a level of fill.
- **Supernodal ILU:** a multifrontal LU without pivoting [6, 7], which drops whole rows of L and
  columns of U in a supernode [8]. The symbolic part uses elimination trees [9], column counts
  [10] and relaxed supernodes [11]. [Options](options.md#supernodal-ilu) says when it is used.

- **ILUT with the ddPQ ordering:** for matrices with small diagonal entries. The ddPQ ordering of
  [16] permutes the rows and the columns so that the leading block is close to diagonally dominant. This
  block is factored with ILUT, and the same is done with its Schur complement, as in ARMS [17]. The
  last Schur complement is factored with column pivoting. The levels are put together in one L and
  one U, so that a solve costs the same as with ILUT of the same fill.

The others do not pivot for stability. Zeros or very small entries on the diagonal can give a poor
preconditioner, or one with Inf or NaN. The option [`matching`](options.md#column-matching) then
permutes the columns first, so that the product of the diagonal entries is as large as possible
[12, 13], and can scale the matrix with the dual variables of the matching. It uses shortest
augmenting paths [13, 14] on one rank, as in [15]. The code is in
[`column_matching.cpp`](../ParGeMSLR/SRC/utils/column_matching.cpp).

More on the [ILU factorizations](../web/src/methods/ilu/index.md) and on
[column matching](../web/src/methods/matching/index.md).

## Partitioning and orderings

ParGeMSLR has its own multilevel graph partitioner. It is used for the k-way partition of each
level, the local partition of the B blocks and nested dissection. The local ILUs can be ordered
with RCM, AMD or nested dissection (ND). ND merges indistinguishable vertices, splits the graph
with vertex separators from the partitioner, and ends with a minimum degree pass that follows the
dissection tree.

The code is in [`graph_partition.cpp`](../ParGeMSLR/SRC/utils/graph_partition.cpp) and
[`fill_ordering.cpp`](../ParGeMSLR/SRC/utils/fill_ordering.cpp), and its papers are in the
[README](../README.md#related-papers). For a comparison, `-DPARGEMSLR_ENABLE_PARMETIS=ON` uses
METIS and ParMETIS instead. More on the
[algorithms](../web/src/methods/partitioning/index.md).

## References

1. T. Xu, V. Kalantzis, R. Li, Y. Xi, G. Dillon and Y. Saad, [parGeMSLR: A parallel multilevel Schur complement low-rank preconditioning and solution package for general sparse matrices](https://doi.org/10.1016/j.parco.2022.102956), Parallel Computing, 113, 102956, 2022.
2. G. Dillon, V. Kalantzis, Y. Xi and Y. Saad, A hierarchical low rank Schur complement preconditioner for indefinite linear systems, SIAM J. Sci. Comput., 40(4):A2234-A2252, 2018.
3. G. W. Stewart, A Krylov-Schur algorithm for large eigenproblems, SIAM J. Matrix Anal. Appl., 23(3):601-614, 2002.
4. Y. Zhou and Y. Saad, Block Krylov-Schur method for large symmetric eigenvalue problems, Numer. Algorithms, 47(4):341-359, 2008.
5. N. Halko, P. G. Martinsson and J. A. Tropp, Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions, SIAM Review, 53(2):217-288, 2011.
6. I. S. Duff and J. K. Reid, The multifrontal solution of indefinite sparse symmetric linear equations, ACM Trans. Math. Softw., 9(3):302-325, 1983.
7. J. W. H. Liu, The multifrontal method for sparse matrix solution: theory and practice, SIAM Review, 34(1):82-109, 1992.
8. X. S. Li and M. Shao, A supernodal approach to incomplete LU factorization with partial pivoting, ACM Trans. Math. Softw., 37(4), Article 43, 2011.
9. J. W. H. Liu, A compact row storage scheme for Cholesky factors using elimination trees, ACM Trans. Math. Softw., 12(2):127-148, 1986.
10. J. R. Gilbert, E. G. Ng and B. W. Peyton, An efficient algorithm to compute row and column counts for sparse Cholesky factorization, SIAM J. Matrix Anal. Appl., 15(4):1075-1091, 1994.
11. C. Ashcraft and R. Grimes, The influence of relaxed supernode partitions on the multifrontal method, ACM Trans. Math. Softw., 15(4):291-309, 1989.
12. I. S. Duff and J. Koster, The design and use of algorithms for permuting large entries to the diagonal of sparse matrices, SIAM J. Matrix Anal. Appl., 20(4):889-901, 1999.
13. I. S. Duff and J. Koster, On algorithms for permuting large entries to the diagonal of a sparse matrix, SIAM J. Matrix Anal. Appl., 22(4):973-996, 2001.
14. R. Jonker and A. Volgenant, A shortest augmenting path algorithm for dense and sparse linear assignment problems, Computing, 38:325-340, 1987.
15. X. S. Li and J. W. Demmel, SuperLU_DIST: a scalable distributed-memory sparse direct solver for unsymmetric linear systems, ACM Trans. Math. Softw., 29(2):110-140, 2003.
16. Y. Saad, Multilevel ILU with reorderings for diagonal dominance, SIAM J. Sci. Comput., 27(3):1032-1057, 2005.
17. Y. Saad and B. Suchomel, ARMS: an algebraic recursive multilevel solver for general sparse linear systems, Numer. Linear Algebra Appl., 9(5):359-378, 2002.

The [user's guide](../ParGeMSLR/DOCS/Documentation.pdf) has the derivations and the algorithms.
