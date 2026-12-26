# GeMSLR

The parallel GeMSLR preconditioner is `ParallelGemslrClass` with `global_precond GEMSLR`. This page
describes how the levels are built and how the preconditioner is applied. The [low-rank
correction](/methods/low-rank/) and the [ILU factorizations](/methods/ilu/) have their own pages.

## Levels

Level 0 is the matrix $A_0 = A$. On each level the partitioner splits the graph of $A_l + A_l^T$
into `ncomp_global` subdomains. An unknown with a neighbor in another subdomain is an interface
unknown, all others are interior. A second pass removes interface unknowns that are not needed to
separate the subdomains, so the interface is a vertex separator. With the interior unknowns first,

$$
P_l A_l P_l^T = \begin{pmatrix} B_l & F_l \\ E_l & C_l \end{pmatrix}, \qquad A_{l+1} = C_l,
$$

and $B_l$ is block diagonal with one block per subdomain. The next level partitions the interface
matrix $C_l$. The recursion ends when

- `nlev_global` levels are reached,
- at most 10 unknowns are left, or fewer than `ncomp_global`,
- or the graph cannot be split any more.

The last level is not split into interior and interface unknowns. It is solved with the option
`c_precond`. With `BJILUT`, the value in `TESTS/parallel/inputs`, it is block Jacobi: the unknowns
are divided into blocks of consecutive rows, one per rank, and each block has an ILUT. `BJILUT2` does
`c_iter` more block Jacobi iterations with the Schur complement of the level above, and has a low-rank
correction for them. If the correction has rank 0, only block Jacobi is left.

The subdomains of a level are assigned to the ranks in contiguous groups. The blocks of one rank are
factored together, so the ILU of $B_l$ needs no communication. Products with $E_l$ and $F_l$ only
exchange interface values.

### Global and local partition

| `use_global_partition` | Level 0 |
|---|---|
| `1` | The whole matrix is partitioned and the rows move to the rank of their subdomain. |
| `0` | The rows of each rank are one subdomain and stay on the rank. An unknown that is coupled to another rank is an interface unknown. |

The other levels are always partitioned globally. With one rank, or when a rank has no interior
unknowns, the preconditioner uses the global partition.

`global_partition_option RKWAY` is the recursive partition described above. With `ND` the levels are
the separators of a nested dissection. It needs a power of two ranks, and other rank counts use
`RKWAY`.

### An example

These are the levels of a convection-diffusion problem on a 32 × 32 × 32 grid, with 4 ranks and the
options of `TESTS/parallel/inputs`:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex -tol 1e-8
```

<!-- output -->
```text
Level | Ncomp |   Total Size | Min B Size | Max B Size |          Nnz |    rk |        nnzLU |        nnzLR
    0 |    32 |        32768 |       6436 |       6668 |       192753 |    32 | 8.999150e+05 | 4.224640e+05
    1 |    32 |         6601 |       1491 |       1541 |        29241 |    32 | 4.813000e+04 | 3.174400e+04
    2 |    32 |          496 |        120 |        124 |         1229 |     7 | 1.209000e+03 | 9.800000e+01
    3 |     4 |            7 |          1 |          2 |            7 |     0 | 7.000000e+00 | 0.000000e+00
Fill level: ILU: 4.252352; Low-rank: 2.035129; Total: 6.287481
```

One fifth of the unknowns are on the interface of level 0, and level 1 leaves only 496. The sizes of
the B blocks are per rank, so level 0 has between 6436 and 6668 interior unknowns on each of the 4
ranks. [Reading the output](/guide/usage/#reading-the-output) explains the columns.

## Setup

```text
partition A and build B(l), E(l), F(l), C(l) for all levels
for each level l:       ILU factors of the subdomain blocks of B(l)
last level:             ILU factors of its blocks
for l = last-1, ..., 0: low-rank correction of level l
```

The corrections are computed from the last level up, because the correction of level $l$ needs the
complete preconditioner of level $l+1$.

## Solve

Let $\tilde B_l$ be the product of the ILU factors on level $l$. One application of the
preconditioner to $b$ on level $l$ is

```text
solve(l, b):
    if l is the last level: return the solve with its own preconditioner (c_precond)
    (f, g) = interior and interface part of b
    z = B̃(l)⁻¹ f
    h = g − E(l) z
    h = h + W [(I − H)⁻¹ − I] Wᴴ h
    y = solve(l + 1, h)
    return (B̃(l)⁻¹ (f − F(l) y), y)
```

Each level costs two solves with $\tilde B_l$, one product with $E_l$ and one with $F_l$, and the
low-rank correction.

`global_solve` selects two other forms:

- `U` skips the block L solve: $h = g$. It saves one solve with $\tilde B_l$ per level.
- `MUL` is a multiplicative solve. It starts with $x = (\tilde B_l^{-1} f, 0)$, computes the
  residual $r = b - A_l x$ and adds a correction from the Schur complement

$$
x \leftarrow x + \begin{pmatrix} -\tilde B_l^{-1} F_l \\ I \end{pmatrix} y, \qquad
\hat S_l\, y = r_E - E_l \tilde B_l^{-1} r_I .
$$

  Here $\hat S_l = C_l - 2 E_l \tilde B_l^{-1} F_l + E_l \tilde B_l^{-1} B_l \tilde B_l^{-1} F_l$ is
  the triple product of $A_l$ with the two block factors. It is the Schur complement when
  $\tilde B_l = B_l$.

## Inner iteration

With `inner_iteration 1` the solve on the top level does not apply the approximate inverse of the
Schur complement once. It runs at most `inner_iter_maxits` steps of FGMRES on $S_0\, y = h$,
preconditioned with the low-rank correction and level 1. A product with $S_0$ needs one solve with
$\tilde B_0$ and products with $C_0$, $E_0$ and $F_0$. The inner iteration is only used in the solve
phase.

It makes one application of the preconditioner more expensive and usually reduces the outer
iterations. The problem above with shift 0.1 needs 24 iterations with 5 inner steps and 39 without.
The preconditioner is then different in every application, so the outer solver must be [flexible
GMRES](/methods/fgmres/).

## Local GeMSLR

`b_precond_top GEMSLR` solves each diagonal block of $B_l$ with a sequential GeMSLR (`GemslrClass`) in
place of an ILU. It has its own levels and subdomains, `nlev_local` and `ncomp_local`, and the same
method on one rank. With `global_precond BJ` it gives block Jacobi with a multilevel solver on each
rank. `b_precond_top_levels` says on how many levels of the parallel GeMSLR it is used, and
`b_precond_lower` sets the solver of the other levels.

## Memory

The preconditioner stores the ILU factors of all levels, the matrices $E_l$, $F_l$ and $C_l$, and
for each correction two dense matrices with `rk` columns and one row per interface unknown. The
drivers print the factors (`nnzLU`) and the corrections (`nnzLR`) for each level. In the example
level 0 has $2 \cdot 32 \cdot 6601 = 422464$ entries in the correction.

<References :entries="['xu-et-al-2022', 'dillon-et-al-2018']" />
