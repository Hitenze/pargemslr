# Options

- [Where to set them](#where-to-set-them)
- [Where to start](#where-to-start)
- [List of options](#list-of-options)
- [Column matching](#column-matching)
- [ddPQ ordering](#ddpq-ordering)
- [Supernodal ILU](#supernodal-ilu)
- [Low-rank setup with blocks of vectors](#low-rank-setup-with-blocks-of-vectors)

## Where to set them

| From | How |
|---|---|
| Drivers | an `inputs` file with one option per line, and the [command line](usage.md#command-line) for some of them |
| C++ | `SetWithParameterArray`, then setters such as `SetIluDropTolB`. Options that are not set have the default of the list below. |
| C, hypre, MFEM, PETSc | the names of the list below, see [Interfaces](../ParGeMSLR/INTERFACES/README.md#options) |

In an `inputs` file the line number decides which option is read, and the text after the values is
a comment. [`TESTS/parallel/inputs`](../ParGeMSLR/TESTS/parallel/inputs) is the file to copy.
[`TESTS/sequential/inputs`](../ParGeMSLR/TESTS/sequential/inputs) has the same options in another
order, without those that need more than one rank.

The last line, `ilu_supernodal`, is optional. In a file from version 1.0 a note in its place is
ignored.

## Where to start

Start from [`TESTS/parallel/inputs`](../ParGeMSLR/TESTS/parallel/inputs): GeMSLR with a global
partition, drop tolerance `1e-3` and rank 32. The interfaces have other defaults, starting with
block Jacobi, but they can read the same file.

This table shows what a single change does. It has the FGMRES iterations for three
convection-diffusion problems, with 4 ranks, tolerance `1e-8` and at most 200 iterations. The
second and the third problem are indefinite. A dash means no convergence.

| Change to `inputs` | 64³ | 32³, shift 0.1 | 32³, shift 0.2 |
|---|---:|---:|---:|
| none | 18 | 24 | 35 |
| `global_precond BJ` | 46 | 190 | – |
| `global_precond ESCHUR` | 26 | 50 | – |
| rank 0 | 19 | 89 | – |
| rank 16 | 18 | 25 | – |
| rank 64 | 18 | 24 | 34 |
| drop tolerance `1e-2` | 32 | 47 | – |
| drop tolerance `1e-4` | 10 | 10 | 17 |
| drop tolerance `1e-5` | 5 | 5 | 17 |
| 8 subdomains per level | 21 | 34 | 60 |
| `inner_iteration 0` | 28 | 39 | 188 |
| `lr_block_size 8` | 18 | 24 | 35 |

The problems are the lines `64 64 64 0.0 0.01 -0.01 0.0`, `32 32 32 0.1 0.01 -0.01 0.0` and
`32 32 32 0.2 0.01 -0.01 0.0` of a `lapfile`.

**It does not converge**

1. Reduce the drop tolerances, for example to `1e-4`. If the ILU then has `ilu_max_row_nnz`
   nonzeros in many rows, increase that limit too.
2. Use `GEMSLR` with `use_global_partition 1` and a nonzero rank, and keep `inner_iteration 1`.
3. Try a larger rank, and a larger `kdim`.
4. Look at the diagonal of the matrix. The pivots of the ILU factorizations are the diagonal
   entries, so zeros or very small diagonal entries often give a poor preconditioner, or Inf and NaN. Try
   [`matching`](#column-matching) 2, with `GEMSLR`, and then also the [ddPQ ordering](#ddpq-ordering).

**The setup is slow**

1. Check the build: `CMAKE_BUILD_TYPE=Release` and `PARGEMSLR_ENABLE_BLAS=ON`.
2. Look at the timing that the drivers print. The low-rank setup is often the largest part.
3. Set `lr_block_size` to 8. On the problems of Table 5.2 in the
   [user's guide](../ParGeMSLR/DOCS/Documentation.pdf) the whole setup is 1.5 to 2.7 times faster. In a
   comparison, 1 of 136 cases no longer converged with it.
4. On easy problems use a smaller rank, or rank 0. The table shows a problem that does not need the
   correction and one that does.

**It uses too much memory**

Increase the drop tolerances or reduce the rank. The drivers print the fill of the ILU factors and
of the low-rank correction separately.

## List of options

"Line" is the line in `TESTS/parallel/inputs`. "File" is the value in that file. "Default" is the
value of `PargemslrSetDefaultParameterArray`, which the interfaces start from. Options with
several values on a line have one name per value, in the order of the line.

### Preconditioner

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `global_precond` | 1 | `BJ`, `ESCHUR`, `GEMSLR` | `GEMSLR` | `BJ` | [Preconditioner](methods.md#preconditioners). With one level all of them are block Jacobi. |
| `use_global_partition` | 2 | `0`, `1` | `1` | `0` | `GEMSLR`: partition the whole matrix on the top level. With `0` the rows of each rank stay on it. |
| `b_precond_top` | 3 | `ILUT`, `ILUK`, `GEMSLR` | `ILUT` | `ILUT` | Solver of the B blocks on the top levels. `GEMSLR` is a local GeMSLR on each rank. With `BJ` this is the solver of the block of each rank, with the drop tolerance and limits of the last level. |
| `b_precond_top_levels` | 4 | integer | `1` | `1` | Number of levels that use `b_precond_top`. |
| `b_precond_lower` | 5 | `ILUT`, `ILUK`, `GEMSLR` | `ILUT` | `ILUT` | Solver of the B blocks on the other levels. |
| `c_precond` | 6 | `ILUT`, `ILUK`, `BJILUT`, `BJILUK`, `BJILUT2`, `BJILUK2` | `BJILUT` | `ILUT` | Solver of the last level: one ILU of the whole level on one rank (`ILUT`, `ILUK`), block Jacobi (`BJILUT`, `BJILUK`), or block Jacobi iterations with a low-rank correction, in place of the correction of the level above (`BJILUT2`, `BJILUK2`). Not used with `BJ`. |
| `c_iter` | 7 | integer | `1` | `3` | Number of additional block Jacobi iterations with `BJILUT2` and `BJILUK2`. No effect if the correction of the last level has rank 0. |
| `matching` | | `0`, `1`, `2` | | `0` | [Column matching](#column-matching): put large entries on the diagonal first. It is not in the `inputs` files. |
| `global_solve` | 32 | `LU`, `U`, `MUL` | `LU` | `LU` | `LU` is the block LU solve, `U` skips the block L solve, `MUL` is a multiplicative solve. |
| `diag_shift` | 31 | `0`, `1` | `0` | `0` | Complex shift in the ILUT, for complex matrices. |

### FGMRES

These belong to the drivers and `FlexGmresClass`. The interfaces use the solver of the host library.

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `kdim` | 8 | integer | `50` | `50` | Restart length. |
| `maxits` | 9 | integer | `500` | `100` | Maximum number of iterations. |
| `tol` | 10 | real | `1e-06` | `1e-06` | Stopping tolerance. |
| `absolute_tol` | 11 | `0`, `1` | `0` | `0` | `0`: stop on the relative residual, `1`: on the residual. |

### Levels and partitioning

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `nlev_global`, `nlev_local` | 12 | integer | `5`, `2` | `5`, `5` | Maximum number of levels of the parallel GeMSLR and of the local one. Fewer are used when the separator gets small. |
| `ncomp_global`, `ncomp_local` | 13 | integer | `32`, `2` | `4`, `4` | Number of subdomains per level. |
| `global_partition_option` | 14 | `ND`, `RKWAY` | `RKWAY` | `RKWAY` | Nested dissection or recursive k-way partitioning. |
| `local_partition_option` | 15 | `ND`, `RKWAY` | `RKWAY` | `ND` | The same for the local GeMSLR. |

### ILU

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `ilu_droptol_b`, `_ef`, `_s`, `_c` | 16 | real | `1e-03` each | `1e-02`, `1e-02`, `1e-03`, `1e-03` | ILUT drop tolerance of the B blocks, the E and F blocks and the Schur complement (`ESCHUR`), and the last level. `ilu_droptol` sets all four. |
| `ilu_max_row_nnz_b`, `_s`, `_c` | 17 | integer | `200` each | `100`, `200`, `200` | Maximum number of nonzeros per row of each ILUT factor. `ilu_max_row_nnz` sets all three. |
| `ilu_lfil_b`, `_c` | 18 | integer | `2`, `2` | `0`, `0` | Level of fill of `ILUK`. `ilu_lfil` sets both. The line has three values and the second one is not used. |
| `ilu_perm_option` | 19 | `NO`, `RCM`, `AMD`, `ND`, `DDPQ` | `RCM` | `AMD` | Ordering of the local ILUs. The supernodal ILU chooses its own. `DDPQ` is the [ddPQ ordering](#ddpq-ordering). |
| `ilu_supernodal`, `_tol`, `_ratio`, `_fallback` | 36 | see [below](#supernodal-ilu) | `DEFAULT -1 -1` | `DEFAULT -1 -1 -1` | Supernodal ILU for small drop tolerances. |

### Low-rank correction

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `lr_arnoldi_option1`, `lr_arnoldi_option2`, `lr_arnoldi_option_a` | 20, 21, 22 | `STD`, `TR`, `SUB` | `TR` each | `TR`, `TR`, `STD` | [Algorithm](methods.md#low-rank-correction) on the top level, on the other levels, and for A: Arnoldi, thick-restart Arnoldi or subspace iteration. |
| `lr_rank1`, `lr_rank2`, `lr_rank_a` | 23 | integer | `32`, `32`, `0` | `100`, `50`, `0` | Rank of the correction. `0` turns it off. |
| `lr_tol_eig1`, `lr_tol_eig2`, `lr_tol_eig_a` | 24 | real | `1e-03` each | `1e-09` each | `TR`: an eigenvalue has converged below this residual. |
| `lr_rank_factor1`, `lr_rank_factor2`, `lr_rank_factor_a` | 25 | real | `1.0` each | `1.0` each | The setup computes rank × factor eigenvalues and keeps the best ones. |
| `lr_arnoldi_factor1`, `lr_arnoldi_factor2`, `lr_arnoldi_factor_a` | 26 | real | `2.0` each | `2.0` each | Arnoldi steps in a cycle, divided by the number of eigenvalues. |
| `lr_maxits1`, `lr_maxits2`, `lr_maxits_a` | 27 | integer | `10` each | `3` each | Maximum number of restarts (`TR`) or iterations (`SUB`). |
| `lr_block_size` | | integer | | `0` | [Block size](#low-rank-setup-with-blocks-of-vectors) of the setup. It is not in the `inputs` files. |

"For A" is an extra correction around the whole preconditioner. It is off by default.

### Inner iteration

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `inner_iteration` | 28 | `0`, `1` | `1` | `1` | Solve the Schur complement of the top level with a few FGMRES steps. The preconditioner then changes in every step, so the outer solver must be flexible. |
| `inner_iter_tol` | 29 | real | `1e-12` | `1e-02` | Tolerance of the inner FGMRES. |
| `inner_iter_maxits` | 30 | integer | `5` | `5` | Maximum number of inner steps. |

### Other lines

| Name | Line | Values | File | Default | Meaning |
|---|---|---|---|---|---|
| `npx, npy, npz` | 33 | integers | `1 1 2` | | Grid drivers: ranks in each direction. If the product is not the number of ranks, the real driver uses `1 np 1` and the complex one `1 1 np`. If the grid has too few points for this, it is split in the first of the directions y, z and x that has at least `np` points, and without one the driver stops. |
| `ndx, ndy, ndz` | 34 | integers | `4 4 2` | | Read by the real grid driver, without effect on the preconditioner. They must be multiples of `npx, npy, npz` and at most `nx, ny, nz`, otherwise the grid is split in one direction, by the rule for `npx, npy, npz`. |
| `print_level` | 35 | `0`, `1`, `2` | `1` | `1` | `1` prints the levels and every iteration, `2` also writes plots with gnuplot. The interfaces start with `0`. |

The C interface has three more names, which are lines 28 to 30 of `TESTS/hypre/inputs`:
`residual_correction`, `gs_option` and `b_smoother`. `global_precond` also accepts `PSLR`, which is
the same as `GEMSLR`.

## Column matching

The pivots of the ILU factorizations are the diagonal entries, so zero or tiny diagonal entries can
break them. Examples are circuits, chemical processes and LP bases. With `matching` the parallel GeMSLR first
permutes the columns of the whole matrix so that the product of the diagonal entries is as large as
possible. It works with every `global_precond`, and the solution is that of the original matrix.

| Value | Meaning |
|---|---|
| `0` | Default. Off. |
| `1` | Permute the columns. |
| `2` | Permute, and scale the rows and columns by powers of 2, so that the diagonal is about 1 and no entry is larger than about 1. |

Try `2` first. It helps many difficult matrices and makes a few worse, so compare the iterations
with and without it:

- Zero diagonal blocks (Stokes, mixed methods, KKT) usually gain a lot with `GEMSLR`. With `BJ` or
  `ESCHUR` on more than one rank they can get worse.
- Keep it off if the diagonal is already good.
- Use `1`, not `2`, for symmetric positive definite problems with large jumps in the coefficients.
  The scaling can cost many iterations there.
- Structurally singular matrices can get worse. With `print_level` 1 the setup prints how many rows
  were matched.

How to set it: `-matching 0|1|2` for the parallel drivers, `matching` in the interfaces, and in C++
`SetMatchingOption(kMatchingNo | kMatchingPermute | kMatchingScale)` or
`PARGEMSLR_IO_ADVANCED_MATCHING` in the parameter array.

Rank 0 computes the matching and needs the pattern and the absolute values of the whole matrix. The
sequential GeMSLR and CUDA builds do not have the option.

## ddPQ ordering

`ilu_perm_option` `DDPQ` is for matrices with zero or tiny diagonal entries. Each local ILU then
chooses different orders for its rows and columns, so that large entries become the pivots. The
factorization is an ILUT that works level by level, see [Methods](methods.md#ilu-factorizations).

- Try [`matching`](#column-matching) 2 first. It looks for large entries in the whole matrix, ddPQ only
  inside one local block. With `GEMSLR` ddPQ alone does not help matrices with a zero diagonal block
  (Stokes, KKT).
- Then try `DDPQ` together with `matching` 2. For circuits, chemical processes, optimal control and LP
  bases it often needs fewer iterations and less fill than `matching` 2 with `RCM`.
- Keep `RCM` if the diagonal is good. ddPQ then needs more iterations, most of all for one-dimensional
  problems.
- For drop tolerances below `1e-4` the supernodal ILU usually has less fill.

It works with `GEMSLR` and `BJ`, and with the ILUT values of `b_precond_top`, `b_precond_lower` and
`c_precond`. `ILUK`, `ESCHUR`, `ilu_supernodal` `ALWAYS`, `diag_shift` for complex matrices and modified
ILU return an error. With `ilu_supernodal` `AUTO` the row-based ILUT is used for every drop tolerance.

## Supernodal ILU

ILUT has two implementations: the row-based ILUT and a supernodal ILU with dense BLAS kernels.
The supernodal ILU is much faster at small drop tolerances, but it does not respect
`ilu_max_row_nnz`. Its ordering is AMD when the AMD factor is cheap and nested dissection
otherwise (METIS nested dissection in builds with ParMETIS).

| Value | Meaning |
|---|---|
| `AUTO` | Default. Use the supernodal ILU when the drop tolerance is below `ilu_supernodal_tol`, unless a cheap fill estimate shows that `ilu_max_row_nnz` is far too small for it. |
| `NEVER`, `ALWAYS` | Never or always use the supernodal ILU. |

| Setting | Default | Meaning |
|---|---|---|
| `ilu_supernodal_tol` | `1e-4` | Drop tolerance of the switch. |
| `ilu_supernodal_ratio` | `0.6` | How much fill counts as too much compared with `ilu_max_row_nnz`. `0` ignores `ilu_max_row_nnz`. |
| `ilu_supernodal_fallback` | off | Check the fill again after the ordering and use ILUT if `2*max_row_nnz + 1 < ratio*q`, where `q` is the average number of nonzeros per row of the complete factors. |

- Input files: an optional last line `<DEFAULT|AUTO|NEVER|ALWAYS> <tol> <ratio> [fallback]`.
  Negative numbers keep the defaults.
- Command line: `-ilu_supernodal auto|never|always`, `-ilu_supernodal_tol`,
  `-ilu_supernodal_ratio`, `-ilu_supernodal_fallback 0|1`.
- C++: `IluClass::SetSupernodalOption`, `SetSupernodalDroptol`, `SetSupernodalFillRatio`,
  `SetSupernodalFallback` and `GetSupernodalUsed`. GeMSLR has the same setters as
  `SetIluSupernodal...`, and `SetBIluSupernodal...` for the local GeMSLR.
- Environment: `PARGEMSLR_ILU_SUPERNODAL`, `PARGEMSLR_ILU_SUPERNODAL_TOL`,
  `PARGEMSLR_ILU_SUPERNODAL_FILL_RATIO` and `PARGEMSLR_ILU_SUPERNODAL_FALLBACK`.

Modified ILU and a permutation given by the user always use the row-based ILUT.

## Low-rank setup with blocks of vectors

By default the low-rank setup works with one vector at a time. With `lr_block_size` p > 1 the
parallel GeMSLR works with p vectors at a time, so the triangular solves have several right-hand
sides. The low-rank space, and so the number of iterations, can differ from the default.

- Start with 8. `0` and `1` are the default.
- Command line `-lr_block_size p`, C++ `SetLowRankBlockSize(p)` or `PARGEMSLR_IO_LR_BLOCK_SIZE` in
  the parameter array, and `lr_block_size` in the interfaces.
- Prefer `TR` for nonsymmetric matrices. The block version of `STD` keeps eigenvalues that have
  not converged.
- Levels with too few unknowns (`TR`, `STD`), the sequential GeMSLR and solves on the GPU ignore the option.
