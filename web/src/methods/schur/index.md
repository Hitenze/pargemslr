# Block Jacobi and ESCHUR

Both methods keep the rows of the matrix on their ranks. They take the partition of the top level from
the input, while [GeMSLR](/methods/gemslr/) can compute its own.

## Block Jacobi

`global_precond BJ` drops the entries that couple different ranks and solves with the diagonal block
of each rank. The solver of the block is the option `b_precond_top`: an ILUT, an ILUK or a local
GeMSLR. Neither the setup of the blocks nor the solve needs communication.

The number of iterations grows with the number of ranks, because more couplings are dropped. Block
Jacobi works well for diagonally dominant problems and a moderate number of ranks. It is also the
result of `GEMSLR` and `ESCHUR` with one level.

A [correction of A](/methods/low-rank/#correction-of-a) can be added with `lr_rank_a`:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex \
  -fromfile inputs_bj_ilu -tol 1e-8 | grep "Number of iterations"
```

<!-- output -->
```text
	Number of iterations: 20
	Number of iterations: 31
	Number of iterations: 308
```

The three problems have the shifts 0, 0.1 and 0.2. GeMSLR with the options of `inputs` needs 8, 24
and 35 iterations.

## ESCHUR

`global_precond ESCHUR` forms the Schur complement of the top level. Each rank orders its unknowns
so that those without a coupling to other ranks come first:

$$
A_i = \begin{pmatrix} B_i & F_i \\ E_i & C_i \end{pmatrix} .
$$

A partial ILUT eliminates the interior unknowns and stops there. It gives

$$
\begin{pmatrix} B_i & F_i \\ E_i & C_i \end{pmatrix} \approx
\begin{pmatrix} L_i & \\ E_i U_i^{-1} & I \end{pmatrix}
\begin{pmatrix} U_i & L_i^{-1} F_i \\ & S_i \end{pmatrix}, \qquad
S_i \approx C_i - E_i B_i^{-1} F_i .
$$

The local matrices $S_i$ and the couplings between the ranks make up the sparse global Schur
complement $S$. The levels below are those of GeMSLR for the interface matrix $C$ of $A$, with the
options `ncomp_global` and `nlev_global`. They precondition $S$, together with a low-rank correction
that is computed with $S$. With `inner_iteration 1` an inner FGMRES solves with $S$. The solve with $A$ is

```text
x_I = L⁻¹ b_I
x_E = S⁻¹ (b_E − (E U⁻¹) x_I)
x_I = U⁻¹ (x_I − (L⁻¹ F) x_E)
```

$E_i U_i^{-1}$ and $L_i^{-1} F_i$ are stored as sparse matrices, so each application needs one solve
with $L_i$ and one with $U_i$. The partial ILUT has its own options:

| Option | Entries |
|---|---|
| `ilu_droptol_b`, `ilu_max_row_nnz_b` | $L_i$ and $U_i$ |
| `ilu_droptol_ef` | $E_i U_i^{-1}$ and $L_i^{-1} F_i$ |
| `ilu_droptol_s`, `ilu_max_row_nnz_s` | $S_i$ |

The quality of $S$ depends on the drop tolerances, and entries that are lost there cannot be
recovered by the levels below. If `ESCHUR` converges slowly, first reduce `ilu_droptol_ef` and
`ilu_droptol_s`.

With one rank, or with `global_solve MUL`, the preconditioner is `GEMSLR`. When the ranks are not
coupled at all, it is block Jacobi. When a rank has no interior unknowns, it is `GEMSLR` with a
global partition.

## Comparison

| | `BJ` | `ESCHUR` | `GEMSLR` |
|---|---|---|---|
| Top level | rows of the input | rows of the input | global partition, or rows of the input |
| Schur complement | none | formed, sparse | implicit |
| Low-rank correction | of $A$ | of $S$ and of the levels below | of every level |
| Iterations, shift 0.1 | 190 | 50 | 24 |

The iterations are for the second problem of `lapfile_real` with 4 ranks, the options of `inputs`
and tolerance `1e-8`. The table in [Options](/guide/options/#where-to-start) has more problems.

<References :entries="['xu-et-al-2022', 'saad-1994']" />
