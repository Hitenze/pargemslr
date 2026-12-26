# ILU factorizations

The B blocks and the last level are factored by `IluClass`, which has a row-based ILUT, an ILU with
levels of fill, and a supernodal ILU. All of them compute

$$
A \approx (I + L)(D + U)
$$

with a strictly lower triangular $L$, a diagonal $D$ and a strictly upper triangular $U$. The class
stores the inverse of $D$.

## ILUT

ILUT computes one row of $L$ and $U$ at a time. For row $i$ let $\tau_i$ be the drop tolerance times
the mean absolute value of the entries of the row in $A$.

1. Eliminate the entries of the row to the left of the diagonal, from left to right, with the rows
   of $U$ that are complete.
2. Drop fill-in that is smaller than $\tau_i$.
3. Keep the `ilu_max_row_nnz` largest entries of the row of $L$ and the same number of the row of
   $U$.

The drop tolerance controls the accuracy, and `ilu_max_row_nnz` limits the memory. Set the limit
large enough that the tolerance decides, otherwise a smaller tolerance has no effect. The drivers
print the nonzeros of the factors of each level.

Pivots with an absolute value below `1e-6` are replaced by `1e-6` with a warning. For complex
matrices `diag_shift 1` adds an imaginary shift to the diagonal while the factorization runs, which
keeps the pivots of indefinite problems away from zero.

## ILUK

ILUK keeps the fill-in up to a level. Entries of $A$ have level 0, and fill-in created from two
entries with levels $p$ and $q$ has level $p + q + 1$. The options `ilu_lfil_b` and `ilu_lfil_c` are
the largest level that is kept, and level 0 is the pattern of $A$. The pattern does not depend on
the values of the matrix.

Select it with `b_precond_top ILUK`, `b_precond_lower ILUK` and `c_precond ILUK` or `BJILUK`.

## Supernodal ILU

At small drop tolerances the rows of the factors have hundreds of nonzeros, and neighboring rows
have nearly the same pattern. The supernodal ILU stores groups of such rows as dense blocks and
computes with BLAS 3.

1. **Ordering:** AMD if the complete factors with that ordering are cheap, nested dissection
   otherwise.
2. **Symbolic factorization:** elimination tree, column counts and supernodes. Small supernodes are
   merged, which adds some zeros to the blocks and makes them larger.
3. **Numerical factorization:** a multifrontal LU without pivoting. After the elimination of a
   supernode a row of $L$ is dropped when all its entries are below the tolerance of the row, and a
   column of $U$ when each of its entries is below the tolerance of its row.

Dropping whole rows and columns keeps the blocks dense. The entries of the pattern of $A$ are always
kept. The number of nonzeros per row has no limit, so the memory depends on the drop tolerance
alone.

By default (`AUTO`) the switch happens below the drop tolerance `1e-4`:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
sed 's/^ 1e-03 1e-03 1e-03 1e-03   16/ 1e-06 1e-06 1e-06 1e-06   16/' inputs > inputs_1e-6
echo "1
32 32 32  0.0  0.01 -0.01 0.0" > one_problem
for option in never auto; do
  mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex \
    -lapfile one_problem -fromfile inputs_1e-6 -tol 1e-8 -ilu_supernodal $option \
    | grep -E "Number of iterations|^Fill level"
done
```

<!-- output -->
```text
Fill level: ILU: 9.780000; Low-rank: 2.035129; Total: 11.820000
	Number of iterations: 4
Fill level: ILU: 5.740000; Low-rank: 2.035129; Total: 7.780000
	Number of iterations: 4
```

On this problem the supernodal ILU gives the same number of iterations with less fill, because it
chooses a better ordering for large fill. [Options](/guide/options/#supernodal-ilu) describes the
settings.

## Orderings

`ilu_perm_option` is the ordering of the unknowns in each subdomain before ILUT and ILUK.

| Value | Ordering |
|---|---|
| `NO` | order of the matrix |
| `RCM` | reverse Cuthill-McKee, a small bandwidth. A good choice for moderate fill. |
| `AMD` | approximate minimum degree, less fill for accurate factorizations |
| `ND` | nested dissection |
| `DDPQ` | different orders of the rows and columns, chosen during the factorization, see [below](#ddpq) |

The supernodal ILU uses its own ordering, except when the user gives a permutation. Then the
row-based ILUT is used.

## Pivots

With the orderings `NO`, `RCM`, `AMD` and `ND` the pivots are the diagonal entries. A zero or tiny
pivot gives large entries in the factors, and in the worst case Inf or NaN. [Column matching](/methods/matching/) moves large entries to the
diagonal before the partition and the factorizations.

## ddPQ

With the ddPQ ordering (Saad, 2005) the pivots can lie off the diagonal. The columns are first scaled by
powers of two. Then every row proposes its largest entry $a_{ij}$ as a pivot. Rows whose ratio
$|a_{ij}|/\|a_{i*}\|_1$ is below a tenth of the largest one are left out, and the others are visited in the
order of

$$
\frac{|a_{ij}|}{\|a_{i*}\|_1\, \mathrm{nnz}(a_{i*})},
$$

so rows with a dominant entry and few nonzeros come first. A row is accepted if its pivot column is
free and the pivot still dominates the entries in the columns that are already taken. The accepted
rows and columns come first:

$$
P A Q^T = \begin{pmatrix} B & F \\ E & C \end{pmatrix},
$$

and the scaled $B$ is close to diagonally dominant. ParGeMSLR orders $B$ with AMD, factors it with ILUT, and
does the same with the Schur complement $C - E B^{-1} F$, as in ARMS (Saad and Suchomel, 2002). Small
fill-in of the Schur complement is dropped as in the factors. When the Schur complement is small, or
when few rows are accepted, it is factored with column pivoting. All levels together are one factorization $A(p,q) \approx L U$.

[Options](/guide/options/#ddpq-ordering) says when to use it.

<References :entries="['saad-1994', 'saad-2003', 'li-shao-2011', 'duff-reid-1983', 'liu-1992', 'liu-1986', 'gilbert-ng-peyton-1994', 'ashcraft-grimes-1989', 'cuthill-mckee-1969', 'amestoy-davis-duff-1996', 'saad-2005', 'saad-suchomel-2002']" />
