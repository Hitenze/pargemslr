# Column matching

The ILU factorizations do not exchange rows, so they need a good diagonal. Circuits, chemical
processes, mixed finite elements and linear programs often have zeros there. Column matching
permutes the columns of the matrix so that large entries come to the diagonal, and can scale the
matrix as well.

## The problem

The matching is the permutation $\pi$ that maximizes the product of the diagonal entries,

$$
\max_\pi \prod_{i=1}^{n} |a_{i,\pi(i)}| .
$$

With the costs $c_{ij} = \log_2 \max_k |a_{ik}| - \log_2 |a_{ij}| \ge 0$ it is a linear assignment
problem: choose one entry in each row and column with the smallest sum of costs. The algorithm finds
shortest augmenting paths and keeps dual variables $u_i$ and $v_j$ with

$$
u_i + v_j \le c_{ij}, \qquad u_i + v_j = c_{ij} \text{ for the matched entries.}
$$

The duals give scaling factors $r_i = 2^{u_i} / \max_k |a_{ik}|$ and $s_j = 2^{v_j}$. In the matrix
$r_i a_{ij} s_j$ all matched entries have absolute value 1 and no entry is larger than 1.

## What the solver does

With `matching 1` GeMSLR builds its preconditioner for $A Q$, where $Q$ is the column permutation.
With `matching 2` it uses $D_r A D_c Q$. The scaling factors are rounded to powers of 2, so the
scaling has no rounding errors. The matched entries are then between ½ and 2, and all entries at
most 2.

The matching is inside the preconditioner: FGMRES works with the original matrix, and the residual
and the solution are those of the original system. The class permutes and scales the vectors in each
application.

The pattern and the absolute values of the matrix are gathered on rank 0, which computes the
matching. The rest of the setup is parallel. If the matrix is structurally singular, the unmatched
rows and columns are paired at the end, and the setup prints the number of matched rows.

## An example

`gr_30_30` has the diagonal 8 and off-diagonal entries −1. This script moves its columns by one
position. The new diagonal has the entries −1 and 30 zeros, and the solver fails without matching:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
awk '/^%%/ {print "%%MatrixMarket matrix coordinate real general"; next} /^%/ {next}
     !n {n = $1; print n, n, 2 * $3 - n; next}
     {print $1, $2 % n + 1, $3; if($1 != $2) print $2, $1 % n + 1, $3}' \
  Matrices/gr_30_30.mtx > shifted.mtx
printf "1\nshifted.mtx\n0 .\n" > shifted
for matching in 0 1; do
  mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_gen_gemslr_par.ex \
    -matfile shifted -maxits 200 -matching $matching | grep -E "Number of iterations|matched"
done
```

<!-- output -->
```text
	Number of iterations: 200
Column matching: 900 of 900 rows matched, 900 columns moved
	Number of iterations: 2
```

[Options](/guide/options/#column-matching) says for which problems to use it.

<References :entries="['duff-koster-1999', 'duff-koster-2001', 'jonker-volgenant-1987', 'li-demmel-2003']" />
