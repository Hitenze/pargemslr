# Flexible GMRES

`FlexGmresClass` is the solver of the drivers and of C++ programs. It is GMRES with right
preconditioning, where the preconditioner can be different in every step. GeMSLR with an [inner
iteration](/methods/gemslr/#inner-iteration) needs this.

## Algorithm

A cycle starts with $r_0 = b - A x_0$ and $v_1 = r_0 / \|r_0\|_2$. Step $j$ computes

$$
z_j = M_j^{-1} v_j, \qquad w = A z_j,
$$

orthogonalizes $w$ against $v_1, \dots, v_j$ with modified Gram-Schmidt, and normalizes it to
$v_{j+1}$. With $Z_m = (z_1, \dots, z_m)$ this gives $A Z_m = V_{m+1} \bar H_m$. The new solution is

$$
x_m = x_0 + Z_m y_m, \qquad y_m = \arg\min_y \left\| \, \|r_0\|_2 e_1 - \bar H_m y \right\|_2 .
$$

Among all vectors in $x_0 + \operatorname{span}\{z_1, \dots, z_m\}$ this one has the smallest
residual. After `kdim` steps the method restarts with $x_0 = x_m$.

The solver keeps the vectors $v_j$ and also the $z_j$, so it needs memory for about $2 \cdot$ `kdim`
vectors.

## Stopping

The iteration stops when

$$
\|b - A x_j\|_2 \le \texttt{tol} \cdot \|b\|_2,
$$

or, with `absolute_tol 1`, when $\|b - A x_j\|_2 \le$ `tol`. Within a cycle the residual norm comes
from the least-squares problem. At the end of each cycle it is computed again from $x$. If the
tolerance is not reached after `maxits` steps, the solver returns the current solution.

`Solve` returns `PARGEMSLR_SUCCESS` in both cases. It converged if the relative residual is at most
`tol`, or, with `absolute_tol 1`, if the relative residual times $\|b\|_2$ is:

```cpp
solver.Solve(x, b);
double relres = solver.GetFinalRelativeResidual();
int    its    = solver.GetNumberIterations();
```

`GetRelativeResidual` returns the whole history. `x` contains the initial guess. A zero right-hand
side gives `x = 0`.

## Options

| Option | C++ |
|---|---|
| `kdim` | `SetKrylovSubspaceDimension` |
| `maxits` | `SetMaxNumberIterations` |
| `tol` | `SetTolerance` |
| `absolute_tol` | `SetAbsoluteTol` |

[Options](/guide/options/#fgmres) has the defaults.

The hypre, MFEM and PETSc [interfaces](/interfaces/) use the flexible GMRES of the host library, so
set these options there.

<References :entries="['saad-1993', 'saad-schultz-1986', 'saad-2003']" />
