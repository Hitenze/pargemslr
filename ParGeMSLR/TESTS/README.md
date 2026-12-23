# Tests

## With CMake

```bash
cd build && ctest --output-on-failure
```

`ctest` runs unit checks and solves a 16 × 16 × 16 problem on 1, 2 and 4 ranks. For each solve it
checks the exit code, the residual, a residual computed again from the solution, the error and the
number of iterations. Builds with OpenMP, CUDA, hypre, MFEM or PETSc add their own tests.

Open MPI refuses to start more ranks than cores. On a small computer configure with
`-DMPIEXEC_PREFLAGS=--oversubscribe`.

## With the makefiles

From the repository root:

| Command | Runs |
|---|---|
| `make smoke-test` or `make test` | Builds the CPU library and runs the unit checks and a sequential and a parallel solve. |
| `make standard-test` | Repeats the smoke test with different numbers of ranks and threads, twice each, and compares the residuals and the solutions with a one-rank run. |
| `PARGEMSLR_TEST_CUDA=1 CUDA_ARCH=86 CUDA_VERSION=11 make smoke-test` | Adds the CUDA tests. |

The tolerance is `1e-10` for the residual and the error, with at most 100 iterations and restart 40.
Set `MPIRUN_RANK_FLAG=<flag>` if the MPI launcher does not use `-np`. `standard-test` needs such a
flag.

The hypre `ij` driver has its own [README](hypre/README).

## Rules for the standard test

- Do not relax a tolerance to make a case pass without finding the numerical reason.
- A `nan`, an `inf`, a missing residual, error or iteration count, and a nonzero exit code are
  failures.
- Compare repeated runs with the same ranks and threads to high precision, including the solution.
- Compare other ranks, OpenMP and CUDA with the one-rank CPU run.
- Set the BLAS threads explicitly, so that the results can be reproduced.
- With OpenMP the log must show the requested number of threads.
- Keep large matrices out of the default tests. Add them as separate regression or nightly cases.
