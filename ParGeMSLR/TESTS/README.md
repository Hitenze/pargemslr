# Tests

```bash
cd build && ctest --output-on-failure
```

`ctest` runs unit checks and solves a 16 × 16 × 16 problem on 1, 2 and 4 ranks. For each solve it
checks the exit code, the residual, a residual computed again from the solution, the error and the
number of iterations. Builds with OpenMP, CUDA, hypre, MFEM or PETSc add their own tests.

`ctest -R compare_solutions` solves the problem twice for each number of ranks and threads. A repeated
run must give the same solution to `1e-12` in the same number of iterations. All runs must give the solution
of one rank and one thread to `1e-10`, with at most one iteration more or less.

- Open MPI refuses to start more ranks than cores. On a small computer configure with
  `-DMPIEXEC_PREFLAGS=--oversubscribe`.
- Before a release also run the tests of a build with `-DPARGEMSLR_ENABLE_DEBUG_CHECKS=ON` and
  `-DPARGEMSLR_ENABLE_DEBUG_MEMORY=ON`.

GitHub runs `ctest` for every pull request, on Linux and macOS with different build options, see
[`tests.yml`](../../.github/workflows/tests.yml).

The hypre `ij` driver has its own [README](hypre/README).

## Rules

- Do not relax a tolerance to make a case pass without finding the numerical reason.
- A `nan`, an `inf`, a missing residual, error or iteration count, and a nonzero exit code are
  failures.
- Set the BLAS threads explicitly, so that the results can be reproduced.
- With OpenMP the log must show the requested number of threads.
- Keep large matrices out of the default tests. Add them as separate regression or nightly cases.
