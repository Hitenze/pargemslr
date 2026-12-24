---
name: use-pargemslr
description: Build ParGeMSLR and use it to solve sparse linear systems in parallel, from its drivers with a Matrix Market file, from C++, from C, or as a preconditioner in hypre, MFEM and PETSc. Use when a task mentions ParGeMSLR, GeMSLR, pcpargemslr or HYPRE_GEMSLR, or needs a multilevel Schur complement low-rank preconditioner.
license: LGPL-2.1
---

# Use ParGeMSLR

Paths are relative to the root of the ParGeMSLR repository. For options and convergence problems
use the `tune-pargemslr` skill.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel 4
cd build && ctest --output-on-failure
```

- Set both `PARGEMSLR` options. The defaults are the generic BLAS and slow dense kernels.
- Use a single-threaded OpenBLAS (`libopenblas-serial-dev` on Ubuntu).
- METIS and ParMETIS are not needed.
- Open MPI may refuse to run more ranks than cores: add `--oversubscribe` to `mpirun`, and
  `-DMPIEXEC_PREFLAGS=--oversubscribe` to CMake for `ctest`. As root, for example in a container, it
  also needs `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` in the environment.
- Read `BUILDING.md` for MKL, OpenMP, CUDA and macOS. There are no makefiles since version 2.0;
  `docs/upgrade.md` has the CMake option for each variable of the old `makefile.in`.

## Pick the way in

| Situation | Use | Read |
|---|---|---|
| Solve a matrix from a file, or compare options | a driver | `docs/usage.md`, "The drivers" |
| New C++ program | the classes | `docs/usage.md`, "Calling the library from C++" |
| PETSc program | `-pc_type pargemslr` | `ParGeMSLR/INTERFACES/README.md` |
| hypre or MFEM program | `HYPRE_GEMSLR...`, `pargemslr::MfemPreconditioner` | `ParGeMSLR/INTERFACES/README.md` |
| C program | `ParGeMSLR/INC/pargemslr_c.h` | `ParGeMSLR/INTERFACES/README.md` |
| C++, with a very large file or a matrix that is already distributed | `ReadFromSingleMMFileParallel`, `ReadFromDistributedCSR` | `docs/usage.md`, "Large and distributed matrices" |

Each interface has a complete example next to it, for example
`ParGeMSLR/INTERFACES/petsc/example_petsc.cpp`.

## Solve a Matrix Market file

```bash
cd ParGeMSLR/TESTS/parallel
printf '1\n/path/to/A.mtx\n0 .\n' > my_matfile      # one matrix, right-hand side made by the driver
mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_gen_gemslr_par.ex \
  -matfile my_matfile -fromfile inputs -tol 1e-8
```

Use `1 /path/to/b.mtx` instead of `0 .` for a right-hand side from a file. It must be an n × 1
matrix in `coordinate` format; `array` format is not supported. Use `driver_gen_gemslrz_par.ex` for
complex matrices. To keep the repository clean, copy `inputs` and run from another directory.

## Check the result

- `Error reading matrix file ...`, `Error reading vector file ...` or `Matrix file error`: a file was
  not found, damaged or of the wrong size. The driver stops with a nonzero exit code.
- `Can't open file.` or `Error in inputs format at line ...` without such an error: some or all
  options were not read, and most drivers go on with the library defaults. Fix the file first.
- Converged means that the last relative residual in the iteration history is below the tolerance.
  Reaching `maxits` is not an error for the drivers, and they still print a result.
- The general drivers print `Final rel res` with six decimals, so `0.000000` says little. Read the
  iteration history.
- For your own program compute `||b - Ax|| / ||b||` once. The example in `docs/usage.md` does it.

## Common mistakes

- **C++ setters before the parameter array.** `SetWithParameterArray` sets every option, so call it before
  single setters. The setters alone also work, the other options then have the defaults of
  `docs/options.md`.
- **C++ with other defaults.** The library does not start with the values of `inputs`. When you
  move tuned options to C++, set all of them. `docs/usage.md` has a table of the main ones.
- **No GeMSLR in an interface.** The interfaces start with block Jacobi. Set `global_precond` to
  `GEMSLR`, and usually `use_global_partition` to `1`.
- **A solver that is not flexible.** With GEMSLR or ESCHUR use FGMRES: `-ksp_type fgmres`,
  `HYPRE_ParCSRFlexGMRES`, `FGMRESSolver`. Otherwise set `inner_iteration` to `0`.
- **Destroy order.** The ParGeMSLR objects must be destroyed before `PargemslrFinalize` or
  `MPI_Finalize`.
- **Timing.** `-DPARGEMSLR_ENABLE_TIMING=OFF` for production runs. The timers synchronize the
  ranks.
