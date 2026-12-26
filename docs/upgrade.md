# Upgrade from 1.0

Version 1.0 is still available as [v1.0.0](https://github.com/Hitenze/pargemslr/releases/tag/v1.0.0).

- [Build](#build)
- [Iteration counts](#iteration-counts)
- [Errors](#errors)
- [Options files](#options-files)
- [C++ programs](#c-programs)
- [hypre](#hypre)

## Build

Version 2.0 is built with CMake only. ParMETIS is no longer needed. This replaces editing `makefile.in`
and running `make` in three directories:

```bash
cmake -S . -B build -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel
```

| `makefile.in` | CMake | Default in 1.0 → 2.0 |
|---|---|---|
| `USING_OPENBLAS` | `-DPARGEMSLR_ENABLE_OPENBLAS=ON` | off |
| `USING_BLAS` | `-DPARGEMSLR_ENABLE_BLAS=ON` | off |
| `USING_OPENMP` | `-DPARGEMSLR_ENABLE_OPENMP=ON` | off |
| `USING_MKL`, `MKL_PATH` | `-DPARGEMSLR_ENABLE_MKL=ON`, MKL is found with `MKLROOT` | off. The MKL libraries are dynamic, `-DMKL_LINK=static` gives the static ones. |
| `USING_CUDA` | `-DPARGEMSLR_ENABLE_CUDA=ON` | off |
| `-gencode arch=compute_60,...` | `-DCMAKE_CUDA_ARCHITECTURES=60` | 60 → 86 |
| `-DPARGEMSLR_CUDA_VERSION=10` | not needed, CMake finds the version | |
| `DEBUG_MODE` | `-DPARGEMSLR_ENABLE_DEBUG_CHECKS=ON -DPARGEMSLR_ENABLE_DEBUG_MEMORY=ON` | on → off |
| `TIMING_MODE` | `-DPARGEMSLR_ENABLE_TIMING=OFF` to switch it off | on |
| `LAPACK_PATH`, `LIBLAPACK` | `-DCMAKE_PREFIX_PATH=<path>`, `-DBLA_VENDOR=<name>` | generic BLAS and LAPACK |
| `METIS_PATH` | `-DPARGEMSLR_ENABLE_PARMETIS=ON -DParMETIS_ROOT=<path>`, the ParMETIS directory without `build/Linux-x86_64` | needed → off |
| `HYPRE_PATH` | `-DPARGEMSLR_ENABLE_HYPRE=ON -DPARGEMSLR_HYPRE_PROVIDER=system -DHYPRE_DIR=<path>/lib/cmake/HYPRE`, needs hypre 3 installed with CMake | off |
| `MPICC`, `MPICPP` | `-DCMAKE_CXX_COMPILER=<compiler>`, MPI is found with `mpicxx` | |
| `FLAGS` | `-DCMAKE_CXX_FLAGS=<flags>` | `-O3 -g` → `-O3 -DNDEBUG` |
| `makefile.mac.in` | nothing, see [macOS](../BUILDING.md#macos) | |

| 1.0 | 2.0 |
|---|---|
| `ParGeMSLR/libpargemslr.a` | `build/ParGeMSLR/libpargemslr.a` |
| `ParGeMSLR/TESTS/parallel/*.ex`, `sequential/*.ex` | the same path below `build` |
| `ParGeMSLR/TESTS/hypre/ij` | the same path below `build` |
| `build.sh` | `cmake`, and `build_parmetis.sh` for ParMETIS alone |
| `buildhypre.sh` | `-DPARGEMSLR_ENABLE_HYPRE=ON` builds the bundled hypre |
| `buildtests.sh` | the drivers are built with the library, `-DBUILD_TESTING=OFF` leaves them out |
| `make clean`, `clean.sh` | delete `build` |

The drivers still read their files from the current directory, so start them from
`ParGeMSLR/TESTS/parallel` or `sequential`, see [Usage](usage.md#the-drivers).

A program with its own makefile can still include `ParGeMSLR/INC/pargemslr.hpp` and link
`build/ParGeMSLR/libpargemslr.a`. Compile it with the same `PARGEMSLR_...` definitions as the library, they
are in `build/ParGeMSLR/CMakeFiles/pargemslr.dir/flags.make`. With CMake that happens by itself, see
[Calling the library from C++](usage.md#calling-the-library-from-c).

## Iteration counts

The same matrix and options usually need a different number of iterations than in 1.0:

- The partitions come from the built-in partitioner. `PARGEMSLR_ENABLE_PARMETIS=ON` brings ParMETIS back.
- The RCM order of the local ILUs is different.
- With a drop tolerance below `1e-4`, ILUT can switch to a supernodal ILU. It does not respect
  `ilu_max_row_nnz`, so it can need more memory. `-ilu_supernodal never` keeps the ILUT of 1.0, see
  [Supernodal ILU](options.md#supernodal-ilu).
- At a restart FGMRES tests the true residual. In 1.0 it only used its estimate, which can be too small.
- With `BJILUT2` and `BJILUK2` the solve uses the low-rank correction of the last level, and `ESCHUR` uses
  `diag_shift`. In 1.0 they had no effect there.
- `lr_rank_a` alone turns on the low-rank correction of A. In 1.0 it had no full effect without
  `lr_rank_factor_a`, `lr_arnoldi_factor_a`, `lr_maxits_a` and `lr_tol_eig_a`.

## Errors

- The setup, the solve, the setters and the hypre functions return errors that 1.0 ignored. On several ranks
  the setup and FGMRES return the same error on all of them.
- The drivers stop with a nonzero exit code when a matrix or right-hand side cannot be read, or when the solver
  returns an error. They also stop when the options file is missing or wrong. In 1.0 they went on with the
  default options.
- Repeated entries in a matrix file are added up. Damaged files and symmetric files that are not square are
  errors.
- ILUT gives an empty or zero row a unit pivot. In 1.0 it stopped with an error.

## Options files

An `inputs` file of 1.0 still works. New are:

- an optional last line for the [supernodal ILU](options.md#supernodal-ilu), and the orderings `AMD`, `ND` and
  [`DDPQ`](options.md#ddpq-ordering);
- the options `-lr_block_size`, `-matching` and `-ilu_supernodal` on the
  [command line](usage.md#command-line);
- the environment variables `PARGEMSLR_ILU_SUPERNODAL`, `_TOL`, `_FILL_RATIO` and `_FALLBACK`, which set the
  defaults of the supernodal ILU.

## C++ programs

- Without `SetWithParameterArray` the options have other defaults, now the same as in the parameter array:

  | Option | 1.0 | 2.0 |
  |---|---|---|
  | Preconditioner | GeMSLR | block Jacobi |
  | Low-rank ranks, first and other levels | 50, 20 | 100, 50 |
  | Ordering of the local ILUs | RCM | AMD |
  | FGMRES tolerance, iterations | `1e-8`, 200 | `1e-6`, 100 |

  The solver also prints its progress. `SetPrintOption(0)` turns that off, as in 1.0.
- Options cannot be changed on an object that is set up. The setter returns an
  error and the old value stays. `Clear` makes changes possible, but drops the matrix and the other options.
- A copied preconditioner has all options of the original. In 1.0 the ILU and low-rank options went back to
  the defaults.
- A second `PargemslrInitMpi` returns an error and keeps the first communicator. In 1.0 it took the new one. Call
  `PargemslrFinalizeMpi` in between.
- `BlockJacobiClass` frees its own local preconditioner with `delete`, so create it with `new`.

## hypre

- The `HYPRE_GEMSLR...` functions work as before. Their files moved from `TESTS/hypre` to
  `INTERFACES/hypre`, and C programs can use `HYPRE_pargemslr.h`. See
  [Interfaces](../ParGeMSLR/INTERFACES/README.md).
- The setup returns an error for repeated entries and for empty rows.
- The low-level `hypre_Pargemslr...` functions have new arguments: the number of nonzeros when a matrix is
  created, and the memory location of the vectors in the setup and the solve.
