# Interfaces to hypre, MFEM and PETSc

ParGeMSLR can be the preconditioner of a hypre, MFEM or PETSc program.

| Library | Files | Use |
| --- | --- | --- |
| any (C) | `INC/pargemslr_c.h` | `PargemslrSolverCreate`, `Setup`, `Apply` |
| hypre | `hypre/HYPRE_pargemslr.h` | `HYPRE_GEMSLRSetup` and `HYPRE_GEMSLRSolve` with a flexible hypre solver |
| MFEM | `mfem/pargemslr_mfem.hpp` | `pargemslr::MfemPreconditioner`, an `mfem::HypreSolver` |
| PETSc | `petsc/pcpargemslr.h` | `-pc_type pargemslr` |

All of them use the C interface. It copies the local rows of the matrix (a diagonal and an off-diagonal CSR
block), so the matrix can change or be freed after the setup. The MFEM interface uses the hypre one, because the
parallel matrix of MFEM is a hypre matrix.

Each directory has a small example. `TESTS/interface` compares each interface with the C++ classes: same
preconditioner and same number of FGMRES iterations.

## Build

```bash
cmake -S . -B build-interfaces -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_HYPRE=ON -DPARGEMSLR_HYPRE_PROVIDER=system -DHYPRE_DIR=<hypre>/lib/cmake/HYPRE \
  -DPARGEMSLR_ENABLE_MFEM=ON -DMFEM_DIR=<mfem>/lib/cmake/mfem \
  -DPARGEMSLR_ENABLE_PETSC=ON
cmake --build build-interfaces --parallel
cmake --install build-interfaces --prefix <prefix>
```

- Each library can be enabled alone, but MFEM needs hypre. MFEM and PETSc must use the same hypre as ParGeMSLR.
- PETSc is found with pkg-config: set `PKG_CONFIG_PATH=$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig`.
- For production runs add `-DPARGEMSLR_ENABLE_TIMING=OFF`. The timers call `MPI_Barrier` in every solve.
- The install has the libraries and the headers of the interfaces, not the C++ classes. A CMake project uses it with
  `find_package(ParGeMSLR)` and the targets `ParGeMSLR::pargemslr`, `ParGeMSLR::hypre_interface`,
  `ParGeMSLR::mfem_interface` and `ParGeMSLR::petsc_interface`.

## Options

The options have the same names in all interfaces. [Options](../../docs/options.md) explains them, and
`PargemslrOptionGetDescription` and the `-help` of PETSc list them.

| Interface | Set an option | Read a file |
| --- | --- | --- |
| C | `PargemslrSolverSetOption(solver, "ilu_droptol", "1e-3")` | `PargemslrSolverSetOptionsFromFile` |
| hypre | `HYPRE_GEMSLRSetOption(solver, "ilu_droptol", "1e-3")` | `HYPRE_GEMSLRSetOptionsFromFile` |
| MFEM | `precond.SetOption("ilu_droptol", 1e-3)` | `precond.SetOptionsFromFile` |
| PETSc | `-pc_pargemslr_ilu_droptol 1e-3` or `PCParGeMSLRSetOption` | `-pc_pargemslr_options_file` |

The files can have the format of `TESTS/parallel/inputs` (its FGMRES lines are ignored) or `TESTS/hypre/inputs`.
The defaults are those of the library: block Jacobi with ILUT (`global_precond BJ`). For GeMSLR set at least
`global_precond GEMSLR`, and usually `use_global_partition 1`.

With `global_precond` GEMSLR or ESCHUR the Schur complement is solved with an inner FGMRES, so the preconditioner is
not a fixed linear operator. Use a flexible solver (`-ksp_type fgmres`, `HYPRE_ParCSRFlexGMRES`, `FGMRESSolver`), or
set `inner_iteration 0`.

## hypre

```c
HYPRE_GEMSLRCreateDefault(&precond);
HYPRE_GEMSLRSetOption(precond, "global_precond", "GEMSLR");
HYPRE_ParCSRFlexGMRESSetPrecond(solver, HYPRE_GEMSLRSolve, HYPRE_GEMSLRSetup, precond);
```

`HYPRE_GEMSLRCreate` and `HYPRE_GEMSLRCreateFromFile` work as before: the first reads `./inputs` if it exists.
`HYPRE_InitGemslr` is optional on a CPU. 32-bit, mixed and 64-bit integer builds of hypre work, but the local matrix
must fit in 32-bit indices.

## MFEM

```cpp
pargemslr::MfemPreconditioner precond;
precond.SetOption("global_precond", "GEMSLR");
FGMRESSolver solver(MPI_COMM_WORLD);
solver.SetPreconditioner(precond);
solver.SetOperator(A);   // HypreParMatrix
```

## PETSc

Call `PCParGeMSLRRegister()` after `PetscInitialize`, or load the library in a program that does not know ParGeMSLR:

```bash
./program -dll_append <prefix>/lib/libpargemslr_petsc.so -ksp_type fgmres \
  -pc_type pargemslr -pc_pargemslr_global_precond GEMSLR -pc_pargemslr_use_global_partition 1
```

AIJ matrices are used directly, other types are converted to AIJ. Real and complex PETSc builds work, with 32-bit or
64-bit indices. If the ILU overflows, `KSPSolve` ends with `KSP_DIVERGED_PC_FAILED`.

## Errors and limits

- The setup returns the same error on all ranks: invalid matrix (duplicate entries, empty row, Inf or NaN), or a
  preconditioner with Inf or NaN. The last one is found with one extra solve at the end of the setup. The option
  [`matching`](../../docs/options.md#column-matching) often helps then.
- All ranks must set the same options, otherwise the setup returns an error. The print level is the one of rank 0.
- The setup uses a fixed random seed. The same matrix, options and ranks give the same preconditioner.
- Different solvers can use different communicators, also on a part of the ranks.
- A new setup starts from scratch, it does not reuse the partition of an earlier matrix with the same pattern.
- If memory allocation fails, the library still ends the program.
- The CUDA code paths of the hypre interface were kept but not tested in this version. The PETSc interface uses the
  host only.
