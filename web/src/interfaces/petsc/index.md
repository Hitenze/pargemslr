# PETSc interface

`libpargemslr_petsc` adds the preconditioner type `pargemslr` to PETSc. Its options are PETSc
options with the prefix `-pc_pargemslr_`. The solver has the options of PETSc, such as `-ksp_rtol`,
`-ksp_max_it` and `-ksp_gmres_restart`.

## In your program

Call `PCParGeMSLRRegister` once after `PetscInitialize`. Then the type works like those of PETSc, in
the code or on the command line:

<!-- api: INTERFACES/petsc/example_petsc.cpp -->
```cpp
PetscCall(KSPSetOperators(ksp, A, A));
PetscCall(KSPGetPC(ksp, &pc));
PetscCall(PCSetType(pc, PCPARGEMSLR));
PetscCall(PCParGeMSLRSetOption(pc, "ilu_droptol", "1e-3"));
PetscCall(KSPSetFromOptions(ksp));
PetscCall(KSPSolve(ksp, b, x));
```

Options on the command line win over those of the code. For GeMSLR add for example

```text
-ksp_type fgmres -pc_type pargemslr -pc_pargemslr_global_precond GEMSLR
-pc_pargemslr_use_global_partition 1 -pc_pargemslr_ncomp_global 32
```

`-help` lists all options with their values, and `-ksp_view` prints the main ones and the size of
the preconditioner. The options file `-pc_pargemslr_options_file` is read before the other options.

## In a program that you cannot change

PETSc can load the library at run time. No code changes are needed:

```bash
./program -dll_append <prefix>/lib/libpargemslr_petsc.so -ksp_type fgmres -pc_type pargemslr
```

## Run the example

[`example_petsc.cpp`](ParGeMSLR/INTERFACES/petsc/example_petsc.cpp) solves a convection-diffusion
problem on a cube with finite differences.

<!-- run: petsc -->
```bash
cd build-interfaces/ParGeMSLR/INTERFACES/petsc
mpirun -np 4 ./example_petsc -n 40
mpirun -np 4 ./example_petsc -n 40 -pc_pargemslr_global_precond GEMSLR \
  -pc_pargemslr_use_global_partition 1 -pc_pargemslr_ncomp_global 32
```

<!-- output -->
```text
Iterations 30, residual norm 1.465e-09
Iterations 9, residual norm 8.388e-11
```

The first run uses block Jacobi, the default. `build-interfaces` is the build of
[Interfaces](/interfaces/#build).

::: details example_petsc.cpp
<<< @/ParGeMSLR/INTERFACES/petsc/example_petsc.cpp
:::

## Functions

<!-- api: INTERFACES/petsc/pcpargemslr.h -->
```c
PETSC_EXTERN PetscErrorCode PCParGeMSLRRegister(void);
PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOption(PC pc, const char name[], const char value[]);
PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOptionsFromFile(PC pc, const char filename[]);
```

- The preconditioner is built from the third argument of `KSPSetOperators`, `Pmat`. AIJ matrices are
  used directly, other types are converted.
- When the matrix changes, PETSc builds the preconditioner again with the same options.
- If the preconditioner has Inf or NaN, `KSPSolve` ends with `KSP_DIVERGED_PC_FAILED`. With
  `-ksp_error_if_not_converged` the program stops.
- Real and complex PETSc builds work in single and double precision, with 32-bit or 64-bit indices.
  The local matrix must fit in 32-bit indices.
