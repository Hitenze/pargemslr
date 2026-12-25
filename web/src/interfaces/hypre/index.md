# hypre interface

`HYPRE_pargemslr.h` makes GeMSLR a hypre preconditioner for `HYPRE_ParCSRMatrix`. Its setup and
solve functions have the signature that the hypre Krylov solvers expect.

## Use it in a program

<!-- api: INTERFACES/hypre/example_hypre.c -->
```c
HYPRE_ParCSRFlexGMRESCreate(MPI_COMM_WORLD, &solver);
HYPRE_ParCSRFlexGMRESSetKDim(solver, 50);
HYPRE_ParCSRFlexGMRESSetMaxIter(solver, 500);
HYPRE_ParCSRFlexGMRESSetTol(solver, 1e-8);
HYPRE_ParCSRFlexGMRESSetPrecond(solver, HYPRE_GEMSLRSolve, HYPRE_GEMSLRSetup, precond);
HYPRE_ParCSRFlexGMRESSetup(solver, A, b, x);
HYPRE_ParCSRFlexGMRESSolve(solver, A, b, x);
```

`precond` comes from `HYPRE_GEMSLRCreateDefault`, and its options are set by name.
`HYPRE_ParCSRFlexGMRESSetup` builds the preconditioner. For GeMSLR on a system that is hard for
block Jacobi:

```c
HYPRE_GEMSLRCreateDefault(&precond);
HYPRE_GEMSLRSetOption(precond, "global_precond", "GEMSLR");
HYPRE_GEMSLRSetOption(precond, "use_global_partition", "1");
HYPRE_GEMSLRSetOption(precond, "ncomp_global", "32");
HYPRE_GEMSLRSetOption(precond, "ilu_droptol", "1e-3");
```

With `global_precond` `GEMSLR` or `ESCHUR` use `HYPRE_ParCSRFlexGMRES`, or set `inner_iteration` to
0 for the other hypre solvers.

## Run the example

[`example_hypre.c`](ParGeMSLR/INTERFACES/hypre/example_hypre.c) solves the Poisson equation on a
cube. The first argument is the number of grid points in each direction, the second one an options
file. Without a file the program uses block Jacobi with ILUT.

<!-- run: hypre -->
```bash
cd build-interfaces/ParGeMSLR/INTERFACES/hypre
mpirun -np 4 ./example_hypre 40
mpirun -np 4 ./example_hypre 40 ../../../../ParGeMSLR/TESTS/parallel/inputs
```

<!-- output: 1e-8 -->
```text
Iterations 35, relative residual 6.437e-09
Iterations 12, relative residual 2.196e-09
```

`build-interfaces` is a build with the options of [Interfaces](/interfaces/#build).

::: details example_hypre.c
<<< @/ParGeMSLR/INTERFACES/hypre/example_hypre.c
:::

## Functions

<!-- api: INTERFACES/hypre/HYPRE_pargemslr.h -->
```c
HYPRE_Int HYPRE_GEMSLRCreateDefault( HYPRE_Solver *solver );
HYPRE_Int HYPRE_GEMSLRCreate( HYPRE_Solver *solver );
HYPRE_Int HYPRE_GEMSLRCreateFromFile( HYPRE_Solver *solver, const char *filename );
HYPRE_Int HYPRE_GEMSLRDestroy( HYPRE_Solver solver );
HYPRE_Int HYPRE_GEMSLRSetOption( HYPRE_Solver solver, const char *name, const char *value );
HYPRE_Int HYPRE_GEMSLRSetOptionsFromFile( HYPRE_Solver solver, const char *filename );
HYPRE_Int HYPRE_GEMSLRSetup( HYPRE_Solver solver, HYPRE_ParCSRMatrix A, HYPRE_ParVector b, HYPRE_ParVector x );
HYPRE_Int HYPRE_GEMSLRSolve( HYPRE_Solver solver, HYPRE_ParCSRMatrix A, HYPRE_ParVector b, HYPRE_ParVector x );
const char* HYPRE_GEMSLRGetErrorMessage( HYPRE_Solver solver );
HYPRE_Int HYPRE_GEMSLRGetNumNonzeros( HYPRE_Solver solver, HYPRE_Real *nnz_ilu, HYPRE_Real *nnz_lowrank );
HYPRE_Int HYPRE_InitGemslr( void );
HYPRE_Int HYPRE_FinalizeGemslr( void );
```

- `HYPRE_GEMSLRCreateDefault` starts from the library defaults and prints nothing.
  `HYPRE_GEMSLRCreate` reads `./inputs` if the file exists, and `HYPRE_GEMSLRCreateFromFile` a file
  with another name. Both set `print_level` to 1.
- `HYPRE_GEMSLRSetup` takes `b` and `x` for the signature only.
- `HYPRE_InitGemslr` is optional on a CPU. It sets the number of threads of ParGeMSLR to that of
  hypre and selects the GPU in CUDA builds.
- Errors go to the hypre error handler. `HYPRE_GEMSLRGetErrorMessage` returns the description of the
  last one.

The interface supports real hypre builds in single and double precision, with 32-bit, mixed or
64-bit integers. The rows and columns must have the same partition, and vectors have one component.
