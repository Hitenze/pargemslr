# MFEM interface

`pargemslr_mfem.hpp` has the class `pargemslr::MfemPreconditioner`, a preconditioner for
`mfem::HypreParMatrix`. It is an `mfem::HypreSolver`, so it works with the Krylov solvers of MFEM
and with those of hypre.

## Use it in a program

<!-- api: INTERFACES/mfem/example_mfem.cpp -->
```cpp
FGMRESSolver solver(MPI_COMM_WORLD);
solver.SetRelTol(1e-8);
solver.SetMaxIter(500);
solver.SetKDim(50);
solver.SetPrintLevel(IterativeSolver::PrintLevel().Warnings().Summary());
solver.SetPreconditioner(precond);
solver.SetOperator(A);
solver.Mult(B, X);
```

`precond` is a `pargemslr::MfemPreconditioner`. `solver.SetOperator` passes the matrix to it, and
the first `Mult` builds the preconditioner. The options are set before that:

```cpp
pargemslr::MfemPreconditioner precond;
precond.SetOption("global_precond", "GEMSLR");
precond.SetOption("use_global_partition", 1);
precond.SetOption("ncomp_global", 32);
precond.SetOption("ilu_droptol", 1e-3);
```

With `global_precond` `GEMSLR` or `ESCHUR` use `FGMRESSolver` or `HypreFGMRES`, or set
`inner_iteration` to 0.

## Run the example

[`example_mfem.cpp`](ParGeMSLR/INTERFACES/mfem/example_mfem.cpp) solves a convection-diffusion
problem on a cube with finite elements. The options are the number of elements in each direction,
the polynomial order and an options file.

<!-- run: mfem -->
```bash
cd build-interfaces/ParGeMSLR/INTERFACES/mfem
mpirun -np 4 ./example_mfem -n 16 -p 2 -i ../../../../ParGeMSLR/TESTS/parallel/inputs
```

<!-- output -->
```text
Unknowns 35937, iterations 5, fill 1.61751
```

`build-interfaces` is the build of [Interfaces](/interfaces/#build).

::: details example_mfem.cpp
<<< @/ParGeMSLR/INTERFACES/mfem/example_mfem.cpp
:::

## The class

<!-- api: INTERFACES/mfem/pargemslr_mfem.hpp -->
```cpp
MfemPreconditioner();
explicit MfemPreconditioner(const mfem::HypreParMatrix &A_);
void SetOption(const char *name, const char *value);
void SetOption(const char *name, double value);
void SetOptionsFromFile(const char *filename);
void SetOperator(const mfem::Operator &op) override;
double GetFill() const;
```

- `SetOperator` can be called again with another matrix. The next `Mult` builds a new preconditioner
  with the same options.
- An option that is set after a solve is used by the next setup, which starts with the next `Mult`.
- `GetFill` returns the nonzeros of the preconditioner divided by those of the matrix, after the
  setup.
- Errors follow the error mode of `mfem::HypreSolver`. By default the program ends with the message
  of ParGeMSLR.

The header needs C++17 and an MPI build of MFEM with the same hypre as ParGeMSLR. In a CMake project
link with `ParGeMSLR::mfem_interface`.
