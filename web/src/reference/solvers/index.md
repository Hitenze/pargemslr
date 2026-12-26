# Solvers and preconditioners

Solvers and preconditioners have the same base class `SolverClass`, so an ILU can be the
preconditioner of FGMRES or the local solver of block Jacobi.

## Common functions

<!-- api: SRC/solvers/solver.hpp -->
```cpp
int SetMatrix( MatrixType &matrix);
int SetPreconditioner( SolverClass<MatrixType, VectorType, DataType> &precond);
virtual int SetWithParameterArray(double *params);
int SetPrintOption(int print_option);
virtual int Setup( VectorType &x, VectorType &rhs) = 0;
virtual int Solve( VectorType &x, VectorType &rhs) = 0;
virtual int SetSolveLocation( const int &location) = 0;
virtual long int GetNumNonzeros();
virtual int Clear();
```

- The object keeps a pointer to the matrix and the preconditioner, so they must live as long as the
  solver.
- `Setup` of a solver also sets up its preconditioner. Only the size and the distribution of the vectors
  matter, except for modified ILU in `IluClass`.
- `Solve` of a preconditioner computes $x = M^{-1} \mathrm{rhs}$.
- `SetPrintOption(-1)` turns the output off, 0 prints little and 1 the levels and the iterations.
- `Clear` frees the result of the setup and drops the matrix and the preconditioner. Set all options of a
  preconditioner again after it. `ParallelGemslrClass` goes back to the defaults, but `GemslrClass` and
  `IluClass` keep some options. [Setting up again](/reference/gemslr/#setting-up-again) has an example.
- After `SetMatrix` with another matrix a new `Setup` is needed. The options stay. A solver then also needs
  `SetPreconditioner` again.

## FlexGmresClass

`FlexGmresClass<MatrixType, VectorType, DataType>` is [flexible GMRES](/methods/fgmres/) for
distributed or local matrices.

<!-- api: SRC/solvers/fgmres.hpp -->
```cpp
int SetTolerance(T tol);
int SetMaxNumberIterations(int maxits);
int SetKrylovSubspaceDimension(int kdim);
int SetAbsoluteTol(bool option);
int GetNumberIterations() const;
```

`GetFinalRelativeResidual()` returns the relative residual at the end and `GetRelativeResidual()` a
vector with those of all steps.

## IluClass

`IluClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T>` factors a matrix on one rank. The method
is described in [ILU factorizations](/methods/ilu/).

<!-- api: SRC/preconditioners/ilu.hpp -->
```cpp
int SetOption( int option);
int SetDropTolerance( T droptol);
int SetMaxNnzPerRow( int max_row_nnz);
int SetLevelOfFill( int lfil);
int SetPermutationOption( int perm_option);
int SetModified( bool modified);
int SetSupernodalOption( int option);
int SetSupernodalDroptol( double droptol_switch);
int SetSupernodalFillRatio( double ratio);
int SetSupernodalFallback( bool fallback);
bool GetSupernodalUsed() const;
int SolveMultiRhs( int nrhs, DataType *x, int ldx, DataType *rhs, int ldrhs);
```

| Setter | Values |
|---|---|
| `SetOption` | `kIluOptionILUT`, `kIluOptionILUK`, `kIluOptionPartialILUT` |
| `SetPermutationOption` | `kIluReorderingNo`, `kIluReorderingRcm`, `kIluReorderingAmd`, `kIluReorderingNd`, `kIluReorderingDdpq` |
| `SetSupernodalOption` | `kIluSupernodalAuto`, `kIluSupernodalNever`, `kIluSupernodalAlways` |

- `GetL()`, `GetD()` and `GetU()` return the factors: the strictly lower part, the inverse of the
  diagonal, and the strictly upper part. The permutations are in `GetRowPermutationVector()` and
  `GetColPermutationVector()`.
- `SetModified(true)` selects modified ILU. The dropped entries of a row are added to its diagonal entry,
  weighted with the `x` that is given to `Setup`. Rows with $x_i = 0$ stay as they are, so a zero `x` gives
  the ordinary ILU. It does not work with `kIluReorderingDdpq`.
- `SolveMultiRhs` solves with `nrhs` right-hand sides, stored by columns with the leading dimensions
  `ldx` and `ldrhs`.

[Examples](/guide/examples/#compare-orderings) has a program that compares the orderings.

## BlockJacobiClass

`BlockJacobiClass` applies a local solver to the diagonal block of each rank. Its five template
parameters are the parallel matrix and vector, the local matrix and vector, and the scalar type.

<!-- api: SRC/preconditioners/block_jacobi.hpp -->
```cpp
int SetLocalPreconditioner(SolverClass<LocalMatrixType, LocalVectorType, DataType> &local_precond);
```

The local solver can be an `IluClass` or a `GemslrClass`. Set the options of the local solver, not
its matrix. [Examples](/guide/examples/#block-jacobi-with-your-own-ilu) has a program.
`ParallelGemslrClass` with `kGemslrGlobalPrecondBJ` is the same method, controlled by the
[options](/guide/options/).

## GemslrClass

`GemslrClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T>` is GeMSLR on one rank. It is the
preconditioner of the sequential drivers and the local solver for `b_precond_top GEMSLR`. Its
setters have the names of [`ParallelGemslrClass`](/reference/gemslr/).
