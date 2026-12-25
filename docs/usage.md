# Using ParGeMSLR

There are three ways to use the library:

- the [test drivers](#the-drivers) read a matrix and the options from files, without any code;
- a C++ program calls the [classes](#calling-the-library-from-c) directly;
- a hypre, MFEM, PETSc or C program uses one of the [interfaces](../ParGeMSLR/INTERFACES/README.md).

The paths below assume the build of the [README](../README.md#installation).

## The drivers

CMake puts the parallel drivers in `build/ParGeMSLR/TESTS/parallel` and the sequential ones in
`build/ParGeMSLR/TESTS/sequential`. They read their input files from the current directory, so
run them from `ParGeMSLR/TESTS/parallel` or `ParGeMSLR/TESTS/sequential`, or copy the files.

| Driver | Problem | Problem file |
|---|---|---|
| `driver_gen_gemslr_par.ex` | real matrix in Matrix Market format | `matfile_real` |
| `driver_gen_gemslrz_par.ex` | complex matrix in Matrix Market format | `matfile_complex` |
| `driver_laplacian_gemslr_par.ex` | real convection-diffusion problem on a grid | `lapfile_real` |
| `driver_laplacian_gemslrz_par.ex` | complex convection-diffusion problem on a grid | `lapfile_complex` |

The sequential drivers end with `_seq.ex` and must be started with `mpirun -np 1`.

### Solve your own matrix

Write a problem file, for example `my_matfile`. The first line is the number of matrices. Each
matrix then has two lines: its path, and either `1` and the path of the right-hand side or `0 .`
for a right-hand side made by the driver. The right-hand side is an n × 1 matrix in the `coordinate`
format of Matrix Market; the `array` format is not supported.

```text
1
/path/to/A.mtx
0 .
```

```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_gen_gemslr_par.ex \
  -matfile my_matfile -fromfile inputs -tol 1e-8
```

`inputs` has the options, one per line, and is explained in [Options](options.md).
`inputs_bj_ilu` is a second example with block Jacobi.

If a problem file, a matrix or a right-hand side cannot be read, the driver prints an error and stops
with a nonzero exit code. The parallel drivers also stop when only some of the ranks can read the
options file. When it is wrong on all ranks most drivers go on, only `driver_laplacian_gemslr_par.ex`
stops:

- `Can't open file.`: the run goes on with the library defaults, which are block Jacobi and at most
  100 iterations.
- `Error in inputs format at line ...`: a keyword on that line is unknown. That line and all lines after
  it keep the library defaults.

A number that cannot be read keeps its library default without a message, and the next lines are read.

In the grid problem files, the first line is again the number of problems. Each problem is
`nx ny nz s ax ay az`: the grid, the shift and the convection in each direction. A positive
shift is subtracted from the diagonal. The problem is indefinite when the shift is larger than the
smallest eigenvalue. The complex files have
the real and imaginary parts of `s ax ay az`.

### Command line

| Option | Meaning |
|---|---|
| `-fromfile <file>` | read the options from this file instead of `inputs` |
| `-matfile <file>`, `-lapfile <file>` | problem file, parallel drivers only |
| `-outfile <file>` | write the output to a file |
| `-writesol <name>` | write the solution, one file per problem and rank, one value per line |
| `-tol`, `-maxits`, `-kdim` | stopping tolerance, maximum iterations and restart length of FGMRES |
| `-lr_block_size`, `-ilu_supernodal`, `-ilu_supernodal_tol`, `-ilu_supernodal_ratio`, `-ilu_supernodal_fallback` | see [Options](options.md) |
| `-matching` | put large entries on the diagonal first, parallel drivers only, see [Options](options.md#column-matching) |
| `-solone`, `-solrand` | right-hand side from a solution of ones (default) or a random one |
| `-rhsone`, `-rhsrand` | right-hand side of ones, or a random one |
| `-initzero`, `-initone`, `-initrand` | initial guess, zero by default |
| `-zerobase` | general matrices: the indices in the files start from 0 |
| `-rand_perturb` | grid problems: add a random shift to the diagonal |
| `-nthreads <n>` | OpenMP threads per rank |
| `-gpu` | run on the GPU, needs a CUDA build |
| `-help` | print most of these options |

Options on the command line win over those of the file.

### Reading the output

```text
Level | Ncomp |   Total Size | Min B Size | Max B Size |          Nnz |    rk |        nnzLU |        nnzLR
    0 |    32 |        32768 |      13010 |      13295 |       194181 |    32 | 8.910930e+05 | 4.136320e+05
    1 |    32 |         6463 |       2997 |       3102 |        28197 |    32 | 4.603200e+04 | 2.329600e+04
```

Each line is a level: the number of subdomains, the size of the matrix, the smallest and largest
B block on a rank, the nonzeros of the matrix, the rank of the low-rank correction, and the
nonzeros of the ILU factors and of the low-rank correction. The fill level after the table is the
size of the preconditioner divided by that of the matrix.

The solution info at the end has the number of iterations and the relative residual. The grid
drivers also compute the residual again from the solution (`True rel res`), and both numbers
should agree. The drivers for general matrices print the residual with six decimals only, so look
at the last line of the iteration history instead.

## Calling the library from C++

This program reads a matrix, builds a GeMSLR preconditioner and solves with FGMRES.

<!-- file: solve.cpp -->
```cpp
#include "pargemslr.hpp"
#include <cstdio>
using namespace pargemslr;

typedef ParallelCsrMatrixClass<double> Matrix;
typedef ParallelVectorClass<double>    Vector;

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log comm;
      Matrix A;
      Vector x, b;
      int err = A.ReadFromSingleMMFile(argv[1], 1, comm);   // 1: indices start from 1
      if(err != PARGEMSLR_SUCCESS)
      {
         printf("cannot read %s\n", argv[1]);
         MPI_Abort(MPI_COMM_WORLD, err);
      }
      A.SetupMatvec();
      x.Setup(A.GetNumRowsLocal(), true, comm);   // true: fill with zeros
      b.Setup(A.GetNumRowsLocal(), true, comm);
      b.Fill(1.0);

      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND]   = kGemslrGlobalPrecondGeMSLR;
      params[PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION] = 1;
      params[PARGEMSLR_IO_SOLVER_TOL]               = 1e-8;
      params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL]      = -1;

      ParallelGemslrClass<Matrix, Vector, double> precond;
      precond.SetMatrix(A);
      precond.SetWithParameterArray(params);
      precond.SetIluDropTolB(1e-3);               // single options have setters
      precond.SetIluDropTolEF(1e-3);

      FlexGmresClass<Matrix, Vector, double> solver;
      solver.SetMatrix(A);
      solver.SetWithParameterArray(params);
      solver.SetPreconditioner(precond);

      err = solver.Setup(x, b);
      if(err == PARGEMSLR_SUCCESS)
      {
         err = solver.Solve(x, b);
      }

      Vector r;                                   // r = b - A*x
      double rnorm, bnorm;
      r.Setup(A.GetNumRowsLocal(), true, comm);
      A.MatVec('N', -1.0, x, 0.0, r);
      r.Axpy(1.0, b);
      r.Norm2(rnorm);
      b.Norm2(bnorm);

      if(parallel_log::_grank == 0)
      {
         printf("error %d, %d iterations, relative residual %.2e\n",
                err, solver.GetNumberIterations(), rnorm / bnorm);
      }
   }
   PargemslrFinalize();
   return 0;
}
```

Save it as `solve.cpp` next to a clone of ParGeMSLR and build both with this `CMakeLists.txt`:

<!-- file: CMakeLists.txt -->
```cmake
cmake_minimum_required(VERSION 3.18)
project(solve CXX)
set(PARGEMSLR_BUILD_TESTS OFF CACHE BOOL "")
set(PARGEMSLR_ENABLE_OPENBLAS ON CACHE BOOL "")
set(PARGEMSLR_ENABLE_BLAS ON CACHE BOOL "")
add_subdirectory(pargemslr)
add_executable(solve solve.cpp)
target_link_libraries(solve PRIVATE ParGeMSLR::pargemslr)
```

<!-- run: parent -->
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
mpirun -np 4 build/solve pargemslr/ParGeMSLR/TESTS/parallel/Matrices/gr_30_30.mtx
```

<!-- output: 1e-8 -->
```text
error 0, 5 iterations, relative residual 8.05e-09
```

- `float`, `double`, `complexs` and `complexd` matrices are supported.
- Call `SetWithParameterArray` before the setters of single options, because it sets every option.
- The setters also work without the parameter array. The other options then have the defaults of the
  array.
- Set the options before the setup. To change them later, first call `Clear`, or `SetMatrix` with another
  matrix. Without that they stay as they are and an error is returned.
- The defaults of the array are not the values of the `inputs` file. [Options](options.md#list-of-options)
  has both, and the table below has the entries to set first.
- `PargemslrInit` calls `MPI_Init`. In a program that has already done so, use
  `PargemslrInitMpi(MPI_COMM_WORLD)` and `PargemslrFinalizeMpi()`.
- The classes must be destroyed before `PargemslrFinalize`.

| Option | Entry of the parameter array | Value in `inputs` |
|---|---|---|
| `global_precond` | `PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND` | `kGemslrGlobalPrecondGeMSLR` |
| `use_global_partition` | `PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION` | `1` |
| `ncomp_global` | `PARGEMSLR_IO_PREPOSS_NCOMP_GLOBAL` | `32` |
| `ilu_droptol_b` | `PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL` | `1e-3` |
| `ilu_droptol_ef` | `PARGEMSLR_IO_ILU_DROPTOL_EF_GLOBAL` | `1e-3` |
| `ilu_max_row_nnz_b` | `PARGEMSLR_IO_ILU_ROWNNZ_B_GLOBAL` | `200` |
| `lr_rank1`, `lr_rank2` | `PARGEMSLR_IO_LR_RANK1_GLOBAL`, `PARGEMSLR_IO_LR_RANK2_GLOBAL` | `32`, `32` |
| `lr_block_size` | `PARGEMSLR_IO_LR_BLOCK_SIZE` | |
| `matching` | `PARGEMSLR_IO_ADVANCED_MATCHING` | |
| `maxits` | `PARGEMSLR_IO_SOLVER_MAXITS` | `500` |

The entries that end with `_LOCAL` are for the local GeMSLR. The table at the top of
[`pargemslr_c.cpp`](../ParGeMSLR/SRC/interface/pargemslr_c.cpp) has the entries of all options.

### Large and distributed matrices

`ReadFromSingleMMFile` reads the whole file on rank 0. Two other functions of
`ParallelCsrMatrixClass` avoid that. They give the same kind of matrix, so the rest of the program
stays as it is.

**Read a Matrix Market file in parallel.** Every rank reads a part of the file:

```cpp
int err = A.ReadFromSingleMMFileParallel(argv[1], 1, comm);
```

All ranks must see the file. It is stricter than `ReadFromSingleMMFile`: one entry on each line, and
as many entries as the size line says. With one rank it needs about a quarter more memory than
`ReadFromSingleMMFile`. The drivers do not use it.

**Give the local rows in CSR format.** Each rank has a block of consecutive rows:

```cpp
// rank r has the rows row_starts[r], ..., row_starts[r+1]-1, row_starts has np+1 entries
// ptr: local row pointer, cols: global column numbers, vals: values
long int *row_starts, *ptr, *cols;
double   *vals;
int err = A.ReadFromDistributedCSR(row_starts, 0, ptr, cols, vals, comm);   // 0: indices start from 0
```

The arrays are copied, and repeated entries are added up. A second version with the column partition
after `row_starts` is for rectangular matrices.

Both return the same error on all ranks and leave the matrix as it was. They use the host memory
only. The [C interface](../ParGeMSLR/INC/pargemslr_c.h) takes local rows too, already split into a
diagonal and an off-diagonal block.
