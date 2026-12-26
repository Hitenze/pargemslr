# Examples

The drivers solve problems from files, without any code. The programs further down use the C++
classes. All examples run from the clone of the repository with the build of [Getting
started](/guide/getting-started/).

## Compare preconditioners

This solves one indefinite convection-diffusion problem on a 32 × 32 × 32 grid with the three values
of `global_precond`. The first line of `inputs` is this option, so `sed` can change it:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
printf "1\n32 32 32  0.1  0.01 -0.01 0.0\n" > shifted_grid
for precond in BJ ESCHUR GEMSLR; do
  sed "1s/GEMSLR/$precond/" inputs > inputs_$precond
  mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex \
    -lapfile shifted_grid -fromfile inputs_$precond -tol 1e-8 | grep "Number of iterations"
done
```

<!-- output -->
```text
	Number of iterations: 190
	Number of iterations: 50
	Number of iterations: 24
```

## A matrix and a right-hand side from files

`matfile_real` is a problem file with one matrix and its right-hand side:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
head -3 matfile_real
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_gen_gemslr_par.ex \
  -fromfile inputs -tol 1e-10 -writesol solution | grep -A 6 "Step  "
ls solution*
```

<!-- output -->
```text
1
./Matrices/gr_30_30.mtx
1 ./Matrices/gr_30_30_b.mtx
Step    Residual norm  Relative res.  Convergence Rate
    0   6.324555e+00   1.000000e+00   N/A
    1   1.544922e-03   2.442736e-04   0.000244
    2   8.428253e-07   1.332624e-07   0.000546
    3   5.221880e-10   8.256517e-11   0.000620
...
solution00000.sol00000
solution00000.sol00001
```

`-writesol` writes the solution, one file per problem and rank. [Usage](/guide/usage/#the-drivers)
explains the problem files and all options of the command line.

## A complex problem

The complex drivers have the same options. Their problem file `lapfile_complex` has two problems on
the same grid, with the shifts 0 and 0.1:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 4 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslrz_par.ex \
  -tol 1e-8 | grep "Number of iterations"
```

<!-- output -->
```text
	Number of iterations: 8
	Number of iterations: 20
```

## Build the C++ programs

Put the programs below in a folder `programs` next to the clone, with this `CMakeLists.txt`:

<!-- file: programs/CMakeLists.txt -->
```cmake
cmake_minimum_required(VERSION 3.18)
project(programs CXX)
set(PARGEMSLR_BUILD_TESTS OFF CACHE BOOL "")
set(PARGEMSLR_ENABLE_OPENBLAS ON CACHE BOOL "")
set(PARGEMSLR_ENABLE_BLAS ON CACHE BOOL "")
add_subdirectory(../pargemslr pargemslr)
foreach(program orderings block_jacobi distributed)
  add_executable(${program} ${program}.cpp)
  target_link_libraries(${program} PRIVATE ParGeMSLR::pargemslr)
endforeach()
```

<!-- run: parent -->
```bash
cmake -S programs -B programs/build -DCMAKE_BUILD_TYPE=Release
cmake --build programs/build --parallel
```

## Compare orderings

A program on one rank. It solves a convection-diffusion problem with FGMRES and ILUT, once for each
ordering of the ILU:

<!-- file: programs/orderings.cpp -->
```cpp
#include "pargemslr.hpp"
#include <cstdio>
using namespace pargemslr;

typedef CsrMatrixClass<double>        Matrix;
typedef SequentialVectorClass<double> Vector;

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      Matrix A;                      // 30 x 30 x 30 grid with convection
      A.Laplacian(30, 30, 30, 0.1, 0.1, 0.1, 0.0);
      Vector x, b;
      x.Setup(A.GetNumRowsLocal(), true);
      b.Setup(A.GetNumRowsLocal(), true);
      b.Fill(1.0);

      const int   orderings[] = {kIluReorderingNo, kIluReorderingRcm, kIluReorderingAmd, kIluReorderingNd};
      const char *names[]     = {"none", "RCM", "AMD", "ND"};
      for(int i = 0 ; i < 4 ; i ++)
      {
         IluClass<Matrix, Vector, double> ilu;
         ilu.SetMatrix(A);
         ilu.SetOption(kIluOptionILUT);
         ilu.SetDropTolerance(1e-3);
         ilu.SetMaxNnzPerRow(500);
         ilu.SetPermutationOption(orderings[i]);

         FlexGmresClass<Matrix, Vector, double> solver;
         solver.SetMatrix(A);
         solver.SetPreconditioner(ilu);
         solver.SetTolerance(1e-8);
         solver.SetMaxNumberIterations(200);
         solver.SetKrylovSubspaceDimension(50);
         solver.SetPrintOption(-1);
         x.Fill(0.0);
         solver.Setup(x, b);
         solver.Solve(x, b);
         printf("%-5s fill %5.2f, %2d iterations\n", names[i],
                (double)ilu.GetNumNonzeros() / A.GetNumNonzeros(), solver.GetNumberIterations());
      }
   }
   PargemslrFinalize();
   return 0;
}
```

<!-- run: parent -->
```bash
mpirun -np 1 programs/build/orderings
```

<!-- output -->
```text
none  fill 10.54, 14 iterations
RCM   fill  8.13, 12 iterations
AMD   fill  6.85, 13 iterations
ND    fill  6.96, 13 iterations
```

All four need about the same number of iterations, but the orderings reduce the fill by up to a
third.

## Block Jacobi with your own ILU

`BlockJacobiClass` uses any local solver on the diagonal block of each rank:

<!-- file: programs/block_jacobi.cpp -->
```cpp
#include "pargemslr.hpp"
#include <cstdio>
using namespace pargemslr;

typedef CsrMatrixClass<double>         LocalMatrix;
typedef SequentialVectorClass<double>  LocalVector;
typedef ParallelCsrMatrixClass<double> Matrix;
typedef ParallelVectorClass<double>    Vector;

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log comm;
      int np = parallel_log::_gsize;

      Matrix A;                      // 40 x 40 x 40 grid, split in the z direction
      A.Laplacian(40, 40, 40, 1, 1, np, 0.0, 0.0, 0.0, 0.0, comm);
      A.SetupMatvec();
      Vector x, b;
      x.Setup(A.GetNumRowsLocal(), true, comm);
      b.Setup(A.GetNumRowsLocal(), true, comm);
      b.Fill(1.0);

      IluClass<LocalMatrix, LocalVector, double> ilu;
      ilu.SetOption(kIluOptionILUT);
      ilu.SetDropTolerance(1e-3);
      ilu.SetMaxNnzPerRow(200);
      ilu.SetPermutationOption(kIluReorderingRcm);

      BlockJacobiClass<Matrix, Vector, LocalMatrix, LocalVector, double> precond;
      precond.SetMatrix(A);
      precond.SetLocalPreconditioner(ilu);

      FlexGmresClass<Matrix, Vector, double> solver;
      solver.SetMatrix(A);
      solver.SetPreconditioner(precond);
      solver.SetTolerance(1e-8);
      solver.SetMaxNumberIterations(200);
      solver.SetKrylovSubspaceDimension(50);
      solver.SetPrintOption(-1);
      solver.Setup(x, b);
      solver.Solve(x, b);

      double fill = (double)precond.GetNumNonzeros() / A.GetNumNonzeros();
      if(parallel_log::_grank == 0)
      {
         printf("%d ranks, %d iterations, fill %.1f\n", np, solver.GetNumberIterations(), fill);
      }
   }
   PargemslrFinalize();
   return 0;
}
```

<!-- run: parent -->
```bash
mpirun -np 1 programs/build/block_jacobi
mpirun -np 8 programs/build/block_jacobi
```

<!-- output -->
```text
1 ranks, 16 iterations, fill 8.6
8 ranks, 40 iterations, fill 6.0
```

More ranks drop more couplings, so the number of iterations grows.

## A matrix from your own arrays

This program makes the local rows of a Helmholtz problem in CSR format, as an application would do
after its assembly, and solves with GeMSLR. It calls `MPI_Init` itself:

<!-- file: programs/distributed.cpp -->
```cpp
#include "pargemslr.hpp"
#include <cstdio>
#include <vector>
using namespace pargemslr;

typedef ParallelCsrMatrixClass<double> Matrix;
typedef ParallelVectorClass<double>    Vector;

int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   PargemslrInitMpi(MPI_COMM_WORLD);     // the program has called MPI_Init
   {
      parallel_log comm;
      int      np, rank;
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);

      // -u_xx - u_yy - 100 u = 1 on the unit square with n x n grid points
      long int n = 200;
      double   h = 1.0 / (n + 1);
      std::vector<long int> row_starts(np+1), ptr(1, 0), cols;
      std::vector<double>   vals;
      for(int r = 0 ; r <= np ; r ++) { row_starts[r] = n*n * r / np; }
      for(long int row = row_starts[rank] ; row < row_starts[rank+1] ; row ++)
      {
         long int i = row % n, j = row / n;
         if(j > 0)   { cols.push_back(row-n); vals.push_back(-1.0); }
         if(i > 0)   { cols.push_back(row-1); vals.push_back(-1.0); }
         cols.push_back(row);
         vals.push_back(4.0 - 100.0*h*h);
         if(i < n-1) { cols.push_back(row+1); vals.push_back(-1.0); }
         if(j < n-1) { cols.push_back(row+n); vals.push_back(-1.0); }
         ptr.push_back((long int)cols.size());
      }

      Matrix A;
      A.ReadFromDistributedCSR(row_starts.data(), 0, ptr.data(), cols.data(), vals.data(), comm);
      A.SetupMatvec();
      Vector x, b;
      x.Setup(A.GetNumRowsLocal(), true, comm);
      b.Setup(A.GetNumRowsLocal(), true, comm);
      b.Fill(h*h);

      ParallelGemslrClass<Matrix, Vector, double> precond;
      precond.SetMatrix(A);
      precond.SetGlobalPrecondOption(kGemslrGlobalPrecondGeMSLR);
      precond.SetGlobalPartitionOption(true);
      precond.SetNumSubdomains(16);
      precond.SetIluDropTolB(1e-4);
      precond.SetIluDropTolC(1e-4);
      precond.SetLowRankRanksTopLevel(32);
      precond.SetLowRankRanksOtherLevels(32);
      precond.SetPrintOption(-1);

      FlexGmresClass<Matrix, Vector, double> solver;
      solver.SetMatrix(A);
      solver.SetPreconditioner(precond);
      solver.SetTolerance(1e-8);
      solver.SetMaxNumberIterations(200);
      solver.SetKrylovSubspaceDimension(50);
      solver.SetPrintOption(-1);
      solver.Setup(x, b);
      solver.Solve(x, b);

      double *u = x.GetData(), local = 0.0, largest;
      for(int i = 0 ; i < x.GetLengthLocal() ; i ++) { local = PargemslrMax(local, PargemslrAbs(u[i])); }
      MPI_Allreduce(&local, &largest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if(rank == 0)
      {
         printf("%d iterations, relative residual %.1e, max |u| = %.4f\n",
                solver.GetNumberIterations(), solver.GetFinalRelativeResidual(), largest);
      }
   }
   PargemslrFinalizeMpi();
   MPI_Finalize();
   return 0;
}
```

<!-- run: parent -->
```bash
mpirun -np 4 programs/build/distributed
```

<!-- output: 1e-8 -->
```text
26 iterations, relative residual 9.3e-09, max |u| = 0.8029
```

The matrix has negative eigenvalues. With the rank 0 for both levels the same program needs 35
iterations.

## hypre, MFEM and PETSc

The interfaces have an example program each, see [hypre](/interfaces/hypre/#run-the-example),
[MFEM](/interfaces/mfem/#run-the-example) and [PETSc](/interfaces/petsc/#run-the-example). [C
interface](/interfaces/c/#a-complete-example) has a complete C program.
