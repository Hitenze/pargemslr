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
