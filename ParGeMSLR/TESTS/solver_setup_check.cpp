/* setup of GeMSLR and FGMRES with unusual options, errors and right-hand sides */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>

using namespace pargemslr;

typedef ParallelCsrMatrixClass<double>                Matrix;
typedef ParallelVectorClass<double>                   Vector;
typedef ParallelGemslrClass<Matrix, Vector, double>   Precond;
typedef FlexGmresClass<Matrix, Vector, double>        Solver;

static int nfail = 0;

/* ok must be true on all ranks */
static void Check(bool ok, const char *what)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s\n", what);
   }
}

struct Problem
{
   Matrix A;
   Vector x, b;
   Problem(int nx, parallel_log &parlog)
   {
      A.Laplacian(nx, nx, nx, 1, 1, parallel_log::_gsize, 0.1, 0.2, 0.3, 0.05, parlog);
      const int n = A.GetNumRowsLocal();
      x.Setup(n, true, parlog);
      b.Setup(n, true, parlog);
      for(int i = 0; i < n; i++) b[i] = 1.0 + (i + parallel_log::_grank) % 7;
   }
   double Residual()
   {
      Vector r(b);
      A.MatVec('N', -1.0, x, 1.0, r);
      double norm_r, norm_b;
      r.Norm2(norm_r);
      b.Norm2(norm_b);
      return norm_r / norm_b;
   }
};

static void DefaultParams(double *params)
{
   PargemslrSetDefaultParameterArray(params);
   params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
   params[PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION] = 1;
}

/* a rank factor of 0 computes no eigenvectors */
static void CheckZeroVectors(parallel_log &parlog)
{
   Problem p(8, parlog);
   for(int option : {(int)kGemslrLowrankNoRestart, (int)kGemslrLowrankThickRestart, (int)kGemslrLowrankSubspaceIteration})
   {
      double params[PARGEMSLR_IO_SIZE];
      DefaultParams(params);
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
      params[PARGEMSLR_IO_LR_ARNOLDI_OPTION1_GLOBAL] = params[PARGEMSLR_IO_LR_ARNOLDI_OPTION2_GLOBAL] = params[PARGEMSLR_IO_LR_ARNOLDI_OPTIONA] = option;
      params[PARGEMSLR_IO_LR_RANK_FACTOR1_GLOBAL] = params[PARGEMSLR_IO_LR_RANK_FACTOR2_GLOBAL] = params[PARGEMSLR_IO_LR_RANK_FACTORA] = 0;
      params[PARGEMSLR_IO_LR_RANK_A] = 20;
      Precond precond;
      precond.SetWithParameterArray(params);
      precond.SetMatrix(p.A);
      Check(precond.Setup(p.x, p.b) == PARGEMSLR_SUCCESS && precond.Solve(p.x, p.b) == PARGEMSLR_SUCCESS, "rank factor 0");
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      CheckZeroVectors(parlog);
      if(parallel_log::_grank == 0) printf(nfail ? "solver setup check failed\n" : "solver setup check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
