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

/* the setters take all documented values and refuse others */
static void CheckSetters(parallel_log &parlog)
{
   typedef GemslrClass<CsrMatrixClass<double>, SequentialVectorClass<double>, double> LocalPrecond;
   Precond precond;
   LocalPrecond local;
   bool ok = true;
   for(int option = 0; option <= kIluReorderingNd; option++)
   {
      ok = ok && !precond.SetPermutationOption(option) && !precond.SetBPermutationOption(option) && !local.SetPermutationOption(option) && !local.SetBPermutationOption(option);
   }
   for(int option = 0; option <= kGemslrCSolveBJILUK2; option++)
   {
      ok = ok && !precond.SetPreconditionerOptionC(option) && (option > kGemslrCSolveBJILUK || !local.SetPreconditionerOptionC(option));
   }
   Check(ok, "setters take the documented values");
#ifdef NDEBUG
   /* prints the error, asserts without NDEBUG */
   Check(precond.SetPermutationOption(99) && precond.SetPreconditionerOptionC(99) && precond.SetPreconditionerOptionB(99) &&
         local.SetPermutationOption(99) && local.SetPreconditionerOptionC(99), "setters refuse other values");
#endif

   /* the low-rank correction of BJILUT2 is off again with BJILUT */
   Problem p(16, parlog);
   int rank[3];
   for(int k = 0; k < 3; k++)
   {
      double params[PARGEMSLR_IO_SIZE];
      DefaultParams(params);
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
      params[PARGEMSLR_IO_PREPOSS_NLEV_GLOBAL] = 3;
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = k == 0 ? kGemslrCSolveBJILUT : kGemslrCSolveBJILUT2;
      pargemslr_global::_mersenne_twister_engine.seed(0);
      Precond precond2;
      precond2.SetWithParameterArray(params);
      if(k == 1) precond2.SetPreconditionerOptionC(kGemslrCSolveBJILUT);
      precond2.SetMatrix(p.A);
      Check(precond2.Setup(p.x, p.b) == PARGEMSLR_SUCCESS, "setup with BJILUT");
      rank[k] = precond2._levs_v.back()._lrc;
   }
   Check(rank[0] == 0 && rank[1] == 0, "BJILUT has no low-rank correction");
   Check(parallel_log::_gsize == 1 || rank[2] > 0, "BJILUT2 has a low-rank correction");
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      CheckZeroVectors(parlog);
      CheckSetters(parlog);
      if(parallel_log::_grank == 0) printf(nfail ? "solver setup check failed\n" : "solver setup check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
