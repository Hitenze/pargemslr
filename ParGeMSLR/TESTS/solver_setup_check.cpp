/* setup of GeMSLR and FGMRES with unusual options, errors and right-hand sides */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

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
   for(int option = 0; option <= kIluReorderingDdpq; option++)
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

/* FGMRES solves for any scaling of the right-hand side, only b = 0 gives x = 0 */
template <typename T>
static void CheckScaledRhs(parallel_log &parlog, const std::vector<double> &scales)
{
   typedef ParallelCsrMatrixClass<T>  TMatrix;
   typedef ParallelVectorClass<T>     TVector;
   TMatrix A;
   A.Laplacian(6, 6, 6, 1, 1, parallel_log::_gsize, 0.1, 0.2, 0.3, 0.05, parlog);
   const int n = A.GetNumRowsLocal();
   int its[2] = {0, 0};
   for(double scale : scales)
   {
      TVector x, b, r;
      x.Setup(n, true, parlog);
      b.Setup(n, true, parlog);
      for(int i = 0; i < n; i++) b[i] = T(scale * (1.0 + i % 7));
      FlexGmresClass<TMatrix, TVector, T> solver;
      solver.SetPrintOption(-1);
      solver.SetMatrix(A);
      solver.SetKrylovSubspaceDimension(30);
      solver.SetMaxNumberIterations(100);
      solver.SetTolerance(1e-05);
      solver.Setup(x, b);
      Check(solver.Solve(x, b) == PARGEMSLR_SUCCESS, "solve with a scaled right-hand side");
      r = b;
      A.MatVec('N', T(-1.0), x, T(1.0), r);
      double norm_r, norm_b;
      r.Norm2(norm_r);
      b.Norm2(norm_b);
      Check(norm_r <= 2e-05 * norm_b, "residual with a scaled right-hand side");
      its[1] = solver.GetNumberIterations();
      if(scale == 1.0) its[0] = its[1];
      Check(scale == 0.0 ? its[1] == 0 : its[0] == its[1], "iterations with a scaled right-hand side");

      /* the solution as the initial guess needs no iteration */
      if(scale != 0.0)
      {
         TVector y(x);
         A.MatVec('N', T(1.0), x, T(0.0), b);
         solver.Solve(x, b);
         Check(solver.GetNumberIterations() == 0 && x[0] == y[0], "exact initial guess");
      }
   }
}

/* a right-hand side with Inf, or with a norm that overflows, is not reported as solved */
template <typename T>
static void CheckOverflowRhs(parallel_log &parlog, double large)
{
   typedef ParallelCsrMatrixClass<T>  TMatrix;
   typedef ParallelVectorClass<T>     TVector;
   TMatrix A;
   A.Laplacian(6, 6, 6, 1, 1, parallel_log::_gsize, 0.1, 0.2, 0.3, 0.05, parlog);
   const int n = A.GetNumRowsLocal();
   for(double value : {large, (double)INFINITY})
   {
      TVector x, b;
      x.Setup(n, true, parlog);
      b.Setup(n, true, parlog);
      b.Fill(T(1.0));
      if(parallel_log::_grank == 0) b[0] = T(value);
      FlexGmresClass<TMatrix, TVector, T> solver;
      solver.SetPrintOption(-1);
      solver.SetMatrix(A);
      solver.Setup(x, b);
      solver.Solve(x, b);
      Check(!(solver.GetFinalRelativeResidual() <= 1e-06), "right-hand side that overflows");
   }
}

/* a new preconditioner is set up, and the solver returns its error */
static void CheckNewPreconditioner(parallel_log &parlog)
{
   Problem p(8, parlog);
   double params[PARGEMSLR_IO_SIZE];
   DefaultParams(params);
   Precond first, second, no_matrix;
   first.SetWithParameterArray(params);
   first.SetMatrix(p.A);
   params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
   second.SetWithParameterArray(params);
   second.SetMatrix(p.A);
   Solver solver;
   solver.SetPrintOption(-1);
   solver.SetMatrix(p.A);
   solver.SetTolerance(1e-08);
   solver.SetKrylovSubspaceDimension(50);
   solver.SetMaxNumberIterations(200);
   for(Precond *precond : {&first, &second})
   {
      solver.SetPreconditioner(*precond);
      p.x.Fill(0.0);
      Check(solver.Setup(p.x, p.b) == PARGEMSLR_SUCCESS && solver.Solve(p.x, p.b) == PARGEMSLR_SUCCESS && p.Residual() < 1e-07, "solve with a new preconditioner");
   }
#ifndef PARGEMSLR_DEBUG
   solver.SetPreconditioner(no_matrix);
   Check(solver.Setup(p.x, p.b) == PARGEMSLR_ERROR_INVALED_PARAM, "the solver returns the error of the preconditioner");
   Check(solver.Solve(p.x, p.b) != PARGEMSLR_SUCCESS, "no solve after a setup that failed");
#endif
}

/* the rank alone turns on the low-rank correction of A, with the array and with the setters */
static void CheckLowRankA(parallel_log &parlog)
{
   Problem p(8, parlog);
   for(int option : {(int)kGemslrLowrankNoRestart, (int)kGemslrLowrankThickRestart, (int)kGemslrLowrankSubspaceIteration})
   {
      double norm[2], local[2];
      for(int k = 0; k < 2; k++)
      {
         Precond precond;
         if(k == 0)
         {
            double params[PARGEMSLR_IO_SIZE];
            PargemslrSetDefaultParameterArray(params);
            params[PARGEMSLR_IO_LR_ARNOLDI_OPTIONA] = option;
            params[PARGEMSLR_IO_LR_RANK_A] = 20;
            precond.SetWithParameterArray(params);
         }
         else
         {
            precond.SetLowRankOptionA(option);
            precond.SetLowRankA(20);
         }
         precond.SetPrintOption(-1);
         precond.SetMatrix(p.A);
         pargemslr_global::_mersenne_twister_engine.seed(0);
         Check(precond.Setup(p.x, p.b) == PARGEMSLR_SUCCESS && precond.Solve(p.x, p.b) == PARGEMSLR_SUCCESS, "low-rank correction of A");
         Check(precond._lev_A[0]._lrc > 0 && precond._lev_A[0]._lrc <= 20, "rank of the low-rank correction of A");
         p.x.Norm2(norm[k]);
         local[k] = p.x[0];
      }
      Check(norm[0] == norm[1] && local[0] == local[1], "low-rank correction of A with the array and with the setters");
   }
}

#ifndef PARGEMSLR_DEBUG
/* a setup step that fails on one rank is an error on all of them, and the next setup can work */
static void CheckSetupErrors(parallel_log &parlog)
{
   Problem p(8, parlog);
   const int bad = 99;
   const struct { int slot, global_precond; bool one_rank; } cases[] = {
      {PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1, kGemslrGlobalPrecondBJ, true},
      {PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1, kGemslrGlobalPrecondGeMSLR, false},
      {PARGEMSLR_IO_PRECOND_LOCAL_REPCOND2, kGemslrGlobalPrecondESMSLR, false},
      {PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3, kGemslrGlobalPrecondGeMSLR, false},
      {PARGEMSLR_IO_PREPOSS_PARTITION_GLOBAL, kGemslrGlobalPrecondGeMSLR, false},
      {PARGEMSLR_IO_ILU_PERM_OPTION_GLOBAL, kGemslrGlobalPrecondGeMSLR, false},
      {PARGEMSLR_IO_LR_ARNOLDI_OPTION1_GLOBAL, kGemslrGlobalPrecondGeMSLR, false},
      {PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND, bad, false}};
   for(const auto &c : cases)
   {
      double params[PARGEMSLR_IO_SIZE];
      DefaultParams(params);
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = c.global_precond;
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1_LEVEL] = 1;
      const double good = c.global_precond == bad ? kGemslrGlobalPrecondBJ : params[c.slot];
      if(!c.one_rank || parallel_log::_grank == parallel_log::_gsize - 1) params[c.slot] = bad;
      Precond precond;
      precond.SetWithParameterArray(params);
      precond.SetMatrix(p.A);
      Solver solver;
      solver.SetPrintOption(-1);
      solver.SetMatrix(p.A);
      solver.SetPreconditioner(precond);
      char what[100];
      snprintf(what, sizeof(what), "error of parameter %d", c.slot);
      Check(solver.Setup(p.x, p.b) == PARGEMSLR_ERROR_INVALED_OPTION && !precond.IsReady(), what);
      params[c.slot] = good;
      precond.SetWithParameterArray(params);
      Check(solver.Setup(p.x, p.b) == PARGEMSLR_SUCCESS && precond.Solve(p.x, p.b) == PARGEMSLR_SUCCESS, "setup after an error");
   }

   if(parallel_log::_grank != 0) return;
   matrix_csr_double A;
   A.Laplacian(6, 6, 6, 0.0, 0.0, 0.0, 0.0);
   vector_seq_double x, b;
   x.Setup(A.GetNumRowsLocal(), true);
   b.Setup(A.GetNumRowsLocal(), true);
   for(int slot : {PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1, PARGEMSLR_IO_PRECOND_LOCAL_REPCOND2, PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3,
                   PARGEMSLR_IO_PREPOSS_PARTITION_GLOBAL, PARGEMSLR_IO_ILU_PERM_OPTION_GLOBAL, PARGEMSLR_IO_LR_ARNOLDI_OPTION2_GLOBAL})
   {
      double params[PARGEMSLR_IO_SIZE];
      DefaultParams(params);
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1_LEVEL] = 1;
      params[slot] = bad;
      GemslrClass<matrix_csr_double, vector_seq_double, double> precond;
      precond.SetWithParameterArray(params);
      precond.SetMatrix(A);
      if(precond.Setup(x, b) != PARGEMSLR_ERROR_INVALED_OPTION || precond.IsReady())
      {
         nfail++;
         printf("FAIL sequential error of parameter %d\n", slot);
      }
   }
}
#endif

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      CheckZeroVectors(parlog);
      CheckSetters(parlog);
      CheckLowRankA(parlog);
      CheckScaledRhs<double>(parlog, {1.0, 1e-10, 1e-18, 1e-100, 1e+20, 0.0});
      CheckScaledRhs<float>(parlog, {1.0, 1e-05, 1e-10, 1e+10, 0.0});
      CheckOverflowRhs<double>(parlog, 1e+200);
      CheckOverflowRhs<float>(parlog, 1e+30);
      CheckNewPreconditioner(parlog);
#ifndef PARGEMSLR_DEBUG
      CheckSetupErrors(parlog);
#endif
      if(parallel_log::_grank == 0) printf(nfail ? "solver setup check failed\n" : "solver setup check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
