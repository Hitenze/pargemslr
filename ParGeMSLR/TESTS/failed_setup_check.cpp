/* the solve of a preconditioner without a successful setup returns an error and leaves x alone */
#include "pargemslr.hpp"
#include <cstdio>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *type, const char *what)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s, %s\n", type, what);
   }
}

template <typename T>
static void CheckType(const char *type)
{
   typedef ParallelCsrMatrixClass<T>   Matrix;
   typedef ParallelVectorClass<T>      Vector;
   typedef CsrMatrixClass<T>           LocalMatrix;
   typedef SequentialVectorClass<T>    LocalVector;
   typedef ParallelGemslrClass<Matrix, Vector, T>                             ParGemslr;
   typedef GemslrClass<LocalMatrix, LocalVector, T>                           Gemslr;
   typedef IluClass<LocalMatrix, LocalVector, T>                              Ilu;
   typedef BlockJacobiClass<Matrix, Vector, LocalMatrix, LocalVector, T>      BlockJacobi;

   parallel_log parlog;
   Matrix A;
   A.Laplacian(8, 8, 8, 1, 1, parallel_log::_gsize, 0.0, 0.0, 0.0, 0.0, parlog);
   const int n = A.GetNumRowsLocal();
   Vector x, b;
   x.Setup(n, true, parlog);
   b.Setup(n, true, parlog);
   b.Fill(T(1.0));
   x.Fill(T(7.0));
   LocalMatrix &D = A.GetDiagMat();
   LocalVector &lx = x.GetDataVector(), &lb = b.GetDataVector();

   auto Refused = [&](int err)
   {
      bool ok = err != PARGEMSLR_SUCCESS;
      for(int i = 0; i < n; i++) ok = ok && x[i] == T(7.0);
      return ok;
   };
   auto Solved = [&](int err)
   {
      bool ok = err == PARGEMSLR_SUCCESS && (n == 0 || x[0] != T(7.0));
      x.Fill(T(7.0));
      return ok;
   };
   auto SetOptions = [&](ParGemslr &precond, int c_solve)
   {
      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = c_solve;
      precond.SetWithParameterArray(params);
   };

   {
      ParGemslr precond;
      Check(Refused(precond.Solve(x, b)), type, "parallel GeMSLR without a matrix");
      SetOptions(precond, 99);
      precond.SetMatrix(A);
      Check(Refused(precond.Solve(x, b)), type, "parallel GeMSLR without setup");
      Check(precond.Setup(x, b) != PARGEMSLR_SUCCESS, type, "setup of parallel GeMSLR fails");
      Check(Refused(precond.Solve(x, b)), type, "parallel GeMSLR after a failed setup");
      ParGemslr copy(precond);
      Check(Refused(copy.Solve(x, b)), type, "copy of parallel GeMSLR after a failed setup");
      SetOptions(precond, kGemslrCSolveILUT);
      Check(precond.Setup(x, b) == PARGEMSLR_SUCCESS && Solved(precond.Solve(x, b)), type, "parallel GeMSLR after a new setup");
      Matrix B(A);
      precond.SetMatrix(B);
      Check(Solved(precond.Solve(x, b)), type, "parallel GeMSLR keeps the last setup for another matrix");
      SetOptions(precond, 99);
      Check(precond.Setup(x, b) != PARGEMSLR_SUCCESS && Refused(precond.Solve(x, b)), type, "parallel GeMSLR, the setup for another matrix fails");
      precond.Clear();
      Check(Refused(precond.Solve(x, b)), type, "parallel GeMSLR after Clear");
   }
   {
      Gemslr precond;
      Check(precond.Setup(lx, lb) != PARGEMSLR_SUCCESS && Refused(precond.Solve(lx, lb)), type, "GeMSLR without a matrix");
      precond.SetMatrix(D);
      Check(Refused(precond.Solve(lx, lb)), type, "GeMSLR without setup");
      precond.SetPrintOption(-1);
      Check(precond.Setup(lx, lb) == PARGEMSLR_SUCCESS && Solved(precond.Solve(lx, lb)), type, "GeMSLR after a setup");
      LocalMatrix D2(D);
      precond.SetMatrix(D2);
      Check(Solved(precond.Solve(lx, lb)), type, "GeMSLR keeps the last setup for another matrix");
      precond.SetMatrixP(NULL);
      Check(precond.Setup(lx, lb) != PARGEMSLR_SUCCESS && Refused(precond.Solve(lx, lb)), type, "GeMSLR, the setup without a matrix fails");
   }
   {
      Ilu ilu;
      Check(ilu.Setup(lx, lb) != PARGEMSLR_SUCCESS && Refused(ilu.Solve(lx, lb)), type, "ILU without a matrix");
      Check(Refused(ilu.SolveMultiRhs(1, lx.GetData(), n, lb.GetData(), n)), type, "ILU with multiple right-hand sides without a matrix");
      ilu.SetMatrix(D);
      ilu.SetPermutationOption(kIluReorderingDdpq);
      Check(ilu.Setup(lx, lb) != PARGEMSLR_SUCCESS && Refused(ilu.Solve(lx, lb)), type, "ILU after a failed setup");
      Check(Refused(ilu.SolveMultiRhs(1, lx.GetData(), n, lb.GetData(), n)), type, "ILU with multiple right-hand sides after a failed setup");
      BlockJacobi precond;
      precond.SetMatrix(A);
      precond.SetLocalPreconditioner(ilu);
      Check(precond.Setup(x, b) != PARGEMSLR_SUCCESS && Refused(precond.Solve(x, b)), type, "block Jacobi after a failed setup");
      ilu.SetPermutationOption(kIluReorderingNo);
      Check(precond.Setup(x, b) == PARGEMSLR_SUCCESS && Solved(precond.Solve(x, b)), type, "block Jacobi after a new setup");
      Check(Solved(ilu.SolveMultiRhs(1, lx.GetData(), n, lb.GetData(), n)), type, "ILU with multiple right-hand sides after a setup");
   }
   {
      /* only the last rank fails, all ranks return the error */
      const bool last = parallel_log::_grank == parallel_log::_gsize - 1;
      Ilu ilu;
      ilu.SetPermutationOption(last ? kIluReorderingDdpq : kIluReorderingNo);
      BlockJacobi precond;
      precond.SetMatrix(A);
      precond.SetLocalPreconditioner(ilu);
      FlexGmresClass<Matrix, Vector, T> solver;
      solver.SetMatrix(A);
      solver.SetPrintOption(-1);
      solver.SetPreconditioner(precond);
      Check(precond.Setup(x, b) != PARGEMSLR_SUCCESS && Refused(precond.Solve(x, b)), type, "block Jacobi, the setup fails on one rank");
      Check(solver.Setup(x, b) != PARGEMSLR_SUCCESS && Refused(solver.Solve(x, b)), type, "FGMRES, the setup fails on one rank");
      if(last) ilu.SetPermutationOption(kIluReorderingNo);
      Check(solver.Setup(x, b) == PARGEMSLR_SUCCESS && Solved(solver.Solve(x, b)), type, "FGMRES with block Jacobi after a new setup");
      if(last) ilu.Clear();
      solver.SetMaxNumberIterations(3);
      Check(solver.Solve(x, b) != PARGEMSLR_SUCCESS, type, "FGMRES, the preconditioner fails on one rank");
      x.Fill(T(7.0));
   }
   {
      /* FGMRES with a new preconditioner and no new setup */
      ParGemslr precond, precond2;
      SetOptions(precond, kGemslrCSolveILUT);
      SetOptions(precond2, kGemslrCSolveILUT);
      precond.SetMatrix(A);
      precond2.SetMatrix(A);
      FlexGmresClass<Matrix, Vector, T> solver;
      solver.SetMatrix(A);
      solver.SetPrintOption(-1);
      solver.SetPreconditioner(precond);
      Check(solver.Setup(x, b) == PARGEMSLR_SUCCESS && Solved(solver.Solve(x, b)), type, "FGMRES");
      solver.SetPreconditioner(precond2);
      Check(solver.Solve(x, b) != PARGEMSLR_SUCCESS, type, "FGMRES with a preconditioner without setup");
      x.Fill(T(7.0));
      Check(solver.Setup(x, b) == PARGEMSLR_SUCCESS && Solved(solver.Solve(x, b)), type, "FGMRES after the setup of the new preconditioner");
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckType<float>("float");
   CheckType<double>("double");
   CheckType<complexs>("complexs");
   CheckType<complexd>("complexd");
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "failed setup checks failed" : "failed setup checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
