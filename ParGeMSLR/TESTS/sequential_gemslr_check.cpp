/* The sequential GeMSLR with every low-rank algorithm, partition and B solver: FGMRES must reach the tolerance,
 * and the low-rank correction must save iterations. */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <limits>

using namespace pargemslr;

static int nfail = 0;

static void SetValue(float &a, double re, double)  { a = re; }
static void SetValue(double &a, double re, double) { a = re; }
template <typename T>
static void SetValue(ComplexValueClass<T> &a, double re, double im) { a = ComplexValueClass<T>(re, im); }

/* number of iterations, or -1 if the solution is wrong */
template <typename T>
static int Solve(CsrMatrixClass<T> &A, int lr_option, int partition, int b_solve, int rank)
{
   typedef typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type Real;
   typedef CsrMatrixClass<T>                 Matrix;
   typedef SequentialVectorClass<T>          Vector;

   const int n = A.GetNumRowsLocal();
   const double tol = PargemslrIsDoublePrecision<T>::value ? 1e-10 : 1e-4;
   Vector x, b, r;
   x.Setup(n, true);
   b.Setup(n, true);
   r.Setup(n, true);
   for(int i = 0; i < n; i++) b[i] = T(1.0 + i % 7);

   GemslrClass<Matrix, Vector, T> precond;
   precond.SetMatrix(A);
   precond.SetPrintOption(-1);
   precond.SetNumLevels(3);
   precond.SetNumSubdomains(4);
   precond.SetPartitionOption(partition);
   precond.SetPreconditionerOption1(b_solve);
   precond.SetPreconditionerOption2(b_solve);
   precond.SetPreconditionerOptionC(b_solve);
   precond.SetIluDropTolB(1e-02);
   precond.SetIluDropTolC(1e-02);
   precond.SetIluFillLevelB(1);
   precond.SetIluFillLevelC(1);
   precond.SetInnerIterationOption(false);
   if(precond.SetLowRankOptionTopLevel(lr_option) != PARGEMSLR_SUCCESS ||
      precond.SetLowRankOptionOtherLevels(lr_option) != PARGEMSLR_SUCCESS) return -1;
   precond.SetLowRankRanksTopLevel(rank);
   precond.SetLowRankRanksOtherLevels(rank);

   FlexGmresClass<Matrix, Vector, T> solver;
   solver.SetMatrix(A);
   solver.SetPreconditioner(precond);
   solver.SetTolerance(tol);
   solver.SetKrylovSubspaceDimension(100);
   solver.SetMaxNumberIterations(100);
   solver.SetPrintOption(-1);
   pargemslr_global::_mersenne_twister_engine.seed(0);
   if(solver.Setup(x, b) != PARGEMSLR_SUCCESS || solver.Solve(x, b) != PARGEMSLR_SUCCESS) return -1;

   Real rnorm, bnorm;
   A.MatVec('N', T(-1.0), x, T(0.0), r);
   r.Axpy(T(1.0), b);
   r.Norm2(rnorm);
   b.Norm2(bnorm);
   /* Solve also returns at the iteration limit */
   return solver.GetFinalRelativeResidual() <= tol && rnorm <= 2.0 * tol * bnorm ? solver.GetNumberIterations() : -1;
}

template <typename T>
static void CheckAll(const char *type)
{
   CsrMatrixClass<T> A;
   T alpha, shift;
   SetValue(alpha, 0.1, 0.1);
   SetValue(shift, 0.1, -0.2);
   A.Laplacian(12, 12, 12, alpha, -alpha, alpha, shift);
   for(int partition : {(int)kGemslrPartitionRKway, (int)kGemslrPartitionND})
   {
      for(int b_solve : {(int)kGemslrBSolveILUT, (int)kGemslrBSolveILUK})
      {
         const int none = Solve<T>(A, kGemslrLowrankThickRestart, partition, b_solve, 0);
         for(int lr_option : {(int)kGemslrLowrankNoRestart, (int)kGemslrLowrankThickRestart, (int)kGemslrLowrankSubspaceIteration})
         {
            const int its = Solve<T>(A, lr_option, partition, b_solve, 20);
            if(none < 0 || its < 0 || its >= none)
            {
               nfail++;
               printf("FAIL %s, partition %d, B solver %d, low rank %d: %d iterations, %d without\n", type, partition, b_solve, lr_option, its, none);
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckAll<float>("float");
   CheckAll<double>("double");
   CheckAll<complexs>("complexs");
   CheckAll<complexd>("complexd");
   printf(nfail ? "sequential GeMSLR check FAILED\n" : "sequential GeMSLR check passed\n");
   PargemslrFinalize();
   return nfail != 0;
}
