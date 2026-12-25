/* Block low-rank setup: the block matvec must agree with the single one on every level, and every low-rank
 * option must converge with a block size. */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace pargemslr;

template <typename T>
static int Check(const char *name, int nx, int ny, int nz, double alpha, double shift, int nlev, int ncomp, int gp, int solve_option, int lr_option, int block, int maxits_ref)
{
   typedef typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type Real;
   typedef ParallelCsrMatrixClass<T>                              MatrixType;
   typedef ParallelVectorClass<T>                                 VectorType;
   typedef ParallelGemslrClass<MatrixType, VectorType, T>         PrecondType;
   
   const Real     eps = std::numeric_limits<Real>::epsilon();
   int            np, myid, bad = 0;
   MPI_Comm       comm;
   parallel_log   parlog;
   parlog.GetMpiInfo(np, myid, comm);
   
   MatrixType A;
   A.LaplacianWithPartition( nx, ny, nz, 1, np, 1, 2, 2, 1, T(alpha), T(alpha), T(-alpha), T(shift), parlog);
   A.SetupMatvec();
   int n = A.GetNumRowsLocal();
   
   VectorType x, b;
   x.Setup( n, true, parlog);
   b.Setup( n, true, parlog);
   x.Fill(T(1.0));
   A.MatVec( 'N', T(1.0), x, T(0.0), b);
   x.Fill(T(0.0));
   
   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   
   PrecondType precond;
   precond.SetMatrixP(&A);
   precond.SetWithParameterArray(params);
   precond.SetSolveLocation(kMemoryHost);
   precond.SetPrintOption(0);
   precond.SetGlobalPrecondOption(gp);
   precond.SetNumLevels(nlev);
   precond.SetNumSubdomains(ncomp);
   precond.SetSolveOption(solve_option);
   precond.SetIluDropTolB(1e-3);
   precond.SetLowRankOptionTopLevel(lr_option);
   precond.SetLowRankOptionOtherLevels(lr_option);
   precond.SetLowRankRanksTopLevel(12);
   precond.SetLowRankRanksOtherLevels(6);
   precond.SetLowRankMaxNumberIterationsTopLevel(lr_option == kGemslrLowrankSubspaceIteration ? 3 : 6);
   precond.SetLowRankMaxNumberIterationsOtherLevels(lr_option == kGemslrLowrankSubspaceIteration ? 3 : 6);
   precond.SetLowRankThresholdTopLevel(1e-2);
   precond.SetLowRankThresholdOtherLevels(1e-2);
   precond.SetLowRankBlockSize(block);
   
   FlexGmresClass<MatrixType, VectorType, T> solver;
   solver.SetMatrixP(&A);
   solver.SetWithParameterArray(params);
   solver.SetSolveLocation(kMemoryHost);
   solver.SetPrintOption(0);
   solver.SetPreconditionerP(&precond);
   solver.SetTolerance(PargemslrIsDoublePrecision<T>::value ? 1e-8 : 1e-4);
   solver.SetMaxNumberIterations(200);
   solver.Setup( x, b);
   
   /* the block matvec against the single one, with room between the columns; after the setup MatVec skips the L solve
    * with kGemslrUSolve, the block version is for the setup phase only */
   int nlev_used = solve_option == kGemslrUSolve ? 0 : (int)precond._levs_v.size();
   for(int level = 0 ; level < nlev_used-1 ; level ++)
   {
      if(precond._levs_v[level]._E_mat.GetNumRowsGlobal() == 0)
      {
         continue;
      }
      ParallelGemslrEBFCMatrixClass<MatrixType, VectorType, T> &G = precond._levs_v[level]._EBFC;
      const int      nl = precond.GetNumRows(level), nrhs = 11, ld = nl + 2;
      const T        mark(-5.0);
      SequentialVectorClass<T> X, Y;
      X.Setup( ld*nrhs, true);
      Y.Setup( ld*nrhs, true);
      X.Rand();
      Y.Fill(mark);
      bad += G.MatMat( nrhs, X.GetData(), ld, Y.GetData(), ld) != PARGEMSLR_SUCCESS;
      VectorType xk, yk;
      G.SetupVectorPtrStr(xk);
      G.SetupVectorPtrStr(yk);
      std::vector<T> y1(nl+1);
      for(int k = 0 ; k < nrhs ; k ++)
      {
         xk.UpdatePtr( X.GetData()+k*ld, kMemoryHost);
         yk.UpdatePtr( y1.data(), kMemoryHost);
         G.MatVec( 'N', T(1.0), xk, T(0.0), yk);
         Real err[2] = {Real(), Real()};
         for(int i = 0 ; i < nl ; i ++)
         {
            Real d = PargemslrAbs( T(Y.GetData()[k*ld+i] - y1[i])), a = PargemslrAbs(X.GetData()[k*ld+i]);
            err[0] += d*d;
            err[1] += a*a;
         }
         bad += Y.GetData()[k*ld+nl] != mark || Y.GetData()[k*ld+nl+1] != mark;
         PargemslrMpiAllreduceInplace( err, 2, MPI_SUM, comm);
         if(!(std::sqrt(err[0]) <= Real(1e4)*eps*std::sqrt(err[1])))
         {
            bad ++;
            if(myid == 0)
            {
               printf("  level %d column %d: difference %e\n", level, k, (double)std::sqrt(err[0]/err[1]));
            }
         }
      }
   }
   
   solver.Solve( x, b);
   int its = solver.GetNumberIterations();
   for(int i = 0 ; i < n ; i ++)
   {
      bad += !(PargemslrAbs( T(x.GetData()[i] - T(1.0))) < (PargemslrIsDoublePrecision<T>::value ? 1e-4 : 5e-2));
   }
   PargemslrMpiAllreduceInplace( &bad, 1, MPI_SUM, comm);
   bad += its > maxits_ref;
   if(bad != 0 && myid == 0)
   {
      printf("FAILED %s %d %d %d gp %d solve %d lr %d block %d: %d wrong, %d iterations\n", name, nx, ny, nz, gp, solve_option, lr_option, block, bad, its);
   }
   return bad != 0;
}

template <typename T>
static int CheckType(const char *name)
{
   int bad = 0;
   const int lr[3] = {kGemslrLowrankNoRestart, kGemslrLowrankThickRestart, kGemslrLowrankSubspaceIteration};
   for(int i = 0 ; i < 3 ; i ++)
   {
      for(int block : {1, 3, 8, 40})
      {
         bad += Check<T>( name, 12, 12, 12, 0.05, 0.0, 3, 8, kGemslrGlobalPrecondGeMSLR, kGemslrLUSolve, lr[i], block, 60);
      }
      bad += Check<T>( name, 40, 40, 1, 0.0, 0.0, 4, 8, kGemslrGlobalPrecondGeMSLR, kGemslrUSolve, lr[i], 8, 100);
      bad += Check<T>( name, 12, 12, 12, 0.0, 0.0, 3, 8, kGemslrGlobalPrecondGeMSLR, kGemslrMulSolve, lr[i], 8, 60);
      bad += Check<T>( name, 12, 12, 12, 0.0, 0.0, 3, 8, kGemslrGlobalPrecondESMSLR, kGemslrLUSolve, lr[i], 8, 60);
      bad += Check<T>( name, 3, 4, 2, 0.0, 0.0, 3, 4, kGemslrGlobalPrecondGeMSLR, kGemslrLUSolve, lr[i], 8, 60);
   }
   return bad;
}

int main(int argc, char *argv[])
{
   PargemslrInit(&argc, &argv);
   int myid, bad = CheckType<float>("float") + CheckType<double>("double") + CheckType<complexs>("complexs") + CheckType<complexd>("complexd");
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if(myid == 0)
   {
      printf(bad ? "Block low-rank check failed\n" : "Block low-rank check passed\n");
   }
   PargemslrFinalize();
   return bad != 0;
}
