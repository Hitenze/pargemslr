/* GeMSLR for matrices with very small separators, or with an ILU that overflows */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *type, const char *name, int a, int b, int c)
{
   int local = ok, global;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(global) return;
   nfail++;
   if(parallel_log::_grank == 0) printf("FAIL %s %s, case %d %d %d\n", type, name, a, b, c);
}

/* tridiagonal matrix of n rows, not coupled between blocks of the given size */
template <typename T>
struct Tridiagonal
{
   std::vector<long int> i, j;
   std::vector<T>        a;

   Tridiagonal(long int first, long int last, long int n, long int block, double offd)
   {
      i.push_back(0);
      for(long int row = first; row < last; row++)
      {
         for(long int col = row - 1; col <= row + 1; col++)
         {
            if(col < 0 || col >= n || col / block != row / block) continue;
            j.push_back(col);
            a.push_back(T(col == row ? 4.0 + row % 3 : (col > row ? -offd : -0.5 * offd)));
         }
         i.push_back((long int)j.size());
      }
   }
};

template <class MatrixType, class VectorType, typename T, typename PrecondType>
static bool Solve(MatrixType &A, VectorType &x, VectorType &b, PrecondType &precond, bool overflow)
{
   typedef typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type RealDataType;
   FlexGmresClass<MatrixType, VectorType, T> solver;
   RealDataType norm, normb;
   x.Fill(T(0.0));
   precond.SetMatrix(A);
   precond.SetPrintOption(-1);
   solver.SetMatrix(A);
   solver.SetPreconditioner(precond);
   solver.SetPrintOption(-1);
   solver.SetMaxNumberIterations(20);
   if(solver.Setup(x, b) != PARGEMSLR_SUCCESS) return false;
   solver.Solve(x, b);
   if(overflow) return true;
   VectorType r(b);
   A.MatVec('N', T(-1.0), x, T(1.0), r);
   r.Norm2(norm);
   b.Norm2(normb);
   return norm <= 1e-5 * normb;
}

template <typename PrecondType>
static void SetOptions(PrecondType &precond, int partition, int ncomp, int low_rank)
{
   precond.SetPartitionOption(partition);
   precond.SetNumLevels(3);
   precond.SetNumSubdomains(ncomp);
   precond.SetLowRankOptionTopLevel(low_rank);
   precond.SetLowRankOptionOtherLevels(low_rank);
}

template <typename T>
static void CheckAll(const char *type, double large, parallel_log &parlog)
{
   typedef CsrMatrixClass<T>                      LocalMatrix;
   typedef SequentialVectorClass<T>               LocalVector;
   typedef ParallelCsrMatrixClass<T>              Matrix;
   typedef ParallelVectorClass<T>                 Vector;

   int np, myid;
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);

   for(int n : {0, 1, 2, 3, 12, 40, 101})
   {
      for(int block : {1, 10, (n + np - 1) / np, n, -n})
      {
         if(block == 0) continue;
         const bool overflow = block < 0;
         Tridiagonal<T> t(0, n, n, std::abs(block), overflow ? large : 1.0);
         std::vector<int> i(t.i.begin(), t.i.end()), j(t.j.begin(), t.j.end());
         LocalMatrix A;
         A.Setup(n, n, (int)t.j.size());
         std::copy(i.begin(), i.end(), A.GetI());
         std::copy(j.begin(), j.end(), A.GetJ());
         std::copy(t.a.begin(), t.a.end(), A.GetData());
         LocalVector x, b;
         x.Setup(n, true);
         b.Setup(n, true);
         for(int k = 0; k < n; k++) b[k] = T(1.0 + k % 7);

         std::vector<long int> starts(np + 1);
         for(int p = 0; p <= np; p++) starts[p] = (long int)n * p / np;
         const int n_local = (int)(starts[myid + 1] - starts[myid]);
         Tridiagonal<T> pt(starts[myid], starts[myid + 1], n, std::abs(block), overflow ? large : 1.0);
         Matrix pA;
         pt.j.reserve(1);
         pt.a.reserve(1);
         pA.ReadFromDistributedCSR(starts.data(), 0, pt.i.data(), pt.j.data(), pt.a.data(), parlog);
         Vector px, pb;
         px.Setup(n_local, true, parlog);
         pb.Setup(n_local, true, parlog);
         for(int k = 0; k < n_local; k++) pb[k] = T(1.0 + (starts[myid] + k) % 7);

         for(int partition : {(int)kGemslrPartitionRKway, (int)kGemslrPartitionND})
         {
            for(int ncomp : {2, 4})
            {
               for(int low_rank : {(int)kGemslrLowrankThickRestart, (int)kGemslrLowrankSubspaceIteration})
               {
                  GemslrClass<LocalMatrix, LocalVector, T> precond;
                  SetOptions(precond, partition, ncomp, low_rank);
                  Check(Solve<LocalMatrix, LocalVector, T>(A, x, b, precond, overflow), type, "sequential", n, block, partition * 100 + ncomp * 10 + low_rank);

                  for(int option : {(int)kGemslrGlobalPrecondESMSLR, (int)kGemslrGlobalPrecondGeMSLR})
                  {
                     ParallelGemslrClass<Matrix, Vector, T> pprecond;
                     SetOptions(pprecond, partition, ncomp, low_rank);
                     pprecond.SetGlobalPrecondOption(option);
                     Check(Solve<Matrix, Vector, T>(pA, px, pb, pprecond, overflow), type, option == kGemslrGlobalPrecondGeMSLR ? "GeMSLR" : "ESCHUR",
                           n, block, partition * 100 + ncomp * 10 + low_rank);
                  }
               }
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      CheckAll<float>("float", 1e30, parlog);
      CheckAll<double>("double", 1e200, parlog);
      CheckAll<complexs>("complex float", 1e30, parlog);
      CheckAll<complexd>("complex double", 1e200, parlog);
      if(parallel_log::_grank == 0) printf(nfail ? "edge cases check failed\n" : "edge cases check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
