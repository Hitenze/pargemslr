/* GeMSLR for matrices with very small separators */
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

   Tridiagonal(long int first, long int last, long int n, long int block)
   {
      i.push_back(0);
      for(long int row = first; row < last; row++)
      {
         for(long int col = row - 1; col <= row + 1; col++)
         {
            if(col < 0 || col >= n || col / block != row / block) continue;
            j.push_back(col);
            a.push_back(T(col == row ? 4.0 + row % 3 : (col > row ? -1.0 : -0.5)));
         }
         i.push_back((long int)j.size());
      }
   }
};

template <class MatrixType, class VectorType, typename T, typename PrecondType>
static bool Solve(MatrixType &A, VectorType &x, VectorType &b, PrecondType &precond)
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
   VectorType r(b);
   A.MatVec('N', T(-1.0), x, T(1.0), r);
   r.Norm2(norm);
   b.Norm2(normb);
   return norm <= 1e-5 * normb;
}

template <typename T>
static void CheckSequential(const char *type)
{
   typedef CsrMatrixClass<T>                      Matrix;
   typedef SequentialVectorClass<T>               Vector;

   for(int n : {1, 2, 3, 12, 40, 101})
   {
      for(int block : {1, 10, n})
      {
         Tridiagonal<T> t(0, n, n, block);
         std::vector<int> i(t.i.begin(), t.i.end()), j(t.j.begin(), t.j.end());
         Matrix A;
         A.Setup(n, n, (int)t.j.size());
         std::copy(i.begin(), i.end(), A.GetI());
         std::copy(j.begin(), j.end(), A.GetJ());
         std::copy(t.a.begin(), t.a.end(), A.GetData());
         Vector x, b;
         x.Setup(n, true);
         b.Setup(n, true);
         for(int k = 0; k < n; k++) b[k] = T(1.0 + k % 7);
         for(int partition : {(int)kGemslrPartitionRKway, (int)kGemslrPartitionND})
         {
            for(int ncomp : {2, 4})
            {
               GemslrClass<Matrix, Vector, T> precond;
               precond.SetPartitionOption(partition);
               precond.SetNumLevels(3);
               precond.SetNumSubdomains(ncomp);
               Check(Solve<Matrix, Vector, T>(A, x, b, precond), type, "local", n * 1000 + block, partition, ncomp);
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      CheckSequential<float>("float");
      CheckSequential<double>("double");
      CheckSequential<complexs>("complex float");
      CheckSequential<complexd>("complex double");
      if(parallel_log::_grank == 0) printf(nfail ? "edge cases check failed\n" : "edge cases check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
