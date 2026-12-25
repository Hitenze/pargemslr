/* SolveMultiRhs must give exactly what Solve gives, for every type, factorization and number of right-hand sides. */
#include "pargemslr.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pargemslr;

template <typename T>
static int CheckOne(int nx, int option, int perm_option, double droptol, int lfil)
{
   typedef CsrMatrixClass<T>                                   MatrixType;
   typedef SequentialVectorClass<T>                            VectorType;
   
   MatrixType A;
   A.Laplacian(nx, nx, nx, T(0.1), T(0.2), T(-0.1), T(0.05));
   int n = A.GetNumRowsLocal();
   
   IluClass<MatrixType, VectorType, T> ilu;
   ilu.SetMatrix(A);
   ilu.SetOption(option);
   ilu.SetPermutationOption(perm_option);
   ilu.SetDropTolerance(droptol);
   ilu.SetMaxNnzPerRow(lfil);
   ilu.SetLevelOfFill(1);
   
   const int maxrhs = 19, pad = 3;
   int ld = n + pad, bad = 0;
   VectorType dummyx, dummyb;
   dummyx.Setup(n, true);
   dummyb.Setup(n, true);
   if(ilu.Setup(dummyx, dummyb) != PARGEMSLR_SUCCESS)
   {
      return 1;
   }
   
   VectorType B, X, Y;
   B.Setup(ld*maxrhs, true);
   X.Setup(ld*maxrhs, true);
   Y.Setup(ld*maxrhs, true);
   B.Rand();
   for(int k = 0 ; k < maxrhs ; k ++)
   {
      VectorType xk, bk;
      xk.SetupPtr(X.GetData()+k*ld, n, kMemoryHost);
      bk.SetupPtr(B.GetData()+k*ld, n, kMemoryHost);
      ilu.Solve(xk, bk);
   }
   
   int counts[] = {0, 1, 2, 7, 8, 9, 10, 16, 17, 19};
   for(int c : counts)
   {
      T mark(-7.0);
      Y.Fill(mark);
      bad += ilu.SolveMultiRhs(c, Y.GetData(), ld, B.GetData(), ld) != PARGEMSLR_SUCCESS;
      for(int k = 0 ; k < maxrhs ; k ++)
      {
         T *y = Y.GetData()+k*ld;
         if(k < c)
         {
            bad += memcmp(y, X.GetData()+k*ld, n*sizeof(T)) != 0;
         }
         /* nothing outside the first n rows and c columns may change */
         for(int i = k < c ? n : 0 ; i < ld ; i ++)
         {
            bad += y[i] != mark;
         }
      }
   }
   return bad;
}

template <typename T>
static int CheckType(const char *name)
{
   struct { const char *name; int option, perm; double tol; int lfil; } cases[] = {
      {"ILUT RCM",        kIluOptionILUT, kIluReorderingRcm, 1e-3, 50},
      {"ILUT no perm",    kIluOptionILUT, kIluReorderingNo,  1e-2, 20},
      {"ILUT ddPQ",       kIluOptionILUT, kIluReorderingDdpq, 1e-3, 50},
      {"supernodal",      kIluOptionILUT, kIluReorderingRcm, 1e-6, 5000},
      {"ILUK",            kIluOptionILUK, kIluReorderingRcm, 1e-3, 50}};
   int bad = 0;
   for(auto &c : cases)
   {
      for(int nx = 1 ; nx <= 9 ; nx += 4)
      {
         int b = CheckOne<T>(nx, c.option, c.perm, c.tol, c.lfil);
         if(b)
         {
            printf("%s %s nx %d: %d wrong\n", name, c.name, nx, b);
         }
         bad += b;
      }
   }
   return bad;
}

int main(int argc, char *argv[])
{
   PargemslrInit(&argc, &argv);
   int bad = CheckType<float>("float") + CheckType<double>("double") + CheckType<complexs>("complexs") + CheckType<complexd>("complexd");
   printf(bad ? "ILU multi-RHS check failed\n" : "ILU multi-RHS check passed\n");
   PargemslrFinalize();
   return bad != 0;
}
