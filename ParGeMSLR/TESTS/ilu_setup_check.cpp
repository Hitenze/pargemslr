/* corner cases of the ILU setup */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *what)
{
   if(!ok)
   {
      nfail++;
      printf("FAIL %s\n", what);
   }
}

/* the complex shift is 0.01 times the average diagonal, also after the supernodal ILU declined and in the second setup */
template <typename T>
static void CheckComplexShift()
{
   typedef CsrMatrixClass<T>           Matrix;
   typedef SequentialVectorClass<T>    Vector;

   Matrix A;
   A.Laplacian(16, 16, 16, T(0.0), T(0.0), T(0.0), T(0.0));
   for(int i = 0; i < A.GetNumNonzeros(); i++) A.GetData()[i] *= T(100.0);
   const int n = A.GetNumRowsLocal();

   for(int supernodal : {(int)kIluSupernodalNever, (int)kIluSupernodalAuto, (int)kIluSupernodalAlways})
   {
      IluClass<Matrix, Vector, T> ilu;
      ilu.SetIluComplexShift(0.01);
      Vector x, b;
      x.Setup(n, true);
      b.Setup(n, true);
      for(int setup = 0; setup < 2; setup++)
      {
         /* Clear resets the options but not the shift */
         ilu.Clear();
         ilu.SetMatrix(A);
         ilu.SetSupernodalOption(supernodal);
         ilu.SetDropTolerance(1e-05);
         ilu.SetMaxNnzPerRow(supernodal == kIluSupernodalAlways ? n : 10);
         ilu.SetSupernodalFallback(true);
         ilu.SetPermutationOption(kIluReorderingRcm);
         ilu.Setup(x, b);
         Check(ilu.GetSupernodalUsed() == (supernodal == kIluSupernodalAlways), "the supernodal ILU is used or declined");
         const T pivot = T(1.0) / ilu.GetD()[0];
         if(std::abs(pivot.Real() - 600.0) > 1e-02 || std::abs(pivot.Imag() - 6.0) > 1e-02)
         {
            nfail++;
            printf("FAIL complex shift, supernodal option %d, setup %d: first pivot %g + %gi, not 600 + 6i\n", supernodal, setup, (double)pivot.Real(), (double)pivot.Imag());
         }
      }
   }
}

/* rows that fill in at the end need much more memory than the first guess */
template <typename T>
static void CheckMemoryGrowth()
{
   const int n = 60, last = 5;
   CsrMatrixClass<T> A;
   A.Setup(n, n, 3 * n);
   int nnz = 0;
   auto add = [&](int j, double value)
   {
      A.GetJ()[nnz] = j;
      A.GetData()[nnz++] = T(value);
   };
   A.GetI()[0] = 0;
   for(int i = 0; i < n; i++)
   {
      if(i >= n - last) add(0, 1.0);
      add(i, 2.0);
      if(i < n - last - 1) add(i + 1, 1.9);
      A.GetI()[i + 1] = nnz;
   }
   A.SetNumNonzeros();

   /* the last one overflows an int in rows times entries per row */
   for(int max_row_nnz : {n, 100, 100000000})
   {
      IluClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T> ilu;
      ilu.SetMatrix(A);
      ilu.SetSupernodalOption(kIluSupernodalNever);
      ilu.SetPermutationOption(kIluReorderingNo);
      ilu.SetDropTolerance(0.0);
      ilu.SetMaxNnzPerRow(max_row_nnz);
      SequentialVectorClass<T> x, b, r;
      x.Setup(n, true);
      b.Setup(n, true);
      for(int i = 0; i < n; i++) b[i] = T(1.0 + i % 7);
      Check(ilu.Setup(x, b) == PARGEMSLR_SUCCESS && ilu.Solve(x, b) == PARGEMSLR_SUCCESS, "setup of rows that fill in");
      r = b;
      A.MatVec('N', T(-1.0), x, T(1.0), r);
      double norm;
      r.Norm2(norm);
      Check(norm < 1e-04, "complete factors of rows that fill in");
   }
}

#ifndef PARGEMSLR_DEBUG
/* an unknown reordering is an error, also after the supernodal ILU declined */
static void CheckSetupError()
{
   matrix_csr_double A;
   A.Laplacian(16, 16, 16, 0.0, 0.0, 0.0, 0.0);
   for(int option : {(int)kIluOptionILUT, (int)kIluOptionILUK})
   {
      for(double droptol : {1e-02, 1e-05})
      {
         precond_ilu_csr_seq_double ilu;
         vector_seq_double x, b;
         ilu.SetMatrix(A);
         ilu.SetOption(option);
         ilu.SetDropTolerance(droptol);
         ilu.SetMaxNnzPerRow(10);
         ilu.SetSupernodalFallback(true);
         ilu.SetPermutationOption(99);
         Check(ilu.Setup(x, b) == PARGEMSLR_ERROR_INVALED_OPTION && !ilu.IsReady(), "unknown reordering");
         ilu.SetPermutationOption(kIluReorderingRcm);
         Check(ilu.Setup(x, b) == PARGEMSLR_SUCCESS && ilu.IsReady(), "setup after an error");
      }
   }
}
#endif

/* the time of RCM must not grow with the square of the number of components */
static void CheckRcmComponents()
{
   const int n = 400000;
   matrix_csr_double A;
   A.Setup(n, n, 2 * n);
   int nnz = 0;
   A.GetI()[0] = 0;
   for(int i = 0; i < n; i++)
   {
      /* pairs and single nodes */
      A.GetJ()[nnz] = i;
      A.GetData()[nnz++] = 2.0;
      if(i % 3 < 2)
      {
         A.GetJ()[nnz] = i % 3 == 0 ? (i + 1 < n ? i + 1 : i - 1) : i - 1;
         A.GetData()[nnz++] = 1.0;
      }
      A.GetI()[i + 1] = nnz;
   }
   A.SetNumNonzeros();
   vector_int perm;
   CsrMatrixRcmHost(A, perm);
   std::vector<bool> found(n, false);
   int num = 0;
   for(int i = 0; i < perm.GetLengthLocal(); i++)
   {
      if(perm[i] >= 0 && perm[i] < n && !found[perm[i]])
      {
         found[perm[i]] = true;
         num++;
      }
   }
   Check(perm.GetLengthLocal() == n && num == n, "RCM of many components");
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckComplexShift<complexs>();
   CheckComplexShift<complexd>();
   CheckMemoryGrowth<float>();
   CheckMemoryGrowth<double>();
   CheckMemoryGrowth<complexd>();
   CheckRcmComponents();
#ifndef PARGEMSLR_DEBUG
   CheckSetupError();
#endif
   PargemslrFinalize();
   if(nfail == 0) printf("ILU setup check passed\n");
   return nfail > 0;
}
