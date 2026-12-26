/* partial ILUT without dropping: compare S with the dense Schur complement, also when C has rows without a diagonal entry */
#include "pargemslr.hpp"
#include <cstdio>
#include <vector>

using namespace pargemslr;

template <typename T> static T Value(double re, double) { return T(re); }
template <> complexs Value<complexs>(double re, double im) { return complexs((float)re, (float)im); }
template <> complexd Value<complexd>(double re, double im) { return complexd(re, im); }

/* In C, rows i % 3 == 0 have a diagonal, i % 3 == 1 get it only by fill, i % 3 == 2 never.
 * The unknowns are counted from 'shift', so each kind of row comes first in S once.
 */
template <typename T>
static std::vector<T> MakeDense(int n, int nB, int shift)
{
   std::vector<T> A(n * n, T(0.0));
   for(int i = 0; i < n; i++)
   {
      int kind = (i - nB + shift) % 3;
      for(int j = 0; j < n; j++)
      {
         T v = Value<T>(1.0 / (1.0 + i + 2.0 * j), 0.5 / (2.0 + 3.0 * i + j));
         if(i < nB && j < nB)
         {
            if(i == j) A[i * n + j] = Value<T>(3.0 + i % 5, 1.0);
            else if((3 * i + j) % 7 == 0) A[i * n + j] = v;
         }
         else if(i < nB)
         {
            if(i % (n - nB) == j - nB || (i + j) % 5 == 0) A[i * n + j] = v;
         }
         else if(j < nB)
         {
            if(kind != 2 && (j % (n - nB) == i - nB || (i + 2 * j) % 6 == 0)) A[i * n + j] = v;
         }
         else if(i == j)
         {
            if(kind == 0) A[i * n + j] = Value<T>(4.0, -1.0);
         }
         else if((i + 2 * j) % 4 == 0)
         {
            A[i * n + j] = v;
         }
      }
   }
   return A;
}

template <typename T>
static int CheckSchur(const char *type, int n, int nB, int shift, bool permute, double complex_shift, double tol)
{
   int m = n - nB;
   std::vector<T> D = MakeDense<T>(n, nB, shift);
   CsrMatrixClass<T> A;
   SequentialVectorClass<T> x, b;
   IluClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T> ilu;
   std::vector<int> perm(n), rperm(n);
   for(int i = 0; i < n; i++)
   {
      perm[i] = permute ? (7 * i + 3) % n : i;
      rperm[perm[i]] = i;
   }
   int nnz = 0;
   for(const T &v : D) nnz += (v != T(0.0));
   A.Setup(n, n, nnz);
   nnz = 0;
   A.GetI()[0] = 0;
   for(int i = 0; i < n; i++)
   {
      for(int j = 0; j < n; j++)
      {
         T v = D[rperm[i] * n + rperm[j]];
         if(v != T(0.0))
         {
            A.GetJ()[nnz] = j;
            A.GetData()[nnz++] = v;
         }
      }
      A.GetI()[i + 1] = nnz;
   }

   ilu.SetMatrix(A);
   ilu.SetOption(kIluOptionPartialILUT);
   ilu.SetPermutationOption(kIluReorderingInput);
   ilu.GetRowPermutationVector().Setup(n);
   for(int i = 0; i < n; i++) ilu.GetRowPermutationVector()[i] = perm[i];
   ilu.SetDropTolerance(0.0);
   ilu.SetDropToleranceEF(0.0);
   ilu.SetDropToleranceS(0.0);
   ilu.SetMaxNnzPerRow(n + 1);
   ilu.SetMaxNnzPerRowSPart(n + 1);
   ilu.SetNB(nB);
   ilu.SetIluComplexShift(complex_shift);
   int err = ilu.Setup(x, b);
   if(err != PARGEMSLR_SUCCESS)
   {
      std::fprintf(stderr, "%s nB %d shift %d: setup error %d\n", type, nB, shift, err);
      return 1;
   }

   /* the shift is relative to the average diagonal entry of B, real matrices have none */
   double diag = 0.0;
   for(int k = 0; k < nB; k++) diag += PargemslrAbs(D[k * n + k]) / nB;
   for(int k = 0; k < nB; k++) D[k * n + k] += Value<T>(0.0, complex_shift * diag);

   for(int k = 0; k < nB; k++)
   {
      for(int i = k + 1; i < n; i++)
      {
         T l = D[i * n + k] / D[k * n + k];
         for(int j = k; j < n; j++) D[i * n + j] -= l * D[k * n + j];
      }
   }

   CsrMatrixClass<T> &S = ilu.GetS();
   for(int i = 0; i < m; i++)
   {
      std::vector<T> row(m, T(0.0));
      std::vector<int> count(m, 0);
      int k1 = S.GetI()[i], k2 = S.GetI()[i + 1];
      bool ok = k1 < k2 && S.GetJ()[k1] == i;
      for(int k = k1; ok && k < k2; k++)
      {
         int j = S.GetJ()[k];
         ok = j >= 0 && j < m && count[j]++ == 0;
         if(ok) row[j] = S.GetData()[k];
      }
      for(int j = 0; ok && j < m; j++) ok = PargemslrAbs(row[j] - D[(i + nB) * n + j + nB]) <= tol;
      if(!ok)
      {
         std::fprintf(stderr, "%s nB %d shift %d perm %d: wrong row %d of S\n", type, nB, shift, (int)permute, i);
         return 1;
      }
   }
   return 0;
}

template <typename T>
static int CheckType(const char *type, double tol)
{
   int nfail = 0;
   const int n = 40;
   for(int nB : {0, 1, 25, 39, 40})
   {
      for(int shift = 0; shift < 3; shift++)
      {
         nfail += CheckSchur<T>(type, n, nB, shift, false, 0.0, tol);
         nfail += CheckSchur<T>(type, n, nB, shift, true, 0.0, tol);
         nfail += CheckSchur<T>(type, n, nB, shift, true, 0.5, tol);
      }
   }
   return nfail;
}

int main(int argc, char **argv)
{
   int err = PargemslrInit(&argc, &argv);
   if(err != PARGEMSLR_SUCCESS)
   {
      return err;
   }
   int nfail = CheckType<float>("float", 1e-4) + CheckType<double>("double", 1e-12);
   nfail += CheckType<complexs>("complexs", 1e-4) + CheckType<complexd>("complexd", 1e-12);
   if(nfail == 0)
   {
      std::printf("Partial ILUT check passed\n");
   }
   PargemslrFinalize();
   return nfail == 0 ? 0 : 1;
}
