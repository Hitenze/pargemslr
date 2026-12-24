/* corner cases of the ILU setup */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>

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

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckComplexShift<complexs>();
   CheckComplexShift<complexd>();
   PargemslrFinalize();
   if(nfail == 0) printf("ILU setup check passed\n");
   return nfail > 0;
}
