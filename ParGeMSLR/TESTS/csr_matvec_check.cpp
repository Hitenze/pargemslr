/* y = alpha*op(A)*x + beta*y on the host against a plain loop. All values are small multiples of 0.5, so the results are exact. */
#include "pargemslr.hpp"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

using namespace pargemslr;

template <typename T>
static typename std::enable_if<!PargemslrIsComplex<T>::value, T>::type Entry(int re, int)
{
   return T(re);
}

template <typename T>
static typename std::enable_if<PargemslrIsComplex<T>::value, T>::type Entry(int re, int im)
{
   return T(re, im);
}

template <typename T>
static std::vector<T> Entries(int n, unsigned &seed)
{
   std::vector<T> v(n);
   for(int i = 0 ; i < n ; i ++)
   {
      seed = seed*1103515245u + 12345u;
      v[i] = Entry<T>((int)(seed>>16)%7 - 3, (int)(seed>>20)%5 - 2);
   }
   return v;
}

/* returns the number of wrong products */
template <typename T>
static int CheckProduct(int m, int n, const std::vector<int> &ia, const std::vector<int> &ja, const std::vector<T> &aa,
                        char trans, T alpha, T beta, unsigned seed)
{
   const int      lx = trans == 'N' ? n : m, ly = trans == 'N' ? m : n;
   std::vector<T> x = Entries<T>(lx, seed), y = Entries<T>(ly, seed), exact(ly);
   const std::vector<T> y0 = y;

   for(int i = 0 ; i < ly ; i ++)
   {
      exact[i] = beta*y[i];
      if(beta == T(0.0))
      {
         /* y is not read */
         y[i] = T(std::numeric_limits<float>::quiet_NaN());
      }
   }
   for(int i = 0 ; i < m ; i ++)
   {
      for(int j = ia[i] ; j < ia[i+1] ; j ++)
      {
         if(trans == 'N')
         {
            exact[i] += alpha*aa[j]*x[ja[j]];
         }
         else
         {
            exact[ja[j]] += alpha*(trans == 'C' ? PargemslrConj(aa[j]) : aa[j])*x[i];
         }
      }
   }

   /* a matrix without entries has no arrays */
   int bad = CsrMatrixPMatVecHost(ia.data(), ja.empty() ? NULL : ja.data(), aa.empty() ? NULL : aa.data(),
                                  m, n, trans, alpha, x.data(), beta, y.data()) != PARGEMSLR_SUCCESS;
   for(int i = 0 ; i < ly ; i ++)
   {
      bad |= !(y[i] == exact[i]);
   }

   /* x and y are the same vector, so beta*x is added in place of beta*y */
   std::vector<T> z(std::max(lx, ly)), z0;
   for(int i = 0 ; i < (int)z.size() ; i ++)
   {
      z[i] = i < lx ? x[i] : T(1.0);
   }
   z0 = z;
   bad |= CsrMatrixPMatVecHost(ia.data(), ja.empty() ? NULL : ja.data(), aa.empty() ? NULL : aa.data(),
                               m, n, trans, alpha, z.data(), beta, z.data()) != PARGEMSLR_SUCCESS;
   for(int i = 0 ; i < ly ; i ++)
   {
      bad |= !(z[i] == exact[i] - beta*y0[i] + beta*z0[i]);
   }
   return bad;
}

template <typename T>
static int CheckMatrix(const char *type, int m, int n, int max_nnz)
{
   const char        trans[] = {'N', 'T', 'C'};
   const T           alphas[] = {T(1.0), T(-1.0), T(0.0), Entry<T>(2, 1)};
   const T           betas[] = {T(0.0), T(1.0), T(-0.5), Entry<T>(3, -1)};
   std::vector<int>  ia(1, 0), ja;
   unsigned          seed = 10*m + n;
   int               all_bad = 0;

   /* columns in any order and repeated, every third row is empty */
   for(int i = 0 ; i < m ; i ++)
   {
      const int nnz = i%3 == 1 || max_nnz == 0 ? 0 : 1 + i%max_nnz;
      for(int j = 0 ; j < nnz ; j ++)
      {
         seed = seed*1103515245u + 12345u;
         ja.push_back((seed>>16)%n);
      }
      ia.push_back((int)ja.size());
   }
   std::vector<T> aa = Entries<T>((int)ja.size(), seed);

   for(int change = 0 ; change < 2 ; change ++)
   {
      for(char t : trans)
      {
         for(T alpha : alphas)
         {
            for(T beta : betas)
            {
               int bad = CheckProduct<T>(m, n, ia, ja, aa, t, alpha, beta, seed);
#ifdef PARGEMSLR_OPENMP
               /* each thread has its own product */
#pragma omp parallel for reduction(+:bad)
               for(int k = 0 ; k < 6 ; k ++)
               {
                  bad += CheckProduct<T>(m, n, ia, ja, aa, t, alpha, beta, seed + k);
               }
#endif
               if(bad)
               {
                  std::fprintf(stderr, "%s, %d x %d with %d entries, trans %c: wrong product\n", type, m, n, (int)ja.size(), t);
                  all_bad = 1;
               }
            }
         }
      }
      /* new values in the same arrays */
      for(T &a : aa)
      {
         a = a + T(1.0);
      }
   }
   return all_bad;
}

template <typename T>
static int CheckType(const char *type)
{
   int bad = 0;
   bad |= CheckMatrix<T>(type, 1, 1, 1);
   bad |= CheckMatrix<T>(type, 1, 30, 9);
   bad |= CheckMatrix<T>(type, 30, 1, 3);
   bad |= CheckMatrix<T>(type, 7, 5, 0);
   bad |= CheckMatrix<T>(type, 40, 40, 8);
   bad |= CheckMatrix<T>(type, 300, 37, 50);
   bad |= CheckMatrix<T>(type, 37, 300, 50);
   return bad;
}

int main(int argc, char **argv)
{
   int err = PargemslrInit(&argc, &argv);
   if(err != PARGEMSLR_SUCCESS)
   {
      return err;
   }

   int bad = 0;
   for(int nthreads = 1 ; nthreads <= 3 ; nthreads += 2)
   {
      PargemslrSetOpenmpNumThreads(nthreads);
      bad |= CheckType<float>("float");
      bad |= CheckType<double>("double");
      bad |= CheckType<complexs>("complexs");
      bad |= CheckType<complexd>("complexd");
   }

   err = PargemslrFinalize();
   return bad ? 1 : err;
}
