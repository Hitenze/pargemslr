/* Norm2 of real and complex vectors from very small to very large entries: ||s*x|| must be s*||x||. */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace pargemslr;

template <typename T, typename Real>
static typename std::enable_if<!PargemslrIsComplex<T>::value, T>::type Entry(Real re, Real)
{
   return T(re);
}

template <typename T, typename Real>
static typename std::enable_if<PargemslrIsComplex<T>::value, T>::type Entry(Real re, Real im)
{
   return T(re, im);
}

static bool Close(double norm, double exact, double tol)
{
   /* written so that NaN fails */
   return std::abs(norm - exact) <= tol*exact;
}

template <typename Real, class VectorType>
static int CheckNorm(const char *type, const VectorType &x, Real scale, double exact, int rank)
{
   const double   tol = 100*(double)std::numeric_limits<Real>::epsilon();
   const double   tol_f = 100*(double)std::numeric_limits<float>::epsilon();
   double         norm_d = -1.0;
   float          norm_f = -1.0f;
   int            bad = x.Norm2(norm_d) != PARGEMSLR_SUCCESS || !Close(norm_d, exact, tol);

   /* the norm as float, if it fits */
   if(exact == 0.0 || (exact > std::numeric_limits<float>::min() && exact < std::numeric_limits<float>::max()))
   {
      bad |= x.Norm2(norm_f) != PARGEMSLR_SUCCESS || !Close((double)norm_f, exact, tol_f);
   }
   if(bad)
   {
      std::fprintf(stderr, "rank %d %s vector, scale %.1e: norm %.17e (float %.9e), expected %.17e\n",
                   rank, type, (double)scale, norm_d, (double)norm_f, exact);
   }
   return bad;
}

template <typename T, typename Real>
static int CheckType(const char *type, const std::vector<Real> &scales, int np, int rank, parallel_log &parlog)
{
   /* the last rank has no entries when there is more than one */
   const int                  n = np > 1 && rank == np-1 ? 0 : 50 + rank;
   int                        bad = 0;
   SequentialVectorClass<T>   xs;
   ParallelVectorClass<T>     xp;

   xs.Setup(n, true);
   xp.Setup(n, true, parlog);

   for(size_t k = 0 ; k < scales.size() ; k ++)
   {
      double local = 0.0, global = 0.0;
      for(int i = 0 ; i < n ; i ++)
      {
         const Real  re = Real((i + rank)%7 - 3), im = Real(i%5 - 1);
         const T     v = Entry<T, Real>(re*scales[k], im*scales[k]);
         xs[i] = v;
         xp[i] = v;
         local += (double)re*re + (PargemslrIsComplex<T>::value ? (double)im*im : 0.0);
      }
      MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      bad |= CheckNorm<Real>(type, xs, scales[k], (double)scales[k]*std::sqrt(local), rank);
      bad |= CheckNorm<Real>(type, xp, scales[k], (double)scales[k]*std::sqrt(global), rank);
   }
   return bad;
}

int main(int argc, char **argv)
{
   int err = PargemslrInit(&argc, &argv);
   if(err != PARGEMSLR_SUCCESS)
   {
      return err;
   }

   int bad = 0, all_bad = 0;
   {
      parallel_log   parlog;
      MPI_Comm       comm;
      int            np, rank;
      parlog.GetMpiInfo(np, rank, comm);

      const std::vector<float>   sf = {0.0f, 1e-17f, 1e-12f, 1e-9f, 1e-3f, 1.0f, 1e3f, 1e9f, 1e12f, 1e17f};
      const std::vector<double>  sd = {0.0, 1e-150, 1e-100, 1e-80, 1e-10, 1.0, 1e10, 1e77, 1e100, 1e150};

      bad |= CheckType<float, float>("float", sf, np, rank, parlog);
      bad |= CheckType<double, double>("double", sd, np, rank, parlog);
      bad |= CheckType<complexs, float>("complexs", sf, np, rank, parlog);
      bad |= CheckType<complexd, double>("complexd", sd, np, rank, parlog);
   }
   MPI_Allreduce(&bad, &all_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

   err = PargemslrFinalize();
   return all_bad ? 1 : err;
}
