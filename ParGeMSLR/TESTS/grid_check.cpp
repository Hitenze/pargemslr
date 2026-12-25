/* grid matrices when the ranks do not fit on the grid: slabs, or the same error on all ranks */
#include "pargemslr.hpp"
#include <cstdio>

using namespace pargemslr;

static int nfail = 0;

template <typename T>
static void CheckMatrix(ParallelCsrMatrixClass<T> &A, int err, int expected, int nx, int ny, int nz, const char *name)
{
   int local = err == expected, all;
   if(err == PARGEMSLR_SUCCESS)
   {
      long int nnz = A.GetDiagMat().GetNumNonzeros() + A.GetOffdMat().GetNumNonzeros(), sum;
      MPI_Allreduce(&nnz, &sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
      const long int n = (long int)nx * ny * nz;
      local = local && A.GetNumRowsGlobal() == n && sum == n + 2 * ((nx - 1L) * ny * nz + (ny - 1L) * nx * nz + (nz - 1L) * nx * ny);
   }
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s, grid %d %d %d, error %d\n", name, nx, ny, nz, err);
   }
}

template <typename T>
static void CheckType()
{
   const int np = parallel_log::_gsize;
   const int grids[][3] = {{8, 8, 8}, {9, 7, 1}, {9, 1, 1}, {1, 9, 1}, {1, 1, 9}, {8, 2, 1}};
   const int ranks[][3] = {{1, 1, np}, {1, np, 1}, {np, 1, 1}, {0, 0, 0}, {-1, -np, 1}, {2, 2, 2}, {1, 1, np + 1}};
   parallel_log parlog;
   for(const auto &g : grids)
   {
      for(const auto &r : ranks)
      {
         ParallelCsrMatrixClass<T> A, B;
         int err = A.Laplacian(g[0], g[1], g[2], r[0], r[1], r[2], T(0.1), T(0.1), T(0.1), T(0.0), parlog);
         CheckMatrix(A, err, PARGEMSLR_SUCCESS, g[0], g[1], g[2], "Laplacian");
         for(int m : {-1, 0, 1, 2})
         {
            err = B.LaplacianWithPartition(g[0], g[1], g[2], r[0], r[1], r[2], m * r[0], m * r[1], m * r[2], T(0.1), T(0.1), T(0.1), T(0.0), parlog);
            CheckMatrix(B, err, PARGEMSLR_SUCCESS, g[0], g[1], g[2], "LaplacianWithPartition");
         }
      }
   }
#ifndef PARGEMSLR_DEBUG
   if(np > 1)
   {
      ParallelCsrMatrixClass<T> A;
      int err = A.Laplacian(np - 1, 1, 1, 1, 1, np, T(0.1), T(0.1), T(0.1), T(0.0), parlog);
      CheckMatrix(A, err, PARGEMSLR_ERROR_INVALED_PARAM, np - 1, 1, 1, "too many ranks");
   }
#endif
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckType<float>();
   CheckType<double>();
   CheckType<complexs>();
   CheckType<complexd>();
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "grid checks failed" : "grid checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
