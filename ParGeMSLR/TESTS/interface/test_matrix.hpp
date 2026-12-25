#ifndef PARGEMSLR_TEST_MATRIX_H
#define PARGEMSLR_TEST_MATRIX_H

#include "pargemslr_c.h"

#include <algorithm>
#include <cmath>
#include <vector>

/* overloads of SetValue for complex types must be declared before this file is included */
static inline void SetValue(float &a, double re, double)  { a = (float)re; }
static inline void SetValue(double &a, double re, double) { a = re; }

/* local rows of a matrix in the split form of the interface */
template <typename T>
struct TestMatrix
{
   MPI_Comm              comm;
   long int              n, start;
   int                   nloc;
   std::vector<int>      di, dj, oi, oj;
   std::vector<T>        da, oa;
   std::vector<long int> map;

   PargemslrMatrix View() const
   {
      PargemslrMatrix m;
      m.comm = comm;
      m.nrow_global = n;
      m.row_start = start;
      m.nrow_local = nloc;
      m.diag_i = di.data();
      m.diag_j = dj.data();
      m.diag_a = da.data();
      m.ncol_offd = (int)map.size();
      m.offd_i = oi.data();
      m.offd_j = oj.data();
      m.offd_a = oa.data();
      m.offd_map = map.data();
      m.location = PARGEMSLR_C_HOST;
      return m;
   }
};

/* nx*ny*nz convection-diffusion problem, the rows are split evenly, or all on the last rank */
template <typename T>
inline TestMatrix<T> Convection(MPI_Comm comm, int nx, int ny, int nz, double wind, bool all_on_last)
{
   TestMatrix<T> A;
   int np, myid;
   MPI_Comm_size(comm, &np);
   MPI_Comm_rank(comm, &myid);
   A.comm = comm;
   A.n = (long int)nx * ny * nz;
   A.start = all_on_last ? 0 : A.n * myid / np;
   long int end = all_on_last ? (myid == np-1 ? A.n : 0) : A.n * (myid+1) / np;
   A.nloc = (int)(end - A.start);

   struct Entry { long int col; T val; };
   std::vector<std::vector<Entry> > rows(A.nloc);
   for(int r = 0 ; r < A.nloc ; r ++)
   {
      long int g = A.start + r;
      int x = (int)(g % nx), y = (int)((g / nx) % ny), z = (int)(g / nx / ny);
      Entry e;
#define ADD(cond, column, re, im) if(cond) { e.col = (column); SetValue(e.val, re, im); rows[r].push_back(e); }
      ADD(z > 0,    g - (long int)nx*ny, -1.0, 0.0);
      ADD(y > 0,    g - nx, -1.0 - wind, 0.0);
      ADD(x > 0,    g - 1, -1.0 - wind, 0.1*wind);
      ADD(true,     g, 6.0 + 0.01*(g % 7), 0.5);
      ADD(x < nx-1, g + 1, -1.0 + wind, 0.0);
      ADD(y < ny-1, g + nx, -1.0 + wind, 0.0);
      ADD(z < nz-1, g + (long int)nx*ny, -1.0, 0.0);
#undef ADD
      for(size_t k = 0 ; k < rows[r].size() ; k ++)
      {
         long int c = rows[r][k].col;
         if(c < A.start || c >= end) { A.map.push_back(c); }
      }
   }
   std::sort(A.map.begin(), A.map.end());
   A.map.erase(std::unique(A.map.begin(), A.map.end()), A.map.end());
   A.di.push_back(0);
   A.oi.push_back(0);
   for(int r = 0 ; r < A.nloc ; r ++)
   {
      for(size_t k = 0 ; k < rows[r].size() ; k ++)
      {
         long int c = rows[r][k].col;
         if(c >= A.start && c < end)
         {
            A.dj.push_back((int)(c - A.start));
            A.da.push_back(rows[r][k].val);
         }
         else
         {
            A.oj.push_back((int)(std::lower_bound(A.map.begin(), A.map.end(), c) - A.map.begin()));
            A.oa.push_back(rows[r][k].val);
         }
      }
      A.di.push_back((int)A.dj.size());
      A.oi.push_back((int)A.oj.size());
   }
   return A;
}

template <typename T>
inline std::vector<T> TestVector(const TestMatrix<T> &A)
{
   std::vector<T> b(A.nloc);
   for(int i = 0 ; i < A.nloc ; i ++)
   {
      double g = (double)(A.start + i);
      SetValue(b[i], std::sin(g + 1.0), std::cos(3.0*g));
   }
   return b;
}

#endif
