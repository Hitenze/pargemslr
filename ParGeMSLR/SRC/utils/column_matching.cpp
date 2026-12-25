/**
 * @file column_matching.cpp
 * @brief Maximum product matching, see column_matching.hpp.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "complex.hpp"
#include "column_matching.hpp"

namespace pargemslr
{
   template <typename T>
   static double MatchingAbs( const T &a)
   {
      return std::fabs((double)a);
   }

   /* no overflow or underflow in between, unlike PargemslrAbs */
   template <typename T>
   static double MatchingAbs( const ComplexValueClass<T> &a)
   {
      return std::hypot((double)a.Real(), (double)a.Imag());
   }

   namespace
   {
      const double kInf = std::numeric_limits<double>::infinity();

      /* binary min-heap of columns keyed by dist, pos[j] is the place of j or -1 */
      class ColumnHeap
      {
      public:
         ColumnHeap(const std::vector<double> &dist) : _dist(dist), _pos(dist.size(), -1) {}

         bool Empty() const { return this->_heap.empty(); }
         int  Top() const { return this->_heap[0]; }

         /* insert j, or move it up after dist[j] went down */
         void Update(int j)
         {
            if(this->_pos[j] < 0)
            {
               this->_pos[j] = (int)this->_heap.size();
               this->_heap.push_back(j);
            }
            this->Up(this->_pos[j]);
         }

         void Remove(int j)
         {
            int k = this->_pos[j];
            int last = this->_heap.back();
            this->_heap.pop_back();
            this->_pos[j] = -1;
            if(last != j)
            {
               this->_heap[k] = last;
               this->_pos[last] = k;
               this->Up(k);
               this->Down(this->_pos[last]);
            }
         }

         bool Has(int j) const { return this->_pos[j] >= 0; }

         void Clear()
         {
            for(int j : this->_heap)
            {
               this->_pos[j] = -1;
            }
            this->_heap.clear();
         }

      private:
         void Up(int k)
         {
            int j = this->_heap[k];
            while(k > 0)
            {
               int p = (k - 1) / 2;
               if(!(this->_dist[j] < this->_dist[this->_heap[p]]))
               {
                  break;
               }
               this->_heap[k] = this->_heap[p];
               this->_pos[this->_heap[k]] = k;
               k = p;
            }
            this->_heap[k] = j;
            this->_pos[j] = k;
         }

         void Down(int k)
         {
            int len = (int)this->_heap.size();
            int j = this->_heap[k];
            while(true)
            {
               int c = 2 * k + 1;
               if(c >= len)
               {
                  break;
               }
               if(c + 1 < len && this->_dist[this->_heap[c+1]] < this->_dist[this->_heap[c]])
               {
                  c++;
               }
               if(!(this->_dist[this->_heap[c]] < this->_dist[j]))
               {
                  break;
               }
               this->_heap[k] = this->_heap[c];
               this->_pos[this->_heap[k]] = k;
               k = c;
            }
            this->_heap[k] = j;
            this->_pos[j] = k;
         }

         const std::vector<double>  &_dist;
         std::vector<int>           _heap;
         std::vector<int>           _pos;
      };
   }

   /* the matching, and if row_scale and col_scale are not NULL the logarithms (base 2) of the scaling */
   template <typename T>
   static int MatchingCore( int n, const int *A_i, const int *A_j, const T *A_a, std::vector<int> &qperm,
                              std::vector<double> *row_scale, std::vector<double> *col_scale)
   {
      int i, j, k;

      qperm.assign( n, -1);
      if(row_scale)
      {
         row_scale->assign( n, 0.0);
      }
      if(col_scale)
      {
         col_scale->assign( n, 0.0);
      }
      if(n <= 0)
      {
         return 0;
      }

      /* cost of an entry: log2(largest of its row) - log2|a_ij| >= 0, infinite if the entry can't be used.
       * Feasible duals u, v: cost - v[j] - u[i] >= 0, with equality for the matched entries. */
      std::vector<double>  cost(A_i[n], kInf), rowmax(n, 0.0), u(n, 0.0), v(n, kInf);
      for(i = 0; i < n; i++)
      {
         double lmax = -kInf;
         for(k = A_i[i]; k < A_i[i+1]; k++)
         {
            double a = MatchingAbs(A_a[k]);
            if(a > 0.0 && a < kInf)
            {
               cost[k] = std::log2(a);
               lmax = std::max( lmax, cost[k]);
            }
         }
         if(lmax == -kInf)
         {
            continue;
         }
         rowmax[i] = lmax;
         for(k = A_i[i]; k < A_i[i+1]; k++)
         {
            if(cost[k] < kInf)
            {
               cost[k] = lmax - cost[k];
               v[A_j[k]] = std::min( v[A_j[k]], cost[k]);
            }
         }
      }
      for(j = 0; j < n; j++)
      {
         if(v[j] == kInf)
         {
            v[j] = 0.0;
         }
      }

      /* match_row[i]: matched entry of row i, match_col[j]: matched row of column j */
      std::vector<int>  match_row(n, -1), match_col(n, -1);

      /* first choice on entries of zero reduced cost, the diagonal first */
      for(i = 0; i < n; i++)
      {
         double umin = kInf;
         int    kdiag = -1;
         for(k = A_i[i]; k < A_i[i+1]; k++)
         {
            if(cost[k] == kInf)
            {
               continue;
            }
            double r = cost[k] - v[A_j[k]];
            umin = std::min( umin, r);
            if(A_j[k] == i && (kdiag < 0 || cost[k] < cost[kdiag]))
            {
               kdiag = k;
            }
         }
         u[i] = umin == kInf ? 0.0 : umin;
         if(kdiag >= 0 && cost[kdiag] - v[i] == u[i])
         {
            match_row[i] = kdiag;
            match_col[i] = i;
         }
      }
      for(i = 0; i < n; i++)
      {
         if(match_row[i] >= 0)
         {
            continue;
         }
         for(k = A_i[i]; k < A_i[i+1]; k++)
         {
            j = A_j[k];
            if(match_col[j] < 0 && cost[k] < kInf && cost[k] - v[j] == u[i])
            {
               match_row[i] = k;
               match_col[j] = i;
               break;
            }
         }
      }

      /* one shortest augmenting path for each row that is left. A search that finds no free column has seen
       * only columns that no later path can leave, block[j] > 0 keeps them out of the later searches. */
      std::vector<double>  dist(n, kInf);
      std::vector<int>     from(n, -1), block(n, 0), row_block(n, 0), done, ready, touched;
      std::vector<char>    closed(n, 0);
      ColumnHeap           heap(dist);
      int                  nblocks = 0;

      for(int i0 = 0; i0 < n; i0++)
      {
         if(match_row[i0] >= 0)
         {
            continue;
         }

         double   best = kInf, base = 0.0;
         int      best_col = -1;

         done.clear();
         ready.clear();
         touched.clear();
         i = i0;
         while(true)
         {
            for(k = A_i[i]; k < A_i[i+1]; k++)
            {
               j = A_j[k];
               if(cost[k] == kInf || closed[j] || block[j])
               {
                  continue;
               }
               double d = base + std::max( (cost[k] - v[j]) - u[i], 0.0);
               if(!(d < best))
               {
                  continue;
               }
               if(match_col[j] < 0)
               {
                  best = d;
                  best_col = j;
                  from[j] = k;
               }
               else if(d < dist[j])
               {
                  if(dist[j] == kInf)
                  {
                     touched.push_back(j);
                  }
                  dist[j] = d;
                  from[j] = k;
                  if(d <= base)
                  {
                     /* nothing in the heap is closer */
                     if(heap.Has(j))
                     {
                        heap.Remove(j);
                     }
                     ready.push_back(j);
                  }
                  else
                  {
                     heap.Update(j);
                  }
               }
            }

            if(!ready.empty())
            {
               j = ready.back();
               ready.pop_back();
            }
            else if(!heap.Empty())
            {
               j = heap.Top();
               heap.Remove(j);
            }
            else
            {
               break;
            }
            if(!(dist[j] < best))
            {
               break;
            }
            closed[j] = 1;
            done.push_back(j);
            base = dist[j];
            i = match_col[j];
         }

         if(best_col >= 0)
         {
            for(int jd : done)
            {
               v[jd] -= best - dist[jd];
            }
            /* swap along the path, from[j] is the entry that reached column j */
            j = best_col;
            while(true)
            {
               k = from[j];
               i = (int)(std::upper_bound( A_i, A_i + n + 1, k) - A_i) - 1;
               int kold = match_row[i];
               match_row[i] = k;
               match_col[j] = i;
               if(i == i0)
               {
                  break;
               }
               j = A_j[kold];
            }
            for(int jd : done)
            {
               i = match_col[jd];
               u[i] = cost[match_row[i]] - v[jd];
            }
            i = match_col[best_col];
            u[i] = cost[match_row[i]] - v[best_col];
         }
         else
         {
            nblocks++;
            row_block[i0] = nblocks;
            for(int jd : done)
            {
               block[jd] = nblocks;
               row_block[match_col[jd]] = nblocks;
            }
         }

         for(int jt : touched)
         {
            dist[jt] = kInf;
            closed[jt] = 0;
         }
         heap.Clear();
      }

      int nmatched = 0;
      for(i = 0; i < n; i++)
      {
         if(match_row[i] >= 0)
         {
            qperm[i] = A_j[match_row[i]];
            nmatched++;
         }
      }

      if(row_scale || col_scale)
      {
         if(nblocks > 0)
         {
            /* rows without a match, and duals that later updates left infeasible against a blocked column:
             * the rows of block b only have columns of the blocks 1 to b, so shift the blocks from the last one */
            std::vector<double>  shift(nblocks + 1, 0.0);
            std::vector<int>     ptr(nblocks + 2, 0), rows(n);
            for(i = 0; i < n; i++)
            {
               ptr[row_block[i]+1]++;
            }
            for(int b = 0; b <= nblocks; b++)
            {
               ptr[b+1] += ptr[b];
            }
            std::vector<int>     next(ptr.begin(), ptr.end() - 1);
            for(i = 0; i < n; i++)
            {
               rows[next[row_block[i]]++] = i;
            }
            for(int ib = 0; ib <= nblocks; ib++)
            {
               int b = ib == 0 ? 0 : nblocks + 1 - ib;
               for(int r = ptr[b]; r < ptr[b+1]; r++)
               {
                  i = rows[r];
                  if(match_row[i] < 0)
                  {
                     continue;
                  }
                  double ui = u[i] + shift[b];
                  for(k = A_i[i]; k < A_i[i+1]; k++)
                  {
                     int bj = block[A_j[k]];
                     if(bj != b && bj > 0 && cost[k] < kInf)
                     {
                        shift[bj] = std::max( shift[bj], ui + v[A_j[k]] - cost[k]);
                     }
                  }
               }
            }
            for(j = 0; j < n; j++)
            {
               v[j] -= shift[block[j]];
            }
            for(i = 0; i < n; i++)
            {
               u[i] += shift[row_block[i]];
               if(match_row[i] < 0)
               {
                  double umin = kInf;
                  for(k = A_i[i]; k < A_i[i+1]; k++)
                  {
                     if(cost[k] < kInf)
                     {
                        umin = std::min( umin, cost[k] - v[A_j[k]]);
                     }
                  }
                  u[i] = umin == kInf ? 0.0 : umin;
               }
            }
         }

         /* |a_ij| = 2^(rowmax[i] - cost), so 2^(u[i]-rowmax[i]) |a_ij| 2^v[j] <= 1 */
         for(i = 0; i < n; i++)
         {
            if(row_scale)
            {
               (*row_scale)[i] = u[i] - rowmax[i];
            }
            if(col_scale)
            {
               (*col_scale)[i] = v[i];
            }
         }
      }
      
      /* the other rows get the free columns, their own one if possible */
      if(nmatched < n)
      {
         for(i = 0; i < n; i++)
         {
            if(qperm[i] < 0 && match_col[i] < 0)
            {
               qperm[i] = i;
               match_col[i] = i;
            }
         }
         j = 0;
         for(i = 0; i < n; i++)
         {
            if(qperm[i] < 0)
            {
               while(match_col[j] >= 0)
               {
                  j++;
               }
               qperm[i] = j;
               match_col[j] = i;
            }
         }
      }

      return nmatched;
   }

   template <typename T>
   int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const T *A_a, std::vector<int> &qperm,
                                 std::vector<int> *row_scale, std::vector<int> *col_scale)
   {
      if(!row_scale && !col_scale)
      {
         return MatchingCore( n, A_i, A_j, A_a, qperm, NULL, NULL);
      }
      
      int                  i, k;
      std::vector<double>  r, c;
      int nmatched = MatchingCore( n, A_i, A_j, A_a, qperm, &r, &c);
      
      if(nmatched == n && n > 0)
      {
         /* the scaling is not unique, and the one above favours the rows. Average with that of the transpose, which
          * is as good, so that a symmetric matrix gets a symmetric scaling. */
         std::vector<int>     T_i(n + 1, 0), T_j(A_i[n]), tperm;
         std::vector<double>  T_a(A_i[n]), tr, tc;
         for(k = 0; k < A_i[n]; k++)
         {
            T_i[A_j[k]+1]++;
         }
         for(i = 0; i < n; i++)
         {
            T_i[i+1] += T_i[i];
         }
         std::vector<int>     next(T_i.begin(), T_i.end() - 1);
         for(i = 0; i < n; i++)
         {
            for(k = A_i[i]; k < A_i[i+1]; k++)
            {
               int p = next[A_j[k]]++;
               T_j[p] = i;
               T_a[p] = MatchingAbs(A_a[k]);
            }
         }
         MatchingCore( n, T_i.data(), T_j.data(), T_a.data(), tperm, &tr, &tc);
         for(i = 0; i < n; i++)
         {
            r[i] = 0.5 * (r[i] + tc[i]);
            c[i] = 0.5 * (c[i] + tr[i]);
         }
      }
      
      const double lim = 1048576.0;
      bool ok = true;
      for(i = 0; i < n; i++)
      {
         ok = ok && std::fabs(r[i]) < lim && std::fabs(c[i]) < lim;
      }
      if(row_scale)
      {
         row_scale->assign( n, 0);
      }
      if(col_scale)
      {
         col_scale->assign( n, 0);
      }
      for(i = 0; i < n && ok; i++)
      {
         if(row_scale)
         {
            (*row_scale)[i] = (int)std::floor(r[i] + 0.5);
         }
         if(col_scale)
         {
            (*col_scale)[i] = (int)std::floor(c[i] + 0.5);
         }
      }
      
      return nmatched;
   }
   template int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const float *A_a, std::vector<int> &qperm, std::vector<int> *row_scale, std::vector<int> *col_scale);
   template int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const double *A_a, std::vector<int> &qperm, std::vector<int> *row_scale, std::vector<int> *col_scale);
   template int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const ComplexValueClass<float> *A_a, std::vector<int> &qperm, std::vector<int> *row_scale, std::vector<int> *col_scale);
   template int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const ComplexValueClass<double> *A_a, std::vector<int> &qperm, std::vector<int> *row_scale, std::vector<int> *col_scale);
}
