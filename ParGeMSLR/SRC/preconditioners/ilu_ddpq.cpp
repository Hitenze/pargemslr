/**
 * @file ilu_ddpq.cpp
 * @brief Multilevel ILUT with the ddPQ ordering, see ilu_ddpq.hpp.
 */

#include <algorithm>
#include <climits>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <type_traits>
#include <vector>
#include "../utils/utils.hpp"
#include "../utils/parallel.hpp"
#include "../utils/ddpq.hpp"
#include "../utils/fill_ordering.hpp"
#include "ilu_ddpq.hpp"
#include "ilu_supernodal.hpp"

namespace pargemslr
{

   namespace ilu_ddpq_detail
   {

      /* NaN counts as infinite, so that the comparisons in the sorts stay consistent */
      template <typename T>
      inline double Mag( const T &v)
      {
         double a = (double)PargemslrAbs(v);
         return a == a ? a : std::numeric_limits<double>::infinity();
      }

      template <typename T>
      struct Entry
      {
         int      _col;
         T        _val;
         double   _mag;
      };

      template <typename T>
      bool Larger( const Entry<T> &a, const Entry<T> &b)
      {
         return a._mag > b._mag || (a._mag == b._mag && a._col < b._col);
      }

      template <typename T>
      bool SmallerColumn( const Entry<T> &a, const Entry<T> &b)
      {
         return a._col < b._col;
      }

      template <typename T>
      void KeepLargest( std::vector<Entry<T> > &row, size_t len)
      {
         if(row.size() > len)
         {
            std::nth_element(row.begin(), row.begin()+len, row.end(), Larger<T>);
            row.resize(len);
         }
      }

      template <typename T>
      class Factorization
      {
      private:

         typedef typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type RealDataType;

         const double                           _tol;
         const size_t                           _lfil;

         /* the current Schur complement S, its rows and columns in A */
         int                                    _m;
         std::vector<int>                       _rows;
         std::vector<int>                       _cols;
         std::vector<int>                       _S_i;
         std::vector<int>                       _S_j;
         std::vector<T>                         _S_a;

         /* column scaling of S and average scaled entry of its rows; only for comparisons, S is not scaled */
         std::vector<double>                    _scale;
         std::vector<double>                    _avg;

         /* new position of the rows and columns of S, column at a position. _m: not known yet */
         std::vector<int>                       _P;
         std::vector<int>                       _Q;
         std::vector<int>                       _iP;
         std::vector<int>                       _iQ;

         /* the current row: values, columns right of the pivots so far, positions of the pivots to eliminate */
         std::vector<T>                         _w;
         std::vector<int>                       _mark;
         std::vector<int>                       _upper;
         std::priority_queue<int, std::vector<int>, std::greater<int> > _lower;
         std::vector<Entry<T> >                 _row;

         /* rows of L so far, for the rows of A */
         std::vector<std::vector<Entry<T> > >   _L;
         std::vector<bool>                      _zero_row;

         std::vector<int>                       &_p;
         std::vector<int>                       &_q;
         std::vector<T>                         &_D;
         std::vector<int>                       &_U_i;
         std::vector<int>                       &_U_j;
         std::vector<T>                         &_U_a;
         IluDdpqStats                           &_stats;

      public:

         Factorization( double tol, int lfil, std::vector<int> &p, std::vector<int> &q, std::vector<T> &D,
                        std::vector<int> &U_i, std::vector<int> &U_j, std::vector<T> &U_a, IluDdpqStats &stats) :
                        _tol(tol), _lfil((size_t)std::max(lfil, 0)), _m(0), _p(p), _q(q), _D(D), _U_i(U_i), _U_j(U_j), _U_a(U_a), _stats(stats) {}

         /* S = A, repeated entries added up, without the stored zeros */
         int Init( int n, const int *A_i, const int *A_j, const T *A_a, const T &diag_add)
         {
            const bool shift = Mag(diag_add) != 0.0;
            int        i, k;

            if((long long)A_i[n] + n > INT_MAX)
            {
               return this->TooLarge();
            }

            this->_m = n;
            this->_L.resize(n);
            this->_zero_row.assign(n, true);
            this->_mark.assign(n, -1);
            this->_w.resize(n);
            this->_rows.resize(n);
            this->_cols.resize(n);
            this->_S_i.assign(1, 0);
            this->_S_i.reserve(n+1);
            this->_S_j.reserve(A_i[n]);
            this->_S_a.reserve(A_i[n]);
            for(i = 0 ; i < n ; i ++)
            {
               const int start = this->_S_i[i];
               this->_rows[i] = i;
               this->_cols[i] = i;
               for(k = A_i[i] ; k <= A_i[i+1] ; k ++)
               {
                  if(k == A_i[i+1] && !shift)
                  {
                     break;
                  }
                  const int col = k < A_i[i+1] ? A_j[k] : i;
                  const T   &val = k < A_i[i+1] ? A_a[k] : diag_add;
                  if(this->_mark[col] < start)
                  {
                     this->_mark[col] = (int)this->_S_j.size();
                     this->_S_j.push_back(col);
                     this->_S_a.push_back(val);
                  }
                  else
                  {
                     this->_S_a[this->_mark[col]] += val;
                  }
               }
               /* sorted, so that ties do not depend on the storage, and without zeros, which would count as entries in ddPQ */
               this->_row.clear();
               for(k = start ; k < (int)this->_S_j.size() ; k ++)
               {
                  this->_mark[this->_S_j[k]] = -1;
                  if(Mag(this->_S_a[k]) != 0.0)
                  {
                     this->_row.push_back(Entry<T>{this->_S_j[k], this->_S_a[k], 0.0});
                  }
               }
               std::sort(this->_row.begin(), this->_row.end(), SmallerColumn<T>);
               this->_S_j.resize(start);
               this->_S_a.resize(start);
               for(const auto &e : this->_row)
               {
                  this->_S_j.push_back(e._col);
                  this->_S_a.push_back(e._val);
               }
               const int end = (int)this->_S_j.size();
               this->_S_i.push_back(end);
               this->_zero_row[i] = end == start;
            }

            return PARGEMSLR_SUCCESS;
         }

         int Run()
         {
            int err = PARGEMSLR_SUCCESS;

            this->_p.clear();
            this->_q.clear();
            this->_D.clear();
            this->_U_i.assign(1, 0);
            this->_U_j.clear();
            this->_U_a.clear();
            this->_stats = IluDdpqStats();

            while(this->_m > 0 && err == PARGEMSLR_SUCCESS)
            {
               this->Scale();
               std::fill(this->_mark.begin(), this->_mark.begin()+this->_m, -1);
               const int nB = this->Order();
               this->_stats._level_sizes.push_back(nB > 0 ? nB : this->_m);
               err = nB > 0 ? this->FactorLevel(nB) : this->FactorLast();
            }

            return err;
         }

         /* the rows of L in the final order */
         int GetL( std::vector<int> &L_i, std::vector<int> &L_j, std::vector<T> &L_a)
         {
            size_t nnz = 0;
            for(const auto &row : this->_L)
            {
               nnz += row.size();
            }
            if(nnz > INT_MAX)
            {
               return this->TooLarge();
            }
            L_i.assign(1, 0);
            L_i.reserve(this->_p.size()+1);
            L_j.clear();
            L_j.reserve(nnz);
            L_a.clear();
            L_a.reserve(nnz);
            for(int i : this->_p)
            {
               for(const auto &e : this->_L[i])
               {
                  L_j.push_back(e._col);
                  L_a.push_back(e._val);
               }
               L_i.push_back((int)L_j.size());
               std::vector<Entry<T> >().swap(this->_L[i]);
            }
            return PARGEMSLR_SUCCESS;
         }

      private:

         static int TooLarge()
         {
            PARGEMSLR_ERROR("The ILU with ddPQ ordering has too many nonzeros for int.");
            return PARGEMSLR_ERROR_INVALED_PARAM;
         }

         /* scale the rows and then the columns of S to 1-norm 1, up to the rounding to powers of 2 */
         void Scale()
         {
            int    i, k;
            double colsum;
            std::vector<double> sums(this->_m, 0.0);

            for(i = 0 ; i < this->_m ; i ++)
            {
               /* relative to the largest entry, so that the sum does not overflow */
               double amax = 0.0, sum = 0.0;
               for(k = this->_S_i[i] ; k < this->_S_i[i+1] ; k ++)
               {
                  amax = std::max(amax, Mag(this->_S_a[k]));
               }
               if(amax == 0.0 || !std::isfinite(amax))
               {
                  continue;
               }
               for(k = this->_S_i[i] ; k < this->_S_i[i+1] ; k ++)
               {
                  sum += Mag(this->_S_a[k]) / amax;
               }
               for(k = this->_S_i[i] ; k < this->_S_i[i+1] ; k ++)
               {
                  sums[this->_S_j[k]] += Mag(this->_S_a[k]) / amax / sum;
               }
            }

            this->_scale.resize(this->_m);
            for(i = 0 ; i < this->_m ; i ++)
            {
               colsum = sums[i];
               this->_scale[i] = colsum > 0.0 ? std::ldexp(1.0, -std::ilogb(std::max(colsum, std::numeric_limits<double>::min()))) : 1.0;
            }

            this->_avg.resize(this->_m);
            for(i = 0 ; i < this->_m ; i ++)
            {
               double sum = 0.0;
               const int nz = this->_S_i[i+1] - this->_S_i[i];
               for(k = this->_S_i[i] ; k < this->_S_i[i+1] ; k ++)
               {
                  sum += Mag(this->_S_a[k]) * this->_scale[this->_S_j[k]] / nz;
               }
               this->_avg[i] = sum;
            }
         }

         /* ddPQ on S, with a fill-reducing order in the leading block. Returns its size, 0 if this is the last level */
         int Order()
         {
            const int m = this->_m;
            int       i, k, nB;

            if(m <= PARGEMSLR_ILU_DDPQ_LAST_SIZE || (int)this->_stats._level_sizes.size() >= PARGEMSLR_ILU_DDPQ_MAX_LEVELS)
            {
               return 0;
            }

            std::vector<double> S_abs(this->_S_a.size());
            for(k = 0 ; k < this->_S_i[m] ; k ++)
            {
               S_abs[k] = Mag(this->_S_a[k]) * this->_scale[this->_S_j[k]];
            }
            nB = DdpqOrder(m, this->_S_i.data(), this->_S_j.data(), S_abs.data(), PARGEMSLR_ILU_DDPQ_TOL, this->_P, this->_Q);
            if(nB < PARGEMSLR_ILU_DDPQ_MIN_RATIO * m)
            {
               return 0;
            }

            this->_iP.resize(m);
            for(i = 0 ; i < m ; i ++)
            {
               this->_iP[this->_P[i]] = i;
            }

            std::vector<int> B_i(1, 0), B_j, xadj, adjncy, order(nB), pos(nB);
            for(i = 0 ; i < nB ; i ++)
            {
               for(k = this->_S_i[this->_iP[i]] ; k < this->_S_i[this->_iP[i]+1] ; k ++)
               {
                  if(this->_Q[this->_S_j[k]] < nB)
                  {
                     B_j.push_back(this->_Q[this->_S_j[k]]);
                  }
               }
               B_i.push_back((int)B_j.size());
            }
            if(ford::SymmetrizePattern(nB, B_i.data(), B_j.data(), xadj, adjncy) == 0 &&
               ford::AmdOrder(nB, xadj.data(), adjncy.data(), order.data()) == 0)
            {
               for(i = 0 ; i < nB ; i ++)
               {
                  pos[order[i]] = i;
               }
               for(i = 0 ; i < m ; i ++)
               {
                  if(this->_P[i] < nB)
                  {
                     this->_P[i] = pos[this->_P[i]];
                  }
                  if(this->_Q[i] < nB)
                  {
                     this->_Q[i] = pos[this->_Q[i]];
                  }
               }
            }

            this->_iQ.resize(m);
            for(i = 0 ; i < m ; i ++)
            {
               this->_iP[this->_P[i]] = i;
               this->_iQ[this->_Q[i]] = i;
            }

            return nB;
         }

         /* make column col of the current row nonzero; the pivots before position k are eliminated */
         void Touch( int col, int row, int k)
         {
            if(this->_mark[col] != row)
            {
               this->_mark[col] = row;
               this->_w[col] = T(0.0);
               if(this->_Q[col] < k)
               {
                  this->_lower.push(this->_Q[col]);
               }
               else
               {
                  this->_upper.push_back(col);
               }
            }
         }

         /* row i of S minus its combination of the pivot rows before position k of this level, whose first row is
          * row first of the factors. The multipliers go to L. */
         void Eliminate( int i, int k, int first)
         {
            const double                  tol = this->_tol * this->_avg[i];
            std::vector<Entry<T> >        &L_row = this->_L[this->_rows[i]];
            int                           j, col;

            this->_upper.clear();
            for(j = this->_S_i[i] ; j < this->_S_i[i+1] ; j ++)
            {
               this->Touch(this->_S_j[j], i, k);
               this->_w[this->_S_j[j]] = this->_S_a[j];
            }
            while(!this->_lower.empty())
            {
               const int pos = this->_lower.top();
               this->_lower.pop();
               const T fact = this->_w[this->_iQ[pos]] * this->_D[first+pos];
               if(Mag(fact) == 0.0)
               {
                  continue;
               }
               L_row.push_back(Entry<T>{first+pos, fact, Mag(fact)});
               for(j = this->_U_i[first+pos] ; j < this->_U_i[first+pos+1] ; j ++)
               {
                  col = this->_U_j[j];
                  const T lxu = fact * this->_U_a[j];
                  if(this->_mark[col] != i && Mag(lxu) * this->_scale[col] < tol)
                  {
                     continue;
                  }
                  this->Touch(col, i, k);
                  this->_w[col] -= lxu;
               }
            }
         }

         /* nonzeros of the current row right of the pivots, without column skip, at most len */
         void GetUpper( int skip, size_t len)
         {
            this->_row.clear();
            for(int col : this->_upper)
            {
               if(col != skip && Mag(this->_w[col]) != 0.0)
               {
                  this->_row.push_back(Entry<T>{col, this->_w[col], Mag(this->_w[col]) * this->_scale[col]});
               }
            }
            KeepLargest(this->_row, len);
         }

         bool IsSmall( const T &pivot, int i, int col) const
         {
            const double small = PargemslrIsDoublePrecision<T>::value ? 1e-10 : 1e-05;
            return !(Mag(pivot) * this->_scale[col] > small * this->_avg[i]);
         }

         /* row i of S becomes the next row of the factors, with the pivot in column col, and U from _row */
         int StoreRow( int i, int col, T pivot)
         {
            if(this->IsSmall(pivot, i, col))
            {
               if(this->_zero_row[this->_rows[i]])
               {
                  pivot = T(PARGEMSLR_ILU_ZERO_ROW_PIVOT);
                  this->_stats._zero_rows ++;
               }
               else
               {
                  /* the average entry of the row */
                  double avg = this->_avg[i] / this->_scale[col];
                  avg = std::min(avg, (double)std::numeric_limits<RealDataType>::max());
                  avg = avg > (double)std::numeric_limits<RealDataType>::min() ? avg : 1.0;
                  pivot = T((RealDataType)avg);
                  this->_stats._small_pivots ++;
               }
            }
            if(this->_U_j.size() + this->_row.size() > INT_MAX)
            {
               return this->TooLarge();
            }
            this->_p.push_back(this->_rows[i]);
            this->_q.push_back(this->_cols[col]);
            this->_D.push_back(T(1.0) / pivot);
            for(const auto &e : this->_row)
            {
               this->_U_j.push_back(e._col);
               this->_U_a.push_back(e._val);
            }
            this->_U_i.push_back((int)this->_U_j.size());
            KeepLargest(this->_L[this->_rows[i]], this->_lfil);
            return PARGEMSLR_SUCCESS;
         }

         /* the columns of U on this level were numbered as in S */
         void FinishU( int first)
         {
            for(size_t j = this->_U_i[first] ; j < this->_U_j.size() ; j ++)
            {
               this->_U_j[j] = this->_cols[this->_U_j[j]];
            }
         }

         /* factor the leading block, S becomes the Schur complement */
         int FactorLevel( int nB)
         {
            const int         first = (int)this->_p.size(), m = this->_m;
            int               k, err;
            std::vector<int>  S_i(1, 0), S_j, rows(m-nB), cols(m-nB);
            std::vector<T>    S_a;

            for(k = 0 ; k < nB ; k ++)
            {
               const int i = this->_iP[k], col = this->_iQ[k];
               /* never drop the pivot */
               this->Touch(col, i, k);
               this->Eliminate(i, k, first);
               this->GetUpper(col, this->_lfil);
               err = this->StoreRow(i, col, this->_w[col]);
               PARGEMSLR_RETURN_ON_ERROR(err);
            }

            /* a row of S goes to both L and U */
            for(k = nB ; k < m ; k ++)
            {
               const int i = this->_iP[k];
               this->Eliminate(i, nB, first);
               this->GetUpper(-1, 2*this->_lfil);
               for(auto &e : this->_row)
               {
                  e._col = this->_Q[e._col] - nB;
               }
               std::sort(this->_row.begin(), this->_row.end(), SmallerColumn<T>);
               if(S_j.size() + this->_row.size() > INT_MAX)
               {
                  return this->TooLarge();
               }
               for(const auto &e : this->_row)
               {
                  S_j.push_back(e._col);
                  S_a.push_back(e._val);
               }
               S_i.push_back((int)S_j.size());
               rows[k-nB] = this->_rows[i];
               cols[k-nB] = this->_cols[this->_iQ[k]];
            }

            this->FinishU(first);
            this->_m = m - nB;
            this->_rows.swap(rows);
            this->_cols.swap(cols);
            this->_S_i.swap(S_i);
            this->_S_j.swap(S_j);
            this->_S_a.swap(S_a);
            return PARGEMSLR_SUCCESS;
         }

         /* ILUT with column pivoting, short rows first. Rows without a pivot wait until all others have theirs. */
         int FactorLast()
         {
            const int         first = (int)this->_p.size(), m = this->_m;
            int               i, k = 0, err;
            std::vector<int>  order(m), left, column_of(this->_L.size(), -1);

            for(i = 0 ; i < m ; i ++)
            {
               order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b){ return this->_S_i[a+1]-this->_S_i[a] < this->_S_i[b+1]-this->_S_i[b]; });

            this->_Q.assign(m, m);
            this->_iQ.assign(m, -1);
            for(int row : order)
            {
               this->Eliminate(row, k, first);
               int    pivot = -1;
               double best = 0.0;
               for(int col : this->_upper)
               {
                  const double a = Mag(this->_w[col]) * this->_scale[col];
                  if(a > best)
                  {
                     best = a;
                     pivot = col;
                  }
               }
               if(pivot < 0 || this->IsSmall(this->_w[pivot], row, pivot))
               {
                  left.push_back(row);
                  continue;
               }
               this->GetUpper(pivot, this->_lfil);
               err = this->StoreRow(row, pivot, this->_w[pivot]);
               PARGEMSLR_RETURN_ON_ERROR(err);
               this->_Q[pivot] = k;
               this->_iQ[k] = pivot;
               k ++;
            }

            /* the others take a free column, their own one if possible */
            this->_row.clear();
            for(i = 0 ; i < m ; i ++)
            {
               if(this->_Q[i] == m)
               {
                  column_of[this->_cols[i]] = i;
               }
            }
            std::vector<int> own(left.size(), -1);
            for(size_t j = 0 ; j < left.size() ; j ++)
            {
               own[j] = column_of[this->_rows[left[j]]];
               if(own[j] >= 0)
               {
                  this->_Q[own[j]] = 0;
               }
            }
            i = 0;
            for(size_t j = 0 ; j < left.size() ; j ++)
            {
               if(own[j] < 0)
               {
                  while(this->_Q[i] != m)
                  {
                     i ++;
                  }
                  own[j] = i ++;
               }
               err = this->StoreRow(left[j], own[j], T(0.0));
               PARGEMSLR_RETURN_ON_ERROR(err);
            }

            this->FinishU(first);
            this->_m = 0;
            return PARGEMSLR_SUCCESS;
         }
      };

   }

   template <typename T>
   int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const T *A_a, double tol, int lfil, T diag_add,
                           std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<T> &L_a,
                           std::vector<T> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<T> &U_a, IluDdpqStats &stats)
   {
      int k, err;
      ilu_ddpq_detail::Factorization<T> factorization( tol, lfil, p, q, D, U_i, U_j, U_a, stats);

      if(n > 0)
      {
         err = factorization.Init(n, A_i, A_j, A_a, diag_add);
         PARGEMSLR_RETURN_ON_ERROR(err);
      }
      err = factorization.Run();
      PARGEMSLR_RETURN_ON_ERROR(err);
      err = factorization.GetL(L_i, L_j, L_a);
      PARGEMSLR_RETURN_ON_ERROR(err);

      std::vector<int> pos(n);
      for(k = 0 ; k < n ; k ++)
      {
         pos[q[k]] = k;
      }
      for(int &col : U_j)
      {
         col = pos[col];
      }

      return PARGEMSLR_SUCCESS;
   }
   template int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const float *A_a, double tol, int lfil, float diag_add,
                                    std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<float> &L_a,
                                    std::vector<float> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<float> &U_a, IluDdpqStats &stats);
   template int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const double *A_a, double tol, int lfil, double diag_add,
                                    std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<double> &L_a,
                                    std::vector<double> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<double> &U_a, IluDdpqStats &stats);
   template int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const complexs *A_a, double tol, int lfil, complexs diag_add,
                                    std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<complexs> &L_a,
                                    std::vector<complexs> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<complexs> &U_a, IluDdpqStats &stats);
   template int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const complexd *A_a, double tol, int lfil, complexd diag_add,
                                    std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<complexd> &L_a,
                                    std::vector<complexd> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<complexd> &U_a, IluDdpqStats &stats);

}
