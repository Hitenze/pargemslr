/**
 * @file ilu_supernodal.cpp
 * @brief Supernodal threshold ILU, see ilu_supernodal.hpp.
 */

#include <vector>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <limits>
#include "../utils/utils.hpp"
#include "../utils/parallel.hpp"
#include "../utils/protos.hpp"
#include "ilu_supernodal.hpp"
#include "../utils/fill_ordering.hpp"

namespace pargemslr
{

   namespace ilu_supernodal_detail
   {

      /* dense kernels */

#ifndef PARGEMSLR_MKL
      extern "C"
      {
         void strsm_(char *side, char *uplo, char *transa, char *diag, int *m, int *n, const float *alpha, const float *a, int *lda, float *b, int *ldb);
         void dtrsm_(char *side, char *uplo, char *transa, char *diag, int *m, int *n, const double *alpha, const double *a, int *lda, double *b, int *ldb);
         void ctrsm_(char *side, char *uplo, char *transa, char *diag, int *m, int *n, const void *alpha, const void *a, int *lda, void *b, int *ldb);
         void ztrsm_(char *side, char *uplo, char *transa, char *diag, int *m, int *n, const void *alpha, const void *a, int *lda, void *b, int *ldb);
      }
#define PARGEMSLR_SN_STRSM(...) strsm_(__VA_ARGS__)
#define PARGEMSLR_SN_DTRSM(...) dtrsm_(__VA_ARGS__)
#define PARGEMSLR_SN_CTRSM(s,u,t,d,m,n,al,a,la,b,lb) ctrsm_(s,u,t,d,m,n,(const void*)(al),(const void*)(a),la,(void*)(b),lb)
#define PARGEMSLR_SN_ZTRSM(s,u,t,d,m,n,al,a,la,b,lb) ztrsm_(s,u,t,d,m,n,(const void*)(al),(const void*)(a),la,(void*)(b),lb)
#else
      /* MKL declares the TRSM routines in mkl.h (included by protos.hpp) */
#define PARGEMSLR_SN_STRSM(...) strsm(__VA_ARGS__)
#define PARGEMSLR_SN_DTRSM(...) dtrsm(__VA_ARGS__)
#define PARGEMSLR_SN_CTRSM(s,u,t,d,m,n,al,a,la,b,lb) ctrsm(s,u,t,d,m,n,(const MKL_Complex8*)(al),(const MKL_Complex8*)(a),la,(MKL_Complex8*)(b),lb)
#define PARGEMSLR_SN_ZTRSM(s,u,t,d,m,n,al,a,la,b,lb) ztrsm(s,u,t,d,m,n,(const MKL_Complex16*)(al),(const MKL_Complex16*)(a),la,(MKL_Complex16*)(b),lb)
#endif

      /* B = alpha * op(A)^{-1} B or B * op(A)^{-1}, alpha = 1 */
      inline void Trsm( char side, char uplo, char diag, int m, int n, const float *a, int lda, float *b, int ldb)
      {
         char tr = 'N'; float one = 1.0f;
         PARGEMSLR_SN_STRSM( &side, &uplo, &tr, &diag, &m, &n, &one, a, &lda, b, &ldb);
      }
      inline void Trsm( char side, char uplo, char diag, int m, int n, const double *a, int lda, double *b, int ldb)
      {
         char tr = 'N'; double one = 1.0;
         PARGEMSLR_SN_DTRSM( &side, &uplo, &tr, &diag, &m, &n, &one, a, &lda, b, &ldb);
      }
      inline void Trsm( char side, char uplo, char diag, int m, int n, const complexs *a, int lda, complexs *b, int ldb)
      {
         char tr = 'N'; complexs one(1.0f, 0.0f);
         PARGEMSLR_SN_CTRSM( &side, &uplo, &tr, &diag, &m, &n, &one, a, &lda, b, &ldb);
      }
      inline void Trsm( char side, char uplo, char diag, int m, int n, const complexd *a, int lda, complexd *b, int ldb)
      {
         char tr = 'N'; complexd one(1.0, 0.0);
         PARGEMSLR_SN_ZTRSM( &side, &uplo, &tr, &diag, &m, &n, &one, a, &lda, b, &ldb);
      }

      /* C = alpha * A * B + beta * C */
      inline void Gemm( int m, int n, int k, float alpha, const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc)
      {
         char tr = 'N';
         PARGEMSLR_BLASLAPACK_SGEMM( &tr, &tr, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
      }
      inline void Gemm( int m, int n, int k, double alpha, const double *a, int lda, const double *b, int ldb, double beta, double *c, int ldc)
      {
         char tr = 'N';
         PARGEMSLR_BLASLAPACK_DGEMM( &tr, &tr, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
      }
      inline void Gemm( int m, int n, int k, complexs alpha, const complexs *a, int lda, const complexs *b, int ldb, complexs beta, complexs *c, int ldc)
      {
         char tr = 'N';
         PARGEMSLR_BLASLAPACK_CGEMM( &tr, &tr, &m, &n, &k, (const ccomplexs*)&alpha, (const ccomplexs*)a, &lda, (const ccomplexs*)b, &ldb, (const ccomplexs*)&beta, (ccomplexs*)c, &ldc);
      }
      inline void Gemm( int m, int n, int k, complexd alpha, const complexd *a, int lda, const complexd *b, int ldb, complexd beta, complexd *c, int ldc)
      {
         char tr = 'N';
         PARGEMSLR_BLASLAPACK_ZGEMM( &tr, &tr, &m, &n, &k, (const ccomplexd*)&alpha, (const ccomplexd*)a, &lda, (const ccomplexd*)b, &ldb, (const ccomplexd*)&beta, (ccomplexd*)c, &ldc);
      }

      /* recursive in-place LU without pivoting of an m x n column-major panel (m >= n);
       * small pivots are replaced as in ILUT */
      template <typename T>
      void LuPanel( int m, int n, T *A, int lda, int &nsmall)
      {
         if( n <= 16 )
         {
            for( int k = 0; k < n; k++ )
            {
               T *colk = A + (size_t)k * lda;
               if( PargemslrAbs( colk[k] ) < 1e-06 )
               {
                  colk[k] = T(1e-06);
                  nsmall++;
               }
               T piv_inv = T(1.0) / colk[k];
               for( int i = k + 1; i < m; i++ )
               {
                  colk[i] *= piv_inv;
               }
               for( int j = k + 1; j < n; j++ )
               {
                  T *colj = A + (size_t)j * lda;
                  T akj = colj[k];
                  if( PargemslrAbs( akj ) == 0 )
                  {
                     continue;
                  }
                  for( int i = k + 1; i < m; i++ )
                  {
                     colj[i] -= colk[i] * akj;
                  }
               }
            }
            return;
         }
         int n1 = n / 2, n2 = n - n1;
         LuPanel( m, n1, A, lda, nsmall);
         Trsm( 'L', 'L', 'U', n1, n2, A, lda, A + (size_t)n1 * lda, lda);
         Gemm( m - n1, n2, n1, T(-1.0), A + n1, lda, A + (size_t)n1 * lda, lda, T(1.0), A + n1 + (size_t)n1 * lda, lda);
         LuPanel( m - n1, n2, A + n1 + (size_t)n1 * lda, lda, nsmall);
      }

      /* sparse helpers */

      /* B = A^T (CSR in, CSR out) */
      template <typename T>
      void Transpose( int n, const int *A_i, const int *A_j, const T *A_a, std::vector<int> &B_i, std::vector<int> &B_j, std::vector<T> &B_a)
      {
         int nnz = A_i[n];
         B_i.assign( n + 1, 0);
         B_j.resize( nnz);
         B_a.resize( nnz);
         for( int p = 0; p < nnz; p++ )
         {
            B_i[A_j[p] + 1]++;
         }
         for( int i = 0; i < n; i++ )
         {
            B_i[i + 1] += B_i[i];
         }
         std::vector<int> next( B_i.begin(), B_i.end() - 1);
         for( int i = 0; i < n; i++ )
         {
            for( int p = A_i[i]; p < A_i[i + 1]; p++ )
            {
               int q = next[A_j[p]]++;
               B_j[q] = i;
               B_a[q] = A_a[p];
            }
         }
      }

      /* B = A(p,p), ip is the inverse of p */
      template <typename T>
      void Permute( int n, const int *A_i, const int *A_j, const T *A_a, const int *p, const int *ip, std::vector<int> &B_i, std::vector<int> &B_j, std::vector<T> &B_a)
      {
         int nnz = A_i[n];
         B_i.resize( n + 1);
         B_j.resize( nnz);
         B_a.resize( nnz);
         B_i[0] = 0;
         int q = 0;
         for( int k = 0; k < n; k++ )
         {
            int i = p[k];
            for( int r = A_i[i]; r < A_i[i + 1]; r++ )
            {
               B_j[q] = ip[A_j[r]];
               B_a[q] = A_a[r];
               q++;
            }
            B_i[k + 1] = q;
         }
      }

      /* elimination tree of the pattern of B + B^T, given B (rows) and B^T (rows) */
      inline void Etree( int n, const int *B_i, const int *B_j, const int *Bt_i, const int *Bt_j, std::vector<int> &parent)
      {
         std::vector<int> ancestor( n, -1);
         parent.assign( n, -1);
         for( int k = 0; k < n; k++ )
         {
            for( int pass = 0; pass < 2; pass++ )
            {
               const int *ia = pass ? Bt_i : B_i;
               const int *ja = pass ? Bt_j : B_j;
               for( int p = ia[k]; p < ia[k + 1]; p++ )
               {
                  int i = ja[p];
                  while( i != -1 && i < k )
                  {
                     int inext = ancestor[i];
                     ancestor[i] = k;
                     if( inext == -1 )
                     {
                        parent[i] = k;
                     }
                     i = inext;
                  }
               }
            }
         }
      }

      /* postorder of a forest given by parent, children visited in increasing order */
      inline void Postorder( int n, const std::vector<int> &parent, std::vector<int> &post)
      {
         std::vector<int> head( n, -1), next( n, -1), stack;
         for( int j = n - 1; j >= 0; j-- )
         {
            if( parent[j] != -1 )
            {
               next[j] = head[parent[j]];
               head[parent[j]] = j;
            }
         }
         post.resize( n);
         int k = 0;
         stack.reserve( 64);
         for( int r = 0; r < n; r++ )
         {
            if( parent[r] != -1 )
            {
               continue;
            }
            stack.push_back( r);
            while( !stack.empty() )
            {
               int p = stack.back();
               int c = head[p];
               if( c == -1 )
               {
                  stack.pop_back();
                  post[k++] = p;
               }
               else
               {
                  head[p] = next[c];
                  stack.push_back( c);
               }
            }
         }
      }

      /* least common ancestor helper for the column counts (skeleton matrix test) */
      inline int Leaf( int i, int j, const int *first, int *maxfirst, int *prevleaf, int *ancestor, int &jleaf)
      {
         jleaf = 0;
         if( i <= j || first[j] <= maxfirst[i] )
         {
            return -1;
         }
         maxfirst[i] = first[j];
         int jprev = prevleaf[i];
         prevleaf[i] = j;
         jleaf = ( jprev == -1 ) ? 1 : 2;
         if( jleaf == 1 )
         {
            return i;
         }
         int q = jprev;
         while( q != ancestor[q] )
         {
            q = ancestor[q];
         }
         int s = jprev;
         while( s != q )
         {
            int sp = ancestor[s];
            ancestor[s] = q;
            s = sp;
         }
         return q;
      }

      /* column counts (with diagonal) of the Cholesky factor of B + B^T, postordered tree */
      inline void ColCounts( int n, const int *B_i, const int *B_j, const int *Bt_i, const int *Bt_j, const std::vector<int> &parent, std::vector<int> &cc)
      {
         std::vector<int> first( n, -1), maxfirst( n, -1), prevleaf( n, -1), ancestor( n);
         cc.assign( n, 0);
         for( int k = 0; k < n; k++ )
         {
            int j = k;
            cc[j] = ( first[j] == -1 ) ? 1 : 0;
            for( ; j != -1 && first[j] == -1; j = parent[j] )
            {
               first[j] = k;
            }
         }
         for( int i = 0; i < n; i++ )
         {
            ancestor[i] = i;
         }
         for( int j = 0; j < n; j++ )
         {
            if( parent[j] != -1 )
            {
               cc[parent[j]]--;
            }
            for( int pass = 0; pass < 2; pass++ )
            {
               const int *ia = pass ? Bt_i : B_i;
               const int *ja = pass ? Bt_j : B_j;
               for( int p = ia[j]; p < ia[j + 1]; p++ )
               {
                  int i = ja[p], jleaf;
                  int q = Leaf( i, j, first.data(), maxfirst.data(), prevleaf.data(), ancestor.data(), jleaf);
                  if( jleaf >= 1 )
                  {
                     cc[j]++;
                  }
                  if( jleaf == 2 )
                  {
                     cc[q]--;
                  }
               }
            }
            if( parent[j] != -1 )
            {
               ancestor[j] = parent[j];
            }
         }
         for( int j = 0; j < n; j++ )
         {
            if( parent[j] != -1 )
            {
               cc[parent[j]] += cc[j];
            }
         }
      }

#ifndef PARGEMSLR_USE_PARMETIS
      /* sum of squared column counts per row of the Cholesky factor of the symmetric graph in order p */
      inline double FactorFlopsPerRow( int n, const int *xadj, const int *adj, const int *p)
      {
         std::vector<int> ip( n), B_i( n + 1), B_j( xadj[n]), parent, post, q( n), cc;
         auto permute = [&]( const int *pp)
         {
            for( int k = 0; k < n; k++ )
            {
               ip[pp[k]] = k;
            }
            B_i[0] = 0;
            for( int k = 0; k < n; k++ )
            {
               int nz = B_i[k];
               for( int r = xadj[pp[k]]; r < xadj[pp[k] + 1]; r++ )
               {
                  B_j[nz++] = ip[adj[r]];
               }
               B_i[k + 1] = nz;
            }
         };
         permute( p);
         Etree( n, B_i.data(), B_j.data(), B_i.data(), B_j.data(), parent);
         Postorder( n, parent, post);
         for( int k = 0; k < n; k++ )
         {
            q[k] = p[post[k]];
         }
         std::vector<int> ipost( n), parent2( n);
         for( int k = 0; k < n; k++ )
         {
            ipost[post[k]] = k;
         }
         for( int k = 0; k < n; k++ )
         {
            int pa = parent[post[k]];
            parent2[k] = ( pa == -1 ) ? -1 : ipost[pa];
         }
         permute( q.data());
         ColCounts( n, B_i.data(), B_j.data(), B_i.data(), B_j.data(), parent2, cc);
         double f = 0.0;
         for( int j = 0; j < n; j++ )
         {
            f += (double)cc[j] * cc[j];
         }
         return f / n;
      }

      /* below this AMD factor cost per row, ND ordering takes longer than the flops it saves */
      static const double kNdFlopsPerRow = 2.0e5;
#endif

      /* nested dissection ordering of the graph of A + A^T; returns false on failure */
      template <typename T>
      bool NestedDissection( int n, const int *A_i, const int *A_j, const std::vector<int> &At_i, const std::vector<int> &At_j, std::vector<int> &perm)
      {
         std::vector<long int> xadj( n + 1), adjncy;
         std::vector<int> mark( n, -1);
         adjncy.reserve( 2 * (size_t)A_i[n]);
         xadj[0] = 0;
         for( int i = 0; i < n; i++ )
         {
            mark[i] = i;
            for( int pass = 0; pass < 2; pass++ )
            {
               const int *ia = pass ? At_i.data() : A_i;
               const int *ja = pass ? At_j.data() : A_j;
               for( int p = ia[i]; p < ia[i + 1]; p++ )
               {
                  int j = ja[p];
                  if( mark[j] != i )
                  {
                     mark[j] = i;
                     adjncy.push_back( j);
                  }
               }
            }
            xadj[i + 1] = (long int)adjncy.size();
         }
         if( adjncy.empty() )
         {
            return false;
         }
#ifndef PARGEMSLR_USE_PARMETIS
         /* built-in nested dissection (METIS is not linked without ParMETIS) */
         if( adjncy.size() > (size_t)INT_MAX )
         {
            return false;
         }
         {
            std::vector<int> ixadj( n + 1), iadj( adjncy.size());
            for( int i = 0; i <= n; i++ ) ixadj[i] = (int)xadj[i];
            for( size_t k = 0; k < adjncy.size(); k++ ) iadj[k] = (int)adjncy[k];
            perm.resize( n);
            const bool amd = ford::AmdOrder( n, ixadj.data(), iadj.data(), perm.data()) == 0;
            if( amd && FactorFlopsPerRow( n, ixadj.data(), iadj.data(), perm.data()) < kNdFlopsPerRow )
            {
               return true;
            }
            std::vector<int> nd( n);
            if( ford::NestedDissectionOrder( n, ixadj.data(), iadj.data(), nd.data()) == 0 )
            {
               perm.swap( nd);
               return true;
            }
            /* keep the AMD order if nested dissection fails */
            return amd;
         }
#else
         long int nv = n;
         std::vector<long int> mperm( n), miperm( n);
         int err = METIS_NodeND( &nv, xadj.data(), adjncy.data(), NULL, NULL, mperm.data(), miperm.data());
         if( err != 1 )
         {
            return false;
         }
         /* METIS: row i of the permuted matrix is row perm[i] of the original */
         perm.resize( n);
         for( int i = 0; i < n; i++ )
         {
            perm[i] = (int)mperm[i];
         }
         return true;
#endif
      }

      template <typename T>
      struct Contribution
      {
         std::vector<int>  _rows;
         std::vector<int>  _cols;
         std::vector<T>    _val;      /* column major, _rows.size() x _cols.size() */
      };

      /* subtrees with at most this many columns become one supernode */
      static const int kRelaxedSubtree = 16;
      
      /* see the early check in IluSupernodalFactorHost */
      static const double kGivenOrderFillFactor = 50.0;

   } /* namespace ilu_supernodal_detail */

   template <typename T>
   int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const T *A_a, double tol, const T *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<T> &L_a,
                                 std::vector<T> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<T> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic)
   {
      using namespace ilu_supernodal_detail;
      typedef decltype( PargemslrAbs( T() ) ) RT;
      typedef std::chrono::steady_clock clk;

      std::memset( &stats, 0, sizeof(IluSupernodalStats));

      if( n <= 0 )
      {
         perm.clear(); L_i.assign( 1, 0); U_i.assign( 1, 0); L_j.clear(); L_a.clear(); U_j.clear(); U_a.clear(); D.clear();
         return PARGEMSLR_SUCCESS;
      }

      auto t0 = clk::now();

      std::vector<int> At_i, At_j;
      {
         std::vector<T> At_a;
         Transpose( n, A_i, A_j, A_a, At_i, At_j, At_a);
      }
      
      /* 0. cheap check in the given order: its fill is rarely more than kGivenOrderFillFactor times
       *    the ND fill, so decline before the ordering if even that bound is too large */
      if( max_avg_row_nnz > 0.0 )
      {
         std::vector<int> g_parent, g_post, g_ip( n), G_i, G_j, Gt_i, Gt_j, g_cc;
         std::vector<T> G_a, Gt_a;
         Etree( n, A_i, A_j, At_i.data(), At_j.data(), g_parent);
         Postorder( n, g_parent, g_post);
         for( int k = 0; k < n; k++ )
         {
            g_ip[g_post[k]] = k;
         }
         Permute( n, A_i, A_j, A_a, g_post.data(), g_ip.data(), G_i, G_j, G_a);
         Transpose( n, G_i.data(), G_j.data(), G_a.data(), Gt_i, Gt_j, Gt_a);
         std::vector<int> parent2( n);
         for( int k = 0; k < n; k++ )
         {
            int pa = g_parent[g_post[k]];
            parent2[k] = ( pa == -1 ) ? -1 : g_ip[pa];
         }
         ColCounts( n, G_i.data(), G_j.data(), Gt_i.data(), Gt_j.data(), parent2, g_cc);
         long int nnz_given = n;
         for( int j = 0; j < n; j++ )
         {
            nnz_given += 2 * ( (long int)g_cc[j] - 1 );
         }
         stats._nnz_given_order = nnz_given;
         if( (double)nnz_given > kGivenOrderFillFactor * max_avg_row_nnz * (double)n )
         {
            stats._t_order = std::chrono::duration<double>( clk::now() - t0 ).count();
            perm.clear();
            return PARGEMSLR_ILU_SUPERNODAL_DECLINED;
         }
      }

      /* 1. nested dissection ordering of A + A^T, then postorder of the elimination tree */
      std::vector<int> p0;
      if( !NestedDissection<T>( n, A_i, A_j, At_i, At_j, p0) )
      {
         p0.resize( n);
         for( int i = 0; i < n; i++ )
         {
            p0[i] = i;
         }
      }
      std::vector<int>().swap( At_i);
      std::vector<int>().swap( At_j);

      auto t1 = clk::now();

      std::vector<int> ip( n), B_i, B_j, Bt_i, Bt_j, parent, post;
      std::vector<T> B_a, Bt_a;
      for( int i = 0; i < n; i++ )
      {
         ip[p0[i]] = i;
      }
      Permute( n, A_i, A_j, A_a, p0.data(), ip.data(), B_i, B_j, B_a);
      Transpose( n, B_i.data(), B_j.data(), B_a.data(), Bt_i, Bt_j, Bt_a);
      Etree( n, B_i.data(), B_j.data(), Bt_i.data(), Bt_j.data(), parent);
      Postorder( n, parent, post);

      /* final ordering, relabel the tree */
      perm.resize( n);
      std::vector<int> ipost( n);
      for( int k = 0; k < n; k++ )
      {
         perm[k] = p0[post[k]];
         ipost[post[k]] = k;
      }
      {
         std::vector<int> parent2( n);
         for( int k = 0; k < n; k++ )
         {
            int pa = parent[post[k]];
            parent2[k] = ( pa == -1 ) ? -1 : ipost[pa];
         }
         parent.swap( parent2);
      }
      std::vector<int>().swap( p0);
      std::vector<int>().swap( post);
      std::vector<int>().swap( ipost);
      for( int i = 0; i < n; i++ )
      {
         ip[perm[i]] = i;
      }
      Permute( n, A_i, A_j, A_a, perm.data(), ip.data(), B_i, B_j, B_a);
      Transpose( n, B_i.data(), B_j.data(), B_a.data(), Bt_i, Bt_j, Bt_a);

      /* 2. column counts and supernodes */
      std::vector<int> cc;
      ColCounts( n, B_i.data(), B_j.data(), Bt_i.data(), Bt_j.data(), parent, cc);

      std::vector<int> nchild( n, 0), subsize( n, 1);
      for( int j = 0; j < n; j++ )
      {
         if( parent[j] != -1 )
         {
            nchild[parent[j]]++;
            subsize[parent[j]] += subsize[j];
         }
      }
      std::vector<char> relaxed( n, 0), start( n, 1);
      for( int j = 0; j < n; j++ )
      {
         if( subsize[j] <= kRelaxedSubtree && ( parent[j] == -1 || subsize[parent[j]] > kRelaxedSubtree ) )
         {
            int a = j - subsize[j] + 1;
            for( int k = a; k <= j; k++ )
            {
               relaxed[k] = 1;
               start[k] = ( k == a );
            }
         }
      }
      for( int j = 1; j < n; j++ )
      {
         if( !relaxed[j] && !relaxed[j - 1] && parent[j - 1] == j && cc[j - 1] == cc[j] + 1 && nchild[j] == 1 )
         {
            start[j] = 0;
         }
      }
      std::vector<int> sn_first, snode_of( n);
      for( int j = 0; j < n; j++ )
      {
         if( start[j] )
         {
            sn_first.push_back( j);
         }
         snode_of[j] = (int)sn_first.size() - 1;
      }
      int nsn = (int)sn_first.size();
      sn_first.push_back( n);
      stats._nsupernodes = nsn;
      size_t nnz_bound = 0;
      for( int j = 0; j < n; j++ )
      {
         nnz_bound += (size_t)cc[j] - 1;
      }
      stats._nnz_symbolic = 2 * (long int)nnz_bound + n;
      if( check_after_symbolic && max_avg_row_nnz > 0.0 && (double)stats._nnz_symbolic > max_avg_row_nnz * (double)n )
      {
         stats._t_order = std::chrono::duration<double>( t1 - t0 ).count();
         stats._t_symbolic = std::chrono::duration<double>( clk::now() - t1 ).count();
         return PARGEMSLR_ILU_SUPERNODAL_DECLINED;
      }
      std::vector<int>().swap( cc);
      std::vector<int>().swap( nchild);
      std::vector<int>().swap( subsize);
      std::vector<char>().swap( relaxed);
      std::vector<char>().swap( start);
      std::vector<int>().swap( parent);

      /* row scales for dropping: tol times the average magnitude of the row (as in ILUT) */
      std::vector<RT> tolnorm( n);
      std::vector<T> dadd( n, T(0.0));
      for( int i = 0; i < n; i++ )
      {
         RT s = 0;
         for( int p = B_i[i]; p < B_i[i + 1]; p++ )
         {
            s += PargemslrAbs( B_a[p]);
         }
         int len = B_i[i + 1] - B_i[i];
         if( diag_add )
         {
            dadd[i] = diag_add[perm[i]];
         }
         if( len == 0 || s == 0 )
         {
            /* empty or all-zero row: unit pivot, as in ILUT */
            tolnorm[i] = (RT)tol;
            dadd[i] += T(PARGEMSLR_ILU_ZERO_ROW_PIVOT);
            continue;
         }
         tolnorm[i] = (RT)tol * s / (RT)len;
      }

      auto t2 = clk::now();

      /* 3. numeric multifrontal factorization with dropping */
      std::vector<std::vector<Contribution<T> > > pending( nsn);
      std::vector<int> rowpos( n, -1), colpos( n, -1);
      std::vector<int> Rg, Cg, keepr, keepc, xr, xc, rowmap, ucount;
      std::vector<size_t> upos;
      std::vector<char> rstruct, cstruct, rkeep2, ckeep2;
      std::vector<RT> rmax, rscale;
      std::vector<T> F, Lk, Uk, Tm;

      std::vector<size_t> Lc_ptr( n + 1, 0);
      std::vector<int> Lc_row;
      std::vector<T> Lc_val;
      U_i.assign( n + 1, 0);
      U_j.clear();
      U_a.clear();
      D.assign( n, T(0.0));
      /* the factors fit in the symbolic structure of A + A^T */
      Lc_row.reserve( nnz_bound);
      Lc_val.reserve( nnz_bound);
      U_j.reserve( nnz_bound);
      U_a.reserve( nnz_bound);

      double flops = 0.0;
      int nsmall = 0;

      for( int s = 0; s < nsn; s++ )
      {
         int f = sn_first[s], l = sn_first[s + 1] - 1, w = l - f + 1;

         /* front structure: pivots, then the other rows (columns) in increasing order */
         for( int k = 0; k < w; k++ )
         {
            rowpos[f + k] = k;
            colpos[f + k] = k;
         }
         xr.clear();
         xc.clear();
         for( int j = f; j <= l; j++ )
         {
            for( int p = Bt_i[j]; p < Bt_i[j + 1]; p++ )
            {
               int i = Bt_j[p];
               if( i > l && rowpos[i] == -1 )
               {
                  rowpos[i] = -2;
                  xr.push_back( i);
               }
            }
            for( int p = B_i[j]; p < B_i[j + 1]; p++ )
            {
               int i = B_j[p];
               if( i > l && colpos[i] == -1 )
               {
                  colpos[i] = -2;
                  xc.push_back( i);
               }
            }
         }
         for( size_t c = 0; c < pending[s].size(); c++ )
         {
            for( int i : pending[s][c]._rows )
            {
               if( rowpos[i] == -1 )
               {
                  rowpos[i] = -3;
                  xr.push_back( i);
               }
            }
            for( int i : pending[s][c]._cols )
            {
               if( colpos[i] == -1 )
               {
                  colpos[i] = -3;
                  xc.push_back( i);
               }
            }
         }
         std::sort( xr.begin(), xr.end());
         std::sort( xc.begin(), xc.end());
         int mr = w + (int)xr.size(), mc = w + (int)xc.size();
         Rg.resize( mr);
         Cg.resize( mc);
         rstruct.assign( mr, 1);
         cstruct.assign( mc, 1);
         for( int k = 0; k < w; k++ )
         {
            Rg[k] = f + k;
            Cg[k] = f + k;
         }
         for( size_t a = 0; a < xr.size(); a++ )
         {
            int i = xr[a];
            rstruct[w + a] = ( rowpos[i] == -2 );
            rowpos[i] = w + (int)a;
            Rg[w + a] = i;
         }
         for( size_t a = 0; a < xc.size(); a++ )
         {
            int i = xc[a];
            cstruct[w + a] = ( colpos[i] == -2 );
            colpos[i] = w + (int)a;
            Cg[w + a] = i;
         }
         stats._max_front = PargemslrMax( stats._max_front, PargemslrMax( mr, mc));

         /* assemble: entries of A whose smaller index is a pivot of this supernode */
         size_t fsize = (size_t)mr * mc;
         if( F.size() < fsize )
         {
            F.resize( fsize);
         }
         std::fill( F.begin(), F.begin() + fsize, T(0.0));
         for( int i = f; i <= l; i++ )
         {
            int r = rowpos[i];
            for( int p = B_i[i]; p < B_i[i + 1]; p++ )
            {
               int j = B_j[p];
               if( j >= f )
               {
                  F[r + (size_t)colpos[j] * mr] += B_a[p];
               }
            }
            F[r + (size_t)r * mr] += dadd[i];
         }
         for( int j = f; j <= l; j++ )
         {
            size_t cofs = (size_t)colpos[j] * mr;
            for( int p = Bt_i[j]; p < Bt_i[j + 1]; p++ )
            {
               int i = Bt_j[p];
               if( i > l )
               {
                  F[rowpos[i] + cofs] += Bt_a[p];
               }
            }
         }
         /* extend-add the update matrices of the children */
         for( size_t c = 0; c < pending[s].size(); c++ )
         {
            Contribution<T> &ct = pending[s][c];
            int nr = (int)ct._rows.size();
            rowmap.resize( nr);
            for( int a = 0; a < nr; a++ )
            {
               rowmap[a] = rowpos[ct._rows[a]];
            }
            /* rows are sorted: contiguous runs map to contiguous runs */
            bool contiguous = ( nr > 0 && rowmap[nr - 1] - rowmap[0] == nr - 1 );
            for( size_t b = 0; b < ct._cols.size(); b++ )
            {
               T *fc = F.data() + (size_t)colpos[ct._cols[b]] * mr;
               const T *vc = ct._val.data() + b * nr;
               if( contiguous )
               {
                  fc += rowmap[0];
                  for( int a = 0; a < nr; a++ )
                  {
                     fc[a] += vc[a];
                  }
               }
               else
               {
                  for( int a = 0; a < nr; a++ )
                  {
                     fc[rowmap[a]] += vc[a];
                  }
               }
            }
         }
         std::vector<Contribution<T> >().swap( pending[s]);

         /* factor the pivot columns: L11\U11 and L21 */
         LuPanel( mr, w, F.data(), mr, nsmall);
         /* U12 = L11^{-1} F12 */
         if( mc > w )
         {
            Trsm( 'L', 'L', 'U', w, mc - w, F.data(), mr, F.data() + (size_t)w * mr, mr);
         }
         flops += 2.0 / 3.0 * w * (double)w * w + (double)w * w * ( mr - w ) + (double)w * w * ( mc - w );

         /* keep fill rows of L21 and fill columns of U12 that are large enough */
         keepr.clear();
         keepc.clear();
         for( int r = w; r < mr; r++ )
         {
            bool keep = rstruct[r];
            if( !keep )
            {
               RT tn = tolnorm[Rg[r]];
               for( int k = 0; k < w; k++ )
               {
                  if( PargemslrAbs( F[r + (size_t)k * mr] ) * PargemslrAbs( F[k + (size_t)k * mr] ) > tn )
                  {
                     keep = true;
                     break;
                  }
               }
            }
            if( keep )
            {
               keepr.push_back( r);
            }
         }
         for( int c = w; c < mc; c++ )
         {
            bool keep = cstruct[c];
            if( !keep )
            {
               const T *fc = F.data() + (size_t)c * mr;
               for( int k = 0; k < w; k++ )
               {
                  if( PargemslrAbs( fc[k] ) > tolnorm[f + k] )
                  {
                     keep = true;
                     break;
                  }
               }
            }
            if( keep )
            {
               keepc.push_back( c);
            }
         }
         stats._dropped_rows += ( mr - w ) - (long int)keepr.size();
         stats._dropped_cols += ( mc - w ) - (long int)keepc.size();

         /* store the rows of U and the inverse pivots */
         {
            ucount.assign( w, 0);
            for( int kk = 1; kk < w; kk++ )
            {
               const T *fc = F.data() + (size_t)kk * mr;
               for( int k = 0; k < kk; k++ )
               {
                  ucount[k] += ( fc[k] != T(0.0) );
               }
            }
            for( int c : keepc )
            {
               const T *fc = F.data() + (size_t)c * mr;
               for( int k = 0; k < w; k++ )
               {
                  ucount[k] += ( fc[k] != T(0.0) );
               }
            }
            size_t pos = U_j.size();
            upos.resize( w);
            for( int k = 0; k < w; k++ )
            {
               upos[k] = pos;
               pos += ucount[k];
               U_i[f + k + 1] = (int)pos;
               D[f + k] = T(1.0) / F[k + (size_t)k * mr];
            }
            U_j.resize( pos);
            U_a.resize( pos);
            for( int kk = 1; kk < w; kk++ )
            {
               const T *fc = F.data() + (size_t)kk * mr;
               for( int k = 0; k < kk; k++ )
               {
                  if( fc[k] != T(0.0) )
                  {
                     U_j[upos[k]] = f + kk;
                     U_a[upos[k]++] = fc[k];
                  }
               }
            }
            for( int c : keepc )
            {
               const T *fc = F.data() + (size_t)c * mr;
               int gc = Cg[c];
               for( int k = 0; k < w; k++ )
               {
                  if( fc[k] != T(0.0) )
                  {
                     U_j[upos[k]] = gc;
                     U_a[upos[k]++] = fc[k];
                  }
               }
            }
         }
         /* store the columns of L */
         {
            size_t pos = Lc_row.size();
            Lc_row.resize( pos + (size_t)w * ( w - 1 ) / 2 + (size_t)w * keepr.size());
            Lc_val.resize( Lc_row.size());
            for( int k = 0; k < w; k++ )
            {
               const T *fc = F.data() + (size_t)k * mr;
               for( int kk = k + 1; kk < w; kk++ )
               {
                  if( fc[kk] != T(0.0) )
                  {
                     Lc_row[pos] = f + kk;
                     Lc_val[pos++] = fc[kk];
                  }
               }
               for( int r : keepr )
               {
                  if( fc[r] != T(0.0) )
                  {
                     Lc_row[pos] = Rg[r];
                     Lc_val[pos++] = fc[r];
                  }
               }
               Lc_ptr[f + k + 1] = pos;
            }
            Lc_row.resize( pos);
            Lc_val.resize( pos);
         }
         if( U_j.size() > (size_t)INT_MAX || Lc_row.size() > (size_t)INT_MAX )
         {
            return PARGEMSLR_ERROR_MEMORY_LOCATION;
         }

         /* update matrix F22 -= L21 * U12 (kept rows and columns only) */
         int rk = (int)keepr.size(), ck = (int)keepc.size();
         if( rk > 0 && ck > 0 )
         {
            if( (double)rk * ck >= 0.75 * (double)( mr - w ) * ( mc - w ) )
            {
               /* few dropped: zero them and update in place rather than gather */
               if( rk < mr - w )
               {
                  for( int k = 0; k < w; k++ )
                  {
                     T *fc = F.data() + (size_t)k * mr;
                     for( int r = w, a = 0; r < mr; r++ )
                     {
                        if( a < rk && keepr[a] == r )
                        {
                           a++;
                        }
                        else
                        {
                           fc[r] = T(0.0);
                        }
                     }
                  }
               }
               if( ck < mc - w )
               {
                  for( int c = w, b = 0; c < mc; c++ )
                  {
                     if( b < ck && keepc[b] == c )
                     {
                        b++;
                     }
                     else
                     {
                        std::fill( F.begin() + (size_t)c * mr, F.begin() + (size_t)c * mr + w, T(0.0));
                     }
                  }
               }
               rk = mr - w;
               ck = mc - w;
               Gemm( rk, ck, w, T(-1.0), F.data() + w, mr, F.data() + (size_t)w * mr, mr, T(1.0), F.data() + w + (size_t)w * mr, mr);
            }
            else
            {
               Lk.resize( (size_t)rk * w);
               Uk.resize( (size_t)w * ck);
               Tm.resize( (size_t)rk * ck);
               for( int k = 0; k < w; k++ )
               {
                  for( int a = 0; a < rk; a++ )
                  {
                     Lk[a + (size_t)k * rk] = F[keepr[a] + (size_t)k * mr];
                  }
               }
               for( int b = 0; b < ck; b++ )
               {
                  for( int k = 0; k < w; k++ )
                  {
                     Uk[k + (size_t)b * w] = F[k + (size_t)keepc[b] * mr];
                  }
               }
               Gemm( rk, ck, w, T(1.0), Lk.data(), rk, Uk.data(), w, T(0.0), Tm.data(), rk);
               for( int b = 0; b < ck; b++ )
               {
                  T *fc = F.data() + (size_t)keepc[b] * mr;
                  const T *tc = Tm.data() + (size_t)b * rk;
                  for( int a = 0; a < rk; a++ )
                  {
                     fc[keepr[a]] -= tc[a];
                  }
               }
            }
            flops += 2.0 * rk * (double)ck * w;
         }

         /* pass the update matrix on, without its negligible rows and columns */
         if( mr > w && mc > w )
         {
            /* copy F22 out and mark negligible rows and columns (rscale = 1/tolerance) */
            int nr = mr - w, nc = mc - w;
            rmax.assign( nr, 0);
            rscale.resize( nr);
            for( int r = 0; r < nr; r++ )
            {
               RT tn = tolnorm[Rg[w + r]];
               rscale[r] = ( tn > 0 ) ? (RT)1 / tn : std::numeric_limits<RT>::max();
            }
            ckeep2.assign( nc, 0);
            Contribution<T> ct;
            ct._val.resize( (size_t)nr * nc);
            for( int c = 0; c < nc; c++ )
            {
               const T *fc = F.data() + (size_t)( w + c ) * mr + w;
               T *vc = ct._val.data() + (size_t)c * nr;
               RT score = 0;
               for( int r = 0; r < nr; r++ )
               {
                  T x = fc[r];
                  vc[r] = x;
                  RT v = PargemslrAbs( x );
                  rmax[r] = std::max( rmax[r], v);
                  score = std::max( score, v * rscale[r]);
               }
               ckeep2[c] = ( score > 1 );
            }
            /* local indices of the kept rows and columns, then compact the block if needed */
            rowmap.clear();
            for( int r = 0; r < nr; r++ )
            {
               if( rmax[r] * rscale[r] > 1 )
               {
                  rowmap.push_back( r);
               }
            }
            keepc.clear();
            for( int c = 0; c < nc; c++ )
            {
               if( ckeep2[c] )
               {
                  keepc.push_back( c);
               }
            }
            int nrk = (int)rowmap.size(), nck = (int)keepc.size();
            if( nrk > 0 && nck > 0 )
            {
               if( nrk < nr || nck < nc )
               {
                  for( int b = 0; b < nck; b++ )
                  {
                     const T *src = ct._val.data() + (size_t)keepc[b] * nr;
                     T *dst = ct._val.data() + (size_t)b * nrk;
                     for( int a = 0; a < nrk; a++ )
                     {
                        dst[a] = src[rowmap[a]];
                     }
                  }
                  ct._val.resize( (size_t)nrk * nck);
               }
               ct._rows.resize( nrk);
               ct._cols.resize( nck);
               for( int a = 0; a < nrk; a++ )
               {
                  ct._rows[a] = Rg[w + rowmap[a]];
               }
               for( int b = 0; b < nck; b++ )
               {
                  ct._cols[b] = Cg[w + keepc[b]];
               }
               /* the owner is the supernode of the smallest index (rows and columns are sorted) */
               int owner = snode_of[PargemslrMin( ct._rows[0], ct._cols[0])];
               pending[owner].push_back( std::move( ct));
            }
         }

         /* reset the position maps */
         for( int r = 0; r < mr; r++ )
         {
            rowpos[Rg[r]] = -1;
         }
         for( int c = 0; c < mc; c++ )
         {
            colpos[Cg[c]] = -1;
         }
      }

      auto t3 = clk::now();

      /* 4. L from columns to rows */
      size_t nnzL = Lc_row.size();
      L_i.assign( n + 1, 0);
      L_j.resize( nnzL);
      L_a.resize( nnzL);
      for( size_t p = 0; p < nnzL; p++ )
      {
         L_i[Lc_row[p] + 1]++;
      }
      for( int i = 0; i < n; i++ )
      {
         L_i[i + 1] += L_i[i];
      }
      {
         std::vector<int> next( L_i.begin(), L_i.end() - 1);
         for( int k = 0; k < n; k++ )
         {
            for( size_t p = Lc_ptr[k]; p < Lc_ptr[k + 1]; p++ )
            {
               int q = next[Lc_row[p]]++;
               L_j[q] = k;
               L_a[q] = Lc_val[p];
            }
         }
      }

      stats._nnz_L = (long int)nnzL;
      stats._nnz_U = (long int)U_j.size();
      stats._small_pivots = nsmall;
      stats._flops = flops;
      stats._t_order = std::chrono::duration<double>( t1 - t0 ).count();
      stats._t_symbolic = std::chrono::duration<double>( t2 - t1 ).count();
      stats._t_numeric = std::chrono::duration<double>( clk::now() - t2 ).count();
      (void)t3;

      return PARGEMSLR_SUCCESS;
   }

   template int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const float *A_a, double tol, const float *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<float> &L_a,
                                 std::vector<float> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<float> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic);
   template int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const double *A_a, double tol, const double *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<double> &L_a,
                                 std::vector<double> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<double> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic);
   template int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const complexs *A_a, double tol, const complexs *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<complexs> &L_a,
                                 std::vector<complexs> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<complexs> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic);
   template int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const complexd *A_a, double tol, const complexd *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<complexd> &L_a,
                                 std::vector<complexd> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<complexd> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic);

}
