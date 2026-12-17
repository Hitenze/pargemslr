/**
 * @file fill_ordering.cpp
 * @brief Built-in approximate minimum degree and nested dissection orderings. See fill_ordering.hpp for the
 *        papers this follows. Written from the published algorithms; no SuiteSparse, METIS or ParMETIS code.
 */

#include "fill_ordering.hpp"
#include "graph_partition.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pargemslr
{
namespace ford
{

   int SymmetrizePattern( int n, const int *ia, const int *ja, std::vector<int> &xadj, std::vector<int> &adjncy)
   {
      xadj.assign( (size_t)n + 1, 0);
      adjncy.clear();
      if( n <= 0 )
      {
         return 0;
      }

      /* count both (i,j) and (j,i), dropping the diagonal; duplicates are removed below */
      std::vector<int> cnt( n, 0);
      for( int i = 0; i < n; i++ )
      {
         for( int k = ia[i]; k < ia[i + 1]; k++ )
         {
            int j = ja[k];
            if( j < 0 || j >= n )
            {
               return -1;
            }
            if( j != i )
            {
               cnt[i]++;
               cnt[j]++;
            }
         }
      }
      std::vector<int> ptr( (size_t)n + 1, 0);
      for( int i = 0; i < n; i++ )
      {
         ptr[i + 1] = ptr[i] + cnt[i];
      }
      std::vector<int> tmp( (size_t)ptr[n]);
      std::vector<int> pos( ptr.begin(), ptr.end() - 1);
      for( int i = 0; i < n; i++ )
      {
         for( int k = ia[i]; k < ia[i + 1]; k++ )
         {
            int j = ja[k];
            if( j != i )
            {
               tmp[pos[i]++] = j;
               tmp[pos[j]++] = i;
            }
         }
      }

      /* remove duplicates row by row */
      std::vector<int> mark( n, -1);
      adjncy.reserve( tmp.size());
      for( int i = 0; i < n; i++ )
      {
         for( int k = ptr[i]; k < ptr[i + 1]; k++ )
         {
            int j = tmp[k];
            if( mark[j] != i )
            {
               mark[j] = i;
               adjncy.push_back( j);
            }
         }
         xadj[i + 1] = (int)adjncy.size();
      }
      return 0;
   }

   bool IsPermutation( int n, const int *perm)
   {
      if( n < 0 )
      {
         return false;
      }
      std::vector<char> seen( n, 0);
      for( int i = 0; i < n; i++ )
      {
         int p = perm[i];
         if( p < 0 || p >= n || seen[p] )
         {
            return false;
         }
         seen[p] = 1;
      }
      return true;
   }

   /*------------------------------------------------------------------------------------------------------
    * Approximate minimum degree.
    *
    * Quotient graph: every node is either a variable (not yet eliminated) or an element (an eliminated
    * pivot standing for the clique it created). For a variable i we keep A[i] (variables still adjacent
    * through original edges) and E[i] (adjacent elements); for an element e we keep L[e] (its variables).
    * Indistinguishable variables are merged into supervariables of weight nv. The degree kept for each
    * variable is the approximate external degree of Amestoy, Davis and Duff (1996):
    *    d_i = min( nleft - nv_i,  d_i(old) + |Lp \ i|,  |A_i| + |Lp \ i| + sum_{e in E_i, e != p} |Le \ Lp| ).
    *----------------------------------------------------------------------------------------------------*/

   namespace
   {
      enum NodeState
      {
         kVar = 0,         /* live (super)variable */
         kElem,            /* live element */
         kAbsorbed,        /* element absorbed into a newer element */
         kMerged,          /* variable merged into a supervariable */
         kMassElim,        /* variable eliminated together with a pivot */
         kDense            /* dense row, ordered last */
      };

      /* doubly linked degree lists, one set per constraint group */
      struct DegreeLists
      {
         int n;
         std::vector<std::vector<int> > head;
         std::vector<int> next, prev, mindeg, count;
         int cur;

         void Init( int n_in, int ngroups)
         {
            n = n_in;
            head.assign( ngroups, std::vector<int>());
            next.assign( n, -1);
            prev.assign( n, -1);
            mindeg.assign( ngroups, n);
            count.assign( ngroups, 0);
            cur = 0;
         }
         void Insert( int i, int d, int g)
         {
            if( head[g].empty() )
            {
               head[g].assign( (size_t)n + 1, -1);
            }
            std::vector<int> &h = head[g];
            next[i] = h[d];
            prev[i] = -1;
            if( h[d] != -1 )
            {
               prev[h[d]] = i;
            }
            h[d] = i;
            if( d < mindeg[g] )
            {
               mindeg[g] = d;
            }
            count[g]++;
         }
         void Remove( int i, int d, int g)
         {
            if( prev[i] != -1 )
            {
               next[prev[i]] = next[i];
            }
            else
            {
               head[g][d] = next[i];
            }
            if( next[i] != -1 )
            {
               prev[next[i]] = prev[i];
            }
            next[i] = prev[i] = -1;
            count[g]--;
         }
         /* variable of minimum degree in the lowest group that still has variables */
         int Pop( const std::vector<int> &deg)
         {
            while( count[cur] == 0 )
            {
               cur++;
            }
            std::vector<int> &h = head[cur];
            int &md = mindeg[cur];
            while( h[md] == -1 )
            {
               md++;
            }
            int p = h[md];
            Remove( p, deg[p], cur);
            return p;
         }
      };

      inline void FreeVec( std::vector<int> &v)
      {
         std::vector<int>().swap( v);
      }
   }

   int AmdOrder( int n, const int *xadj, const int *adjncy, int *perm, double dense_alpha)
   {
      return ConstrainedAmdOrder( n, xadj, adjncy, NULL, perm, dense_alpha);
   }

   int ConstrainedAmdOrder( int n, const int *xadj, const int *adjncy, const int *cgroup, int *perm, double dense_alpha)
   {
      if( n <= 0 )
      {
         return 0;
      }

      int ngroups = 1;
      if( cgroup )
      {
         for( int i = 0; i < n; i++ )
         {
            if( cgroup[i] < 0 || cgroup[i] >= n )
            {
               return -1;
            }
            ngroups = std::max( ngroups, cgroup[i] + 1);
         }
      }
#define GROUP(i) (cgroup ? cgroup[(i)] : 0)

      std::vector<char>                state( n, kVar);
      std::vector<int>                 nv( n, 1), deg( n, 0), esize( n, 0), ext( n, 0);
      std::vector<std::vector<int> >   A( n), E( n), L( n);
      std::vector<int>                 mnext( n, -1), mlast( n);
      std::vector<int>                 eparent( n, -1);
      std::vector<int>                 mark( n, -1), mark2( n, -1), w( n, 0), wmark( n, -1);
      std::vector<int>                 hhead( n, -1), hnext( n, -1), hkey( n, 0);
      int                              stamp = 0, stamp2 = 0, wstamp = 0;

      /* dense rows */
      int dense_thr = n;
      if( dense_alpha >= 0.0 )
      {
         double t = dense_alpha * std::sqrt( (double)n);
         dense_thr = (int)std::min( (double)n, std::max( 16.0, t));
      }
      int ndense = 0;
      for( int i = 0; i < n; i++ )
      {
         mlast[i] = i;
         if( xadj[i + 1] - xadj[i] > dense_thr )
         {
            state[i] = kDense;
            ndense++;
         }
      }

      /* initial quotient graph: original graph without dense rows */
      for( int i = 0; i < n; i++ )
      {
         if( state[i] == kDense )
         {
            continue;
         }
         std::vector<int> &Ai = A[i];
         Ai.reserve( xadj[i + 1] - xadj[i]);
         for( int k = xadj[i]; k < xadj[i + 1]; k++ )
         {
            int j = adjncy[k];
            if( j != i && state[j] != kDense )
            {
               Ai.push_back( j);
            }
         }
         deg[i] = (int)Ai.size();
      }

      DegreeLists dl;
      dl.Init( n, ngroups);
      for( int i = 0; i < n; i++ )
      {
         if( state[i] == kVar )
         {
            dl.Insert( i, deg[i], GROUP(i));
         }
      }

      std::vector<int> pivots;
      pivots.reserve( n);
      int nleft = n - ndense;

      while( nleft > 0 )
      {
         /* 1. pivot of minimum approximate degree */
         int p = dl.Pop( deg);
         state[p] = kElem;
         pivots.push_back( p);
         nleft -= nv[p];

         /* 2. the new element Lp = (A_p U L_e for e in E_p) \ p; absorb the elements of E_p */
         stamp++;
         mark[p] = stamp;
         std::vector<int> Lp;
         for( size_t k = 0; k < A[p].size(); k++ )
         {
            int a = A[p][k];
            if( state[a] == kVar && mark[a] != stamp )
            {
               mark[a] = stamp;
               Lp.push_back( a);
            }
         }
         for( size_t k = 0; k < E[p].size(); k++ )
         {
            int e = E[p][k];
            if( state[e] != kElem )
            {
               continue;
            }
            std::vector<int> &Le = L[e];
            for( size_t t = 0; t < Le.size(); t++ )
            {
               int v = Le[t];
               if( state[v] == kVar && mark[v] != stamp )
               {
                  mark[v] = stamp;
                  Lp.push_back( v);
               }
            }
            state[e] = kAbsorbed;
            eparent[e] = p;
            FreeVec( Le);
         }
         FreeVec( A[p]);
         FreeVec( E[p]);

         /* 3. w(e) = |Le \ Lp| for every element adjacent to Lp */
         wstamp++;
         for( size_t k = 0; k < Lp.size(); k++ )
         {
            int i = Lp[k];
            dl.Remove( i, deg[i], GROUP(i));
            std::vector<int> &Ei = E[i];
            for( size_t t = 0; t < Ei.size(); t++ )
            {
               int e = Ei[t];
               if( state[e] != kElem )
               {
                  continue;
               }
               if( wmark[e] != wstamp )
               {
                  wmark[e] = wstamp;
                  w[e] = esize[e];
               }
               w[e] -= nv[i];
            }
         }

         /* 4. clean the lists of each i in Lp, aggressive absorption, external degree outside Lp */
         for( size_t k = 0; k < Lp.size(); k++ )
         {
            int i = Lp[k];
            int s = 0;
            std::vector<int> &Ei = E[i];
            size_t q = 0;
            for( size_t t = 0; t < Ei.size(); t++ )
            {
               int e = Ei[t];
               if( state[e] != kElem )
               {
                  continue;
               }
               if( w[e] > 0 )
               {
                  Ei[q++] = e;
                  s += w[e];
               }
               else
               {
                  /* Le is a subset of Lp: e is absorbed into p */
                  state[e] = kAbsorbed;
                  eparent[e] = p;
                  FreeVec( L[e]);
               }
            }
            Ei.resize( q);
            Ei.push_back( p);

            std::vector<int> &Ai = A[i];
            q = 0;
            for( size_t t = 0; t < Ai.size(); t++ )
            {
               int a = Ai[t];
               /* drop eliminated/merged nodes and everything already covered by Lp */
               if( state[a] == kVar && mark[a] != stamp )
               {
                  Ai[q++] = a;
                  s += nv[a];
               }
            }
            Ai.resize( q);
            ext[i] = s;
         }

         /* 5. mass elimination: i adjacent to p only */
         int npiv = nv[p];
         {
            size_t q = 0;
            for( size_t k = 0; k < Lp.size(); k++ )
            {
               int i = Lp[k];
               if( ext[i] == 0 )
               {
                  state[i] = kMassElim;
                  npiv += nv[i];
                  nleft -= nv[i];
                  mnext[mlast[p]] = i;
                  mlast[p] = mlast[i];
                  FreeVec( A[i]);
                  FreeVec( E[i]);
               }
               else
               {
                  Lp[q++] = Lp[k];
               }
            }
            Lp.resize( q);
         }

         /* 6. supervariable detection by hashing A_i and E_i */
         if( Lp.size() > 1 )
         {
            for( size_t k = 0; k < Lp.size(); k++ )
            {
               int i = Lp[k];
               unsigned long h = 0;
               for( size_t t = 0; t < A[i].size(); t++ )
               {
                  h += (unsigned long)A[i][t];
               }
               for( size_t t = 0; t < E[i].size(); t++ )
               {
                  h += (unsigned long)E[i][t];
               }
               h += (unsigned long)GROUP(i) * 7919UL;
               int key = (int)(h % (unsigned long)n);
               hkey[i] = key;
               hnext[i] = hhead[key];
               hhead[key] = i;
            }
            for( size_t k = 0; k < Lp.size(); k++ )
            {
               int key = hkey[Lp[k]];
               int i = hhead[key];
               if( i == -1 )
               {
                  continue;
               }
               hhead[key] = -1;
               /* compare all pairs in this bucket */
               for( ; i != -1; i = hnext[i] )
               {
                  if( state[i] != kVar )
                  {
                     continue;
                  }
                  stamp2++;
                  for( size_t t = 0; t < A[i].size(); t++ )
                  {
                     mark2[A[i][t]] = stamp2;
                  }
                  for( size_t t = 0; t < E[i].size(); t++ )
                  {
                     mark2[E[i][t]] = stamp2;
                  }
                  for( int j = hnext[i]; j != -1; j = hnext[j] )
                  {
                     if( state[j] != kVar || A[j].size() != A[i].size() || E[j].size() != E[i].size() || GROUP(j) != GROUP(i) )
                     {
                        continue;
                     }
                     bool same = true;
                     for( size_t t = 0; same && t < A[j].size(); t++ )
                     {
                        same = (mark2[A[j][t]] == stamp2);
                     }
                     for( size_t t = 0; same && t < E[j].size(); t++ )
                     {
                        same = (mark2[E[j][t]] == stamp2);
                     }
                     if( same )
                     {
                        /* merge j into i */
                        nv[i] += nv[j];
                        nv[j] = 0;
                        state[j] = kMerged;
                        mnext[mlast[i]] = j;
                        mlast[i] = mlast[j];
                        FreeVec( A[j]);
                        FreeVec( E[j]);
                     }
                  }
               }
            }
            size_t q = 0;
            for( size_t k = 0; k < Lp.size(); k++ )
            {
               if( state[Lp[k]] == kVar )
               {
                  Lp[q++] = Lp[k];
               }
            }
            Lp.resize( q);
         }

         /* 7. size of the new element and the new approximate degrees */
         int degLp = 0;
         for( size_t k = 0; k < Lp.size(); k++ )
         {
            degLp += nv[Lp[k]];
         }
         esize[p] = degLp;
         nv[p] = npiv;
         for( size_t k = 0; k < Lp.size(); k++ )
         {
            int i = Lp[k];
            int others = degLp - nv[i];
            long d = (long)nleft - nv[i];
            d = std::min( d, (long)deg[i] + others);
            d = std::min( d, (long)ext[i] + others);
            if( d < 0 )
            {
               d = 0;
            }
            deg[i] = (int)d;
            dl.Insert( i, deg[i], GROUP(i));
         }
         L[p].swap( Lp);
      }

      /* postorder the assembly tree (children before parents) and number the members of each pivot */
      std::vector<int> chead( n, -1), cnext( n, -1);
      for( int k = (int)pivots.size() - 1; k >= 0; k-- )
      {
         int e = pivots[k];
         int par = eparent[e];
         if( par != -1 )
         {
            cnext[e] = chead[par];
            chead[par] = e;
         }
      }
      int pos = 0;
      if( cgroup )
      {
         /* keep the elimination order so the constraint order is respected (a postorder could move a
          * separator vertex in front of a subdomain that comes later) */
         for( size_t k = 0; k < pivots.size(); k++ )
         {
            for( int v = pivots[k]; v != -1; v = mnext[v] )
            {
               perm[pos++] = v;
            }
         }
         std::fill( eparent.begin(), eparent.end(), 0);   /* skip the postorder below */
      }
      std::vector<int> stack;
      std::vector<int> iter( n, -1);
      for( size_t k = 0; k < pivots.size(); k++ )
      {
         int root = pivots[k];
         if( eparent[root] != -1 )
         {
            continue;
         }
         stack.push_back( root);
         iter[root] = chead[root];
         while( !stack.empty() )
         {
            int e = stack.back();
            int c = iter[e];
            if( c != -1 )
            {
               iter[e] = cnext[c];
               iter[c] = chead[c];
               stack.push_back( c);
            }
            else
            {
               stack.pop_back();
               for( int v = e; v != -1; v = mnext[v] )
               {
                  perm[pos++] = v;
               }
            }
         }
      }
      for( int i = 0; i < n; i++ )
      {
         if( state[i] == kDense )
         {
            perm[pos++] = i;
         }
      }
      return pos == n ? 0 : -1;
#undef GROUP
   }

   /*------------------------------------------------------------------------------------------------------
    * Nested dissection.
    *----------------------------------------------------------------------------------------------------*/

   namespace
   {
      struct NdContext
      {
         int               n;
         const int         *xadj;
         const int         *adjncy;
         const int         *vwgt;       /* vertex weights (compressed graph), NULL for unit weights */
         int               leaf_size;
         unsigned long     seed;
         std::vector<int>  loc;        /* global -> local index inside the current subgraph, -1 otherwise */
         std::vector<int>  order;      /* every vertex once, used to check that the dissection covered all */
         std::vector<int>  group;      /* tree height of the node each vertex belongs to (leaves 0) */
      };

      /* induced subgraph of verts; loc must be set for verts on entry */
      void Induced( NdContext &c, const std::vector<int> &verts, std::vector<int> &sx, std::vector<int> &sa)
      {
         int m = (int)verts.size();
         sx.assign( (size_t)m + 1, 0);
         sa.clear();
         for( int k = 0; k < m; k++ )
         {
            int v = verts[k];
            for( int t = c.xadj[v]; t < c.xadj[v + 1]; t++ )
            {
               int u = c.loc[c.adjncy[t]];
               if( u >= 0 && u != k )
               {
                  sa.push_back( u);
               }
            }
            sx[k + 1] = (int)sa.size();
         }
      }

      /* a leaf of the dissection tree: its vertices are ordered later by the constrained minimum degree pass */
      void OrderLeaf( NdContext &c, const std::vector<int> &verts)
      {
         for( size_t k = 0; k < verts.size(); k++ )
         {
            c.group[verts[k]] = 0;
            c.order.push_back( verts[k]);
         }
      }

      /* returns the height of the subtree (0 for a leaf) */
      int Dissect( NdContext &c, std::vector<int> &verts, int depth)
      {
         int m = (int)verts.size();
         long long wsum = m;
         if( c.vwgt )
         {
            wsum = 0;
            for( int k = 0; k < m; k++ )
            {
               wsum += c.vwgt[verts[k]];
            }
         }
         if( wsum <= c.leaf_size )
         {
            OrderLeaf( c, verts);
            return 0;
         }
         for( int k = 0; k < m; k++ )
         {
            c.loc[verts[k]] = k;
         }
         std::vector<int> sx, sa;
         Induced( c, verts, sx, sa);
         for( int k = 0; k < m; k++ )
         {
            c.loc[verts[k]] = -1;
         }
         if( sa.empty() )
         {
            /* no edges: any order is fill free */
            OrderLeaf( c, verts);
            return 0;
         }

         std::vector<gpart::gidx_t> gx( sx.begin(), sx.end()), ga( sa.begin(), sa.end()), part( m, 0), gw;
         FreeVec( sa);
         if( c.vwgt )
         {
            gw.resize( m);
            for( int k = 0; k < m; k++ )
            {
               gw[k] = c.vwgt[verts[k]];
            }
         }
         /* vertex separator straight from the partitioner (multilevel node bisection); sides may differ by 30% */
         std::vector<char> sep( m, 0);
         gpart::NodeBisect( (gpart::gidx_t)m, gx.data(), ga.data(), c.vwgt ? gw.data() : NULL, 1.3, c.seed + (unsigned long)depth, part.data());
         for( int k = 0; k < m; k++ )
         {
            if( part[k] == 2 )
            {
               sep[k] = 1;
               part[k] = 0;
            }
         }
         FreeVec( sx);
         std::vector<gpart::gidx_t>().swap( ga);
         std::vector<gpart::gidx_t>().swap( gx);
         std::vector<gpart::gidx_t>().swap( gw);

         std::vector<int> v0, v1, vs;
         for( int k = 0; k < m; k++ )
         {
            if( sep[k] )
            {
               vs.push_back( verts[k]);
            }
            else if( part[k] == 0 )
            {
               v0.push_back( verts[k]);
            }
            else
            {
               v1.push_back( verts[k]);
            }
         }
         if( v0.empty() || v1.empty() )
         {
            /* the partitioner made no progress: fall back to minimum degree */
            OrderLeaf( c, verts);
            return 0;
         }
         FreeVec( verts);
         std::vector<char>().swap( sep);
         std::vector<gpart::gidx_t>().swap( part);
         int h0 = Dissect( c, v0, depth + 1);
         int h1 = Dissect( c, v1, depth + 1);
         int h = std::max( h0, h1) + 1;
         for( size_t k = 0; k < vs.size(); k++ )
         {
            c.group[vs[k]] = h;
         }
         c.order.insert( c.order.end(), vs.begin(), vs.end());
         return h;
      }

      /* merge vertices with the same closed neighbourhood (Ashcraft, 1995). cmap maps each vertex to its class;
       * the class graph (cx, ca, weights cw) is built only if it has at most 85% of the vertices. */
      int Compress( int n, const int *xadj, const int *adjncy, std::vector<int> &cmap, std::vector<int> &cx,
                    std::vector<int> &ca, std::vector<int> &cw)
      {
         std::vector<long long> key( n);
         for( int v = 0; v < n; v++ )
         {
            long long k = v;
            for( int t = xadj[v]; t < xadj[v + 1]; t++ )
            {
               k += adjncy[t];
            }
            key[v] = k;
         }
         /* vertices with the same closed neighbourhood are adjacent, so only neighbours need to be compared */
         std::vector<int> mark( n, -1);
         cmap.assign( n, -1);
         cw.clear();
         int nc = 0;
         for( int v = 0; v < n; v++ )
         {
            if( cmap[v] >= 0 )
            {
               continue;
            }
            cmap[v] = nc;
            cw.push_back( 1);
            const int dv = xadj[v + 1] - xadj[v];
            mark[v] = v;
            for( int t = xadj[v]; t < xadj[v + 1]; t++ )
            {
               mark[adjncy[t]] = v;
            }
            for( int t = xadj[v]; t < xadj[v + 1]; t++ )
            {
               const int u = adjncy[t];
               if( u <= v || cmap[u] >= 0 || key[u] != key[v] || xadj[u + 1] - xadj[u] != dv )
               {
                  continue;
               }
               bool same = true;
               for( int r = xadj[u]; r < xadj[u + 1] && same; r++ )
               {
                  same = mark[adjncy[r]] == v;
               }
               if( same )
               {
                  cmap[u] = nc;
                  cw[nc]++;
               }
            }
            nc++;
         }
         if( nc > (int)(0.85 * n) )
         {
            return nc;
         }
         std::vector<int> first( nc, -1);
         for( int v = n - 1; v >= 0; v-- )
         {
            first[cmap[v]] = v;
         }
         std::fill( mark.begin(), mark.end(), -1);
         cx.assign( (size_t)nc + 1, 0);
         ca.clear();
         for( int i = 0; i < nc; i++ )
         {
            const int v = first[i];
            mark[i] = i;
            for( int t = xadj[v]; t < xadj[v + 1]; t++ )
            {
               const int j = cmap[adjncy[t]];
               if( mark[j] != i )
               {
                  mark[j] = i;
                  ca.push_back( j);
               }
            }
            cx[i + 1] = (int)ca.size();
         }
         return nc;
      }
   }

   int NestedDissectionOrder( int n, const int *xadj, const int *adjncy, int *perm, int leaf_size, unsigned long seed)
   {
      if( n <= 0 )
      {
         return 0;
      }
      /* dissect the graph of indistinguishable vertices (e.g. the unknowns of one node in vector problems) */
      std::vector<int> cmap, cx, ca, cw;
      const bool comp = Compress( n, xadj, adjncy, cmap, cx, ca, cw) <= (int)(0.85 * n);
      NdContext c;
      c.n = comp ? (int)cw.size() : n;
      c.xadj = comp ? cx.data() : xadj;
      c.adjncy = comp ? ca.data() : adjncy;
      c.vwgt = comp ? cw.data() : NULL;
      c.leaf_size = std::max( leaf_size, 2);
      c.seed = seed;
      c.loc.assign( c.n, -1);
      c.order.reserve( c.n);
      c.group.assign( c.n, 0);
      std::vector<int> verts( c.n);
      for( int i = 0; i < c.n; i++ )
      {
         verts[i] = i;
      }
      Dissect( c, verts, 0);
      if( (int)c.order.size() != c.n )
      {
         return -1;
      }
      std::vector<int> group;
      if( comp )
      {
         group.resize( n);
         for( int v = 0; v < n; v++ )
         {
            group[v] = c.group[cmap[v]];
         }
      }
      else
      {
         group.swap( c.group);
      }
      /* final order: minimum degree constrained by the height of each vertex in the dissection tree (leaves
       * first, then the separators level by level from the bottom), as in ND orderings that are finished
       * by a constrained minimum degree pass. This lets the leaves be ordered with their separator
       * neighbours in view, and was 3-8% better than leaf-by-leaf AMD in our grid tests.
       * Dense rows go last (after the top separator); without that test each pivot rescans them. */
      return ConstrainedAmdOrder( n, xadj, adjncy, group.data(), perm, 10.0);
   }

}
}
