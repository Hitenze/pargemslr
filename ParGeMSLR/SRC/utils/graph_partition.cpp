/**
 * @file graph_partition.cpp
 * @brief Built-in multilevel graph partitioner for ParGeMSLR (sequential k-way / recursive bisection,
 *        parallel k-way, and top-level nested dissection). See graph_partition.hpp for the references.
 *        Written from the published algorithms; it contains no METIS or ParMETIS code.
 */

#include "graph_partition.hpp"

#include <tuple>
#include <vector>
#include <deque>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <climits>
#include <utility>
#include <functional>

namespace pargemslr
{
namespace gpart
{
namespace
{
   typedef gidx_t I;

   /* MPI datatype matching gidx_t */
   const MPI_Datatype kMpiIdx = MPI_LONG;

   /* ------------------------------------------------------------------ */
   /* small utilities                                                      */
   /* ------------------------------------------------------------------ */

   /** @brief splitmix64, deterministic and portable. */
   class Rng
   {
   public:
      explicit Rng(unsigned long long seed) : _s(seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL) {}
      unsigned long long Next()
      {
         unsigned long long z = (_s += 0x9E3779B97F4A7C15ULL);
         z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
         z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
         return z ^ (z >> 31);
      }
      I Uniform(I n) { return (I)(Next() % (unsigned long long)n); }
      void Shuffle(std::vector<I> &v) { Shuffle(v.data(), (I)v.size()); }
      void Shuffle(I *v, I n)
      {
         for (I i = n - 1; i > 0; i--)
         {
            I j = Uniform(i + 1);
            std::swap(v[i], v[j]);
         }
      }
   private:
      unsigned long long _s;
   };

   /**
    * @brief Largest part weight allowed for a part whose ideal weight is "ideal": floor(ub * ideal), but never
    *        below ceil(ideal) so that a feasible partition always exists.
    */
   inline I WeightLimit(double ub, double ideal)
   {
      const I lim = (I)std::floor(ub * ideal * (1.0 + 1.0e-12));
      const I low = (I)std::ceil(ideal * (1.0 - 1.0e-12));
      return std::max(lim, low);
   }

   /**
    * @brief Smallest part weight refinement aims to keep for a part whose ideal weight is "ideal": ideal / ub,
    *        rounded down, never above floor(ideal). Refinement does not move a vertex out of a part that would
    *        drop below it. Without it a part may shrink far below the average: k-way refinement only bounds the
    *        heaviest part, and a small part is mostly boundary (a solver that needs interior vertices in every
    *        part then has to give up on the partition).
    */
   inline I WeightFloor(double ub, double ideal)
   {
      const I lim = (I)std::floor(ideal / std::max(ub, 1.0) * (1.0 + 1.0e-12));
      const I high = (I)std::floor(ideal * (1.0 + 1.0e-12));
      return std::max((I)0, std::min(lim, high));
   }

   struct Graph
   {
      I n = 0;
      I tvwgt = 0;
      std::vector<I> xadj, adjncy, vwgt, adjwgt;
      void Finalize()
      {
         tvwgt = 0;
         for (I i = 0; i < n; i++) tvwgt += vwgt[i];
      }
      I MaxVwgt() const { return n > 0 ? *std::max_element(vwgt.begin(), vwgt.end()) : 0; }
   };

   /**
    * @brief Copy one adjacency row, dropping self loops and out-of-range neighbours and merging repeated
    *        neighbours (given weights are added, unit weights stay 1). Rows that are already clean (the usual case)
    *        are copied as is.
    * @return Number of entries written to oadj/owgt.
    */
   I CleanRow(I self, I lo, I hi, const I *adj, const I *wgt, I deg, I *oadj, I *owgt,
              std::vector<std::pair<I, I> > &tmp)
   {
      bool sorted = true;
      I cnt = 0;
      for (I j = 0; j < deg; j++)
      {
         const I v = adj[j];
         if (v == self || v < lo || v >= hi) { sorted = false; continue; }
         if (cnt > 0 && v <= oadj[cnt - 1]) sorted = false;
         oadj[cnt] = v;
         owgt[cnt] = wgt ? wgt[j] : 1;
         cnt++;
      }
      if (sorted) return cnt;
      /* unsorted rows may still be clean; only merge if a neighbour repeats */
      tmp.resize(cnt);
      for (I j = 0; j < cnt; j++) tmp[j] = std::make_pair(oadj[j], owgt[j]);
      std::sort(tmp.begin(), tmp.end());
      bool dup = false;
      for (I j = 1; j < cnt; j++) if (tmp[j].first == tmp[j - 1].first) { dup = true; break; }
      if (!dup) return cnt; /* keep the caller's order */
      I w = 0;
      for (I j = 0; j < cnt; j++)
      {
         /* a repeated neighbour is one edge; given edge weights add up, unit weights stay 1 */
         if (w > 0 && oadj[w - 1] == tmp[j].first) { if (wgt) owgt[w - 1] += tmp[j].second; }
         else { oadj[w] = tmp[j].first; owgt[w] = tmp[j].second; w++; }
      }
      return w;
   }

   /** @brief Build a local graph from METIS-style arrays (any base offset in xadj), cleaning each row. */
   Graph MakeGraph(I n, const I *xadj, const I *adjncy, const I *vwgt, const I *adjwgt)
   {
      Graph g;
      g.n = n;
      const I off = xadj[0];
      const I m = xadj[n] - off;
      g.xadj.resize(n + 1);
      g.adjncy.resize(m);
      g.adjwgt.resize(m);
      std::vector<std::pair<I, I> > tmp;
      I pos = 0;
      g.xadj[0] = 0;
      for (I i = 0; i < n; i++)
      {
         const I b = xadj[i] - off, deg = xadj[i + 1] - xadj[i];
         pos += CleanRow(i, 0, n, adjncy + off + b, adjwgt ? adjwgt + off + b : NULL, deg,
                         g.adjncy.data() + pos, g.adjwgt.data() + pos, tmp);
         g.xadj[i + 1] = pos;
      }
      g.adjncy.resize(pos);
      g.adjwgt.resize(pos);
      if (vwgt) g.vwgt.assign(vwgt, vwgt + n); else g.vwgt.assign(n, 1);
      g.Finalize();
      return g;
   }

   /** @brief Indexed binary max-heap keyed by gain. */
   class MaxHeap
   {
   public:
      /** @brief Make room for vertices 0..n-1. The heap must be empty (Clear keeps _pos at -1, so no O(n) reset). */
      void Init(I n)
      {
         Clear();
         if ((I)_pos.size() < n)
         {
            _pos.resize(n, -1);
            _key.resize(n);
         }
      }
      bool Empty() const { return _heap.empty(); }
      bool Contains(I v) const { return _pos[v] >= 0; }
      I Top() const { return _heap[0]; }
      I TopKey() const { return _key[_heap[0]]; }
      void Insert(I v, I k)
      {
         _key[v] = k;
         _pos[v] = (I)_heap.size();
         _heap.push_back(v);
         Up(_pos[v]);
      }
      void Update(I v, I k)
      {
         I old = _key[v];
         _key[v] = k;
         if (k > old) Up(_pos[v]); else if (k < old) Down(_pos[v]);
      }
      void Remove(I v)
      {
         I p = _pos[v];
         I last = _heap.back();
         _heap.pop_back();
         _pos[v] = -1;
         if (p < (I)_heap.size())
         {
            _heap[p] = last;
            _pos[last] = p;
            Up(p);
            Down(_pos[last]);
         }
      }
      void Clear()
      {
         for (size_t i = 0; i < _heap.size(); i++) _pos[_heap[i]] = -1;
         _heap.clear();
      }
   private:
      std::vector<I> _heap, _pos, _key;
      void Up(I i)
      {
         I v = _heap[i];
         while (i > 0)
         {
            I p = (i - 1) / 2;
            if (_key[_heap[p]] >= _key[v]) break;
            _heap[i] = _heap[p];
            _pos[_heap[i]] = i;
            i = p;
         }
         _heap[i] = v;
         _pos[v] = i;
      }
      void Down(I i)
      {
         I n = (I)_heap.size();
         I v = _heap[i];
         while (true)
         {
            I c = 2 * i + 1;
            if (c >= n) break;
            if (c + 1 < n && _key[_heap[c + 1]] > _key[_heap[c]]) c++;
            if (_key[_heap[c]] <= _key[v]) break;
            _heap[i] = _heap[c];
            _pos[_heap[i]] = i;
            i = c;
         }
         _heap[i] = v;
         _pos[v] = i;
      }
   };

   I EdgeCut(const Graph &g, const I *part)
   {
      I cut = 0;
      for (I u = 0; u < g.n; u++)
      {
         const I pu = part[u];
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            if (part[g.adjncy[e]] != pu) cut += g.adjwgt[e];
         }
      }
      return cut / 2;
   }

   /** @brief Induced subgraph of the vertices with where[v] == side; sub2orig maps to the parent graph. */
   void ExtractSubgraph(const Graph &g, const std::vector<I> &where, I side, Graph &sub, std::vector<I> &sub2orig,
                        std::vector<I> &work)
   {
      work.resize(g.n);
      sub2orig.clear();
      I m = 0;
      for (I u = 0; u < g.n; u++)
      {
         if (where[u] == side)
         {
            work[u] = (I)sub2orig.size();
            sub2orig.push_back(u);
            m += g.xadj[u + 1] - g.xadj[u];
         }
         else
         {
            work[u] = -1;
         }
      }
      sub.n = (I)sub2orig.size();
      sub.xadj.resize(sub.n + 1);
      sub.vwgt.resize(sub.n);
      sub.adjncy.resize(m);
      sub.adjwgt.resize(m);
      I ne = 0;
      sub.xadj[0] = 0;
      for (I i = 0; i < sub.n; i++)
      {
         I u = sub2orig[i];
         sub.vwgt[i] = g.vwgt[u];
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            I v = work[g.adjncy[e]];
            if (v >= 0)
            {
               sub.adjncy[ne] = v;
               sub.adjwgt[ne] = g.adjwgt[e];
               ne++;
            }
         }
         sub.xadj[i + 1] = ne;
      }
      sub.adjncy.resize(ne);
      sub.adjwgt.resize(ne);
      sub.Finalize();
   }

   /* ------------------------------------------------------------------ */
   /* coarsening: heavy-edge matching + contraction                        */
   /* ------------------------------------------------------------------ */

   /**
    * @brief   Randomized heavy-edge matching (Karypis-Kumar). Vertices left unmatched are then paired
    *          through a common neighbour, and isolated vertices with each other, when more than a quarter
    *          of the graph is unmatched (stars, many leaves, isolated vertices), so coarsening does not stall.
    *          On return match[u] is u's partner or u itself. If fullxadj is given (local view of a distributed
    *          graph), only vertices without any edge in fullxadj count as isolated.
    * @return  Number of coarse vertices.
    */
   I Match(const Graph &g, Rng &rng, I maxvwgt, std::vector<I> &match, std::vector<I> &perm, const I *fullxadj = NULL)
   {
      const I n = g.n;
      match.assign(n, -1);
      perm.resize(n);
      std::iota(perm.begin(), perm.end(), (I)0);
      rng.Shuffle(perm);
      I nunmatched = 0;
      I cn = 0;
      for (I t = 0; t < n; t++)
      {
         I u = perm[t];
         if (match[u] >= 0) continue;
         I best = -1, bw = -1, bv = 0;
         const I wu = g.vwgt[u];
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            I v = g.adjncy[e];
            if (match[v] >= 0 || v == u) continue;
            if (wu + g.vwgt[v] > maxvwgt) continue;
            I w = g.adjwgt[e];
            if (w > bw || (w == bw && g.vwgt[v] < bv))
            {
               best = v;
               bw = w;
               bv = g.vwgt[v];
            }
         }
         cn++;
         if (best < 0)
         {
            match[u] = u;
            nunmatched++;
         }
         else
         {
            match[u] = best;
            match[best] = u;
         }
      }
      if (4 * nunmatched <= n) return cn;

      /* two-hop pass: pair unmatched vertices that share a neighbour, then isolated vertices */
      for (I t = 0; t < n; t++)
      {
         I v = perm[t];
         I pending = -1;
         for (I e = g.xadj[v]; e < g.xadj[v + 1]; e++)
         {
            I u = g.adjncy[e];
            if (u == v || match[u] != u) continue;
            if (pending < 0)
            {
               pending = u;
            }
            else if (g.vwgt[pending] + g.vwgt[u] <= maxvwgt)
            {
               match[pending] = u;
               match[u] = pending;
               pending = -1;
               cn--;
            }
         }
      }
      I pending = -1;
      for (I t = 0; t < n; t++)
      {
         I u = perm[t];
         if (match[u] != u || g.xadj[u + 1] != g.xadj[u]) continue;
         if (fullxadj && fullxadj[u + 1] != fullxadj[u]) continue; /* only remote neighbours, not isolated */
         if (pending < 0)
         {
            pending = u;
         }
         else if (g.vwgt[pending] + g.vwgt[u] <= maxvwgt)
         {
            match[pending] = u;
            match[u] = pending;
            pending = -1;
            cn--;
         }
      }
      return cn;
   }

   /** @brief Contract matched pairs. cmap[u] is the coarse vertex of u. htab, badj and bwgt are workspace
    *         (the coarse edges are collected there and copied out, so the coarse graph is not over-allocated). */
   void Contract(const Graph &g, const std::vector<I> &match, I cn, std::vector<I> &cmap, Graph &cg,
                 std::vector<I> &htab, std::vector<I> &badj, std::vector<I> &bwgt)
   {
      const I n = g.n;
      cmap.resize(n);
      cg.n = cn;
      cg.xadj.resize(cn + 1);
      cg.vwgt.resize(cn);
      if (badj.size() < g.adjncy.size())
      {
         badj.resize(g.adjncy.size());
         bwgt.resize(g.adjncy.size());
      }
      I c = 0;
      for (I u = 0; u < n; u++)
      {
         if (match[u] >= u)
         {
            cmap[u] = c;
            cmap[match[u]] = c;
            c++;
         }
      }
      htab.assign(cn, -1);
      I ne = 0;
      c = 0;
      cg.xadj[0] = 0;
      for (I u = 0; u < n; u++)
      {
         const I v = match[u];
         if (v < u) continue;
         const I start = ne;
         const I verts[2] = {u, v};
         const int nv = (v == u) ? 1 : 2;
         I w = 0;
         for (int k = 0; k < nv; k++)
         {
            const I x = verts[k];
            w += g.vwgt[x];
            for (I e = g.xadj[x]; e < g.xadj[x + 1]; e++)
            {
               const I cc = cmap[g.adjncy[e]];
               if (cc == c) continue;
               const I h = htab[cc];
               if (h < 0)
               {
                  htab[cc] = ne;
                  badj[ne] = cc;
                  bwgt[ne] = g.adjwgt[e];
                  ne++;
               }
               else
               {
                  bwgt[h] += g.adjwgt[e];
               }
            }
         }
         for (I k = start; k < ne; k++) htab[badj[k]] = -1;
         cg.vwgt[c] = w;
         cg.xadj[++c] = ne;
      }
      cg.adjncy.assign(badj.begin(), badj.begin() + ne);
      cg.adjwgt.assign(bwgt.begin(), bwgt.begin() + ne);
      cg.tvwgt = g.tvwgt;
   }

   /**
    * @brief Multilevel hierarchy. gs[0] = &g, cmaps[l] maps gs[l] -> gs[l+1]. Coarse graphs live in store
    *        (a deque, so pointers stay valid).
    */
   struct Hierarchy
   {
      std::deque<Graph> store;
      std::vector<const Graph *> gs;
      std::vector<std::vector<I> > cmaps;
   };

   void Coarsen(const Graph &g, I coarsen_to, Rng &rng, Hierarchy &h, I wcoarsen_to = 0)
   {
      h.store.clear();
      h.gs.assign(1, &g);
      h.cmaps.clear();
      /* the weight limit of a coarse vertex may be based on a larger size than the one coarsening stops at */
      const I wto = std::max(coarsen_to, wcoarsen_to);
      const I maxvwgt = std::max((I)1, (I)(1.5 * (double)g.tvwgt / (double)std::max(wto, (I)1)));
      std::vector<I> match, perm, htab, badj, bwgt;
      while (h.gs.back()->n > coarsen_to)
      {
         const Graph &f = *h.gs.back();
         I cn = Match(f, rng, maxvwgt, match, perm);
         if (cn == f.n) break;
         h.store.push_back(Graph());
         h.cmaps.push_back(std::vector<I>());
         Contract(f, match, cn, h.cmaps.back(), h.store.back(), htab, badj, bwgt);
         h.gs.push_back(&h.store.back());
         if ((double)cn > 0.95 * (double)f.n) break; /* coarsening stalled */
      }
   }

   /* ------------------------------------------------------------------ */
   /* 2-way: greedy graph growing + Fiduccia-Mattheyses refinement         */
   /* ------------------------------------------------------------------ */

   struct BisState
   {
      I over; /* total weight above the limits */
      I cut;
      bool Better(const BisState &o) const
      {
         if (over != o.over) return over < o.over;
         return cut < o.cut;
      }
   };

   inline BisState MakeState(const I pw[2], const I maxw[2], I cut)
   {
      BisState s;
      s.over = std::max((I)0, pw[0] - maxw[0]) + std::max((I)0, pw[1] - maxw[1]);
      s.cut = cut;
      return s;
   }

   /** @brief Reusable buffers for FM refinement. */
   struct FMWork
   {
      std::vector<I> id, ed, moves;
      std::vector<char> locked;
      MaxHeap q[2];
   };

   /**
    * @brief Fiduccia-Mattheyses 2-way refinement with rollback to the best prefix of each pass.
    *        Moves are taken from the overweight side first; ties prefer the heavier side.
    */
   void FMRefine(const Graph &g, std::vector<I> &where, I pw[2], I &cut, const I maxw[2], int npasses, FMWork &wk)
   {
      const I n = g.n;
      if (n <= 1) return;
      std::vector<I> &id = wk.id, &ed = wk.ed, &moves = wk.moves;
      std::vector<char> &locked = wk.locked;
      MaxHeap *q = wk.q;
      id.assign(n, 0);
      ed.assign(n, 0);
      for (I u = 0; u < n; u++)
      {
         const I wu = where[u];
         I a = 0, b = 0;
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            if (where[g.adjncy[e]] == wu) a += g.adjwgt[e]; else b += g.adjwgt[e];
         }
         id[u] = a;
         ed[u] = b;
      }
      q[0].Init(n);
      q[1].Init(n);
      locked.assign(n, 0);
      moves.clear();
      const I limit = std::min(std::max((I)(0.01 * (double)n), (I)25), (I)150);
      std::vector<I> skipped;

      auto apply_move = [&](I u)
      {
         I from = where[u], to = 1 - from;
         cut -= (ed[u] - id[u]);
         pw[from] -= g.vwgt[u];
         pw[to] += g.vwgt[u];
         where[u] = to;
         std::swap(id[u], ed[u]);
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            I v = g.adjncy[e], w = g.adjwgt[e];
            if (where[v] == to) { id[v] += w; ed[v] -= w; }
            else { id[v] -= w; ed[v] += w; }
         }
      };

      for (int pass = 0; pass < npasses; pass++)
      {
         q[0].Clear();
         q[1].Clear();
         for (I u = 0; u < n; u++)
         {
            if (ed[u] > 0) q[where[u]].Insert(u, ed[u] - id[u]);
         }
         for (int s = 0; s < 2; s++)
         {
            /* an overweight side without boundary vertices (disconnected graph): allow any vertex */
            if (q[s].Empty() && pw[s] > maxw[s])
            {
               for (I u = 0; u < n; u++) if (where[u] == s) q[s].Insert(u, ed[u] - id[u]);
            }
         }
         BisState best = MakeState(pw, maxw, cut);
         size_t bestidx = 0;
         I nobetter = 0;
         moves.clear();

         while (true)
         {
            int from = -1;
            I ow0 = pw[0] - maxw[0], ow1 = pw[1] - maxw[1];
            if (ow0 > 0 && ow0 >= ow1) from = 0;
            else if (ow1 > 0) from = 1;
            else
            {
               /* prefer a move that keeps both sides within their limits; when neither top fits (typically a
                * heavy vertex), make the better one anyway: the next moves then come from the side it overloads,
                * and the rollback keeps only a prefix that is balanced again (Fiduccia-Mattheyses) */
               for (int pass2 = 0; pass2 < 2 && from < 0; pass2++)
               {
                  I bestgain = 0;
                  for (int s = 0; s < 2; s++)
                  {
                     if (q[s].Empty()) continue;
                     I u = q[s].Top();
                     if (pass2 == 0 && pw[1 - s] + g.vwgt[u] > maxw[1 - s]) continue;
                     I gain = q[s].TopKey();
                     if (from < 0 || gain > bestgain ||
                         (gain == bestgain && (__int128)pw[s] * maxw[1 - s] > (__int128)pw[1 - s] * maxw[s]))
                     {
                        from = s;
                        bestgain = gain;
                     }
                  }
               }
               if (from < 0) break;
            }
            if (q[from].Empty()) break;
            I u = q[from].Top();
            q[from].Remove(u);
            if (pw[from] > maxw[from])
            {
               /* balancing move: the best-gain vertex may be a heavy one that only moves the excess to the other
                * side (and back on the next move), so look a little further down the queue for a vertex that
                * actually lowers the total excess, as METIS's balancing step does */
               const I over_now = std::max((I)0, pw[from] - maxw[from]) + std::max((I)0, pw[1 - from] - maxw[1 - from]);
               auto over_after = [&](I v)
               {
                  return std::max((I)0, pw[from] - g.vwgt[v] - maxw[from]) + std::max((I)0, pw[1 - from] + g.vwgt[v] - maxw[1 - from]);
               };
               if (over_after(u) >= over_now)
               {
                  skipped.clear();
                  skipped.push_back(u);
                  I pick = -1;
                  for (int look = 0; look < 64 && !q[from].Empty(); look++)
                  {
                     I v = q[from].Top();
                     q[from].Remove(v);
                     if (over_after(v) < over_now) { pick = v; break; }
                     skipped.push_back(v);
                  }
                  if (pick >= 0)
                  {
                     u = pick;
                     for (size_t i = 0; i < skipped.size(); i++) q[from].Insert(skipped[i], ed[skipped[i]] - id[skipped[i]]);
                  }
                  else
                  {
                     for (size_t i = 1; i < skipped.size(); i++) q[from].Insert(skipped[i], ed[skipped[i]] - id[skipped[i]]);
                  }
               }
            }
            locked[u] = 1;
            apply_move(u);
            moves.push_back(u);
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               I v = g.adjncy[e];
               if (locked[v]) continue;
               I s = where[v];
               if (q[s].Contains(v))
               {
                  if (ed[v] > 0) q[s].Update(v, ed[v] - id[v]); else q[s].Remove(v);
               }
               else if (ed[v] > 0)
               {
                  q[s].Insert(v, ed[v] - id[v]);
               }
            }
            BisState now = MakeState(pw, maxw, cut);
            if (now.Better(best))
            {
               best = now;
               bestidx = moves.size();
               nobetter = 0;
            }
            else if (++nobetter > limit)
            {
               break;
            }
         }
         for (size_t i = moves.size(); i > bestidx; i--) apply_move(moves[i - 1]);
         for (size_t i = 0; i < moves.size(); i++) locked[moves[i]] = 0;
         if (bestidx == 0) break;
      }
      q[0].Clear();
      q[1].Clear();
   }

   /** @brief Greedy graph growing from random seeds, each trial refined by FM; keeps the best. */
   I GrowBisection(const Graph &g, const I maxw[2], I target0, Rng &rng, int ntrials, std::vector<I> &bestwhere,
                   FMWork &wk)
   {
      const I n = g.n;
      std::vector<I> where(n), d0(n), degw(n, 0), perm(n);
      for (I u = 0; u < n; u++)
      {
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) degw[u] += g.adjwgt[e];
      }
      std::iota(perm.begin(), perm.end(), (I)0);
      MaxHeap q;
      q.Init(n);
      BisState best;
      best.over = -1;
      best.cut = 0;
      for (int t = 0; t < ntrials; t++)
      {
         std::fill(where.begin(), where.end(), (I)1);
         std::fill(d0.begin(), d0.end(), (I)0);
         rng.Shuffle(perm);
         size_t next = 0;
         I pw[2] = {0, g.tvwgt};
         q.Clear();
         /* even trials grow in breadth-first order (as METIS), odd trials greedily by gain; the gain-driven
          * growth alone tends to produce the same few regions and can leave FM in one local minimum */
         const bool bfs = (t % 2 == 0);
         I bfsctr = 0;
         auto key = [&](I v) { return bfs ? -(bfsctr++) : 2 * d0[v] - degw[v]; };
         while (pw[0] < target0)
         {
            if (q.Empty())
            {
               /* start a new region (disconnected graph or exhausted front) */
               while (next < perm.size() && where[perm[next]] != 1) next++;
               if (next >= perm.size()) break;
               q.Insert(perm[next], key(perm[next]));
               next++;
            }
            I u = q.Top();
            q.Remove(u);
            if (pw[0] > 0 && pw[0] + g.vwgt[u] > maxw[0]) continue;
            where[u] = 0;
            pw[0] += g.vwgt[u];
            pw[1] -= g.vwgt[u];
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               I v = g.adjncy[e];
               if (where[v] != 1) continue;
               d0[v] += g.adjwgt[e];
               if (q.Contains(v)) { if (!bfs) q.Update(v, key(v)); } else q.Insert(v, key(v));
            }
         }
         I cut = EdgeCut(g, where.data());
         FMRefine(g, where, pw, cut, maxw, 6, wk);
         BisState s = MakeState(pw, maxw, cut);
         if (best.over < 0 || s.Better(best))
         {
            best = s;
            bestwhere = where;
         }
      }
      return best.cut;
   }

   /**
    * @brief Multilevel bisection; part 0 should get the fraction f0 of the weight.
    * @return Edge cut.
    */
   I MLBisect(const Graph &g, double f0, double ub, Rng &rng, std::vector<I> &where, FMWork &wk)
   {
      where.assign(g.n, 0);
      if (g.n == 0) return 0;
      I target0 = (I)std::llround(f0 * (double)g.tvwgt);
      if (target0 <= 0) { std::fill(where.begin(), where.end(), (I)1); return 0; }
      if (target0 >= g.tvwgt) return 0;
      I maxw[2];
      maxw[0] = WeightLimit(ub, (double)target0);
      maxw[1] = WeightLimit(ub, (double)(g.tvwgt - target0));

      Hierarchy h;
      Coarsen(g, (I)120, rng, h);

      const I target[2] = {target0, g.tvwgt - target0};
      /* a level can only be balanced up to its heaviest vertex */
      /* a coarse level can only be balanced up to the granularity of its vertices (about two average vertex
       * weights); the input graph uses the real limits */
      auto level_maxw = [&](const Graph &lg, I lmaxw[2])
      {
         const I mv = (&lg == &g) ? 0 : std::min(lg.MaxVwgt(), (I)std::ceil(2.0 * (double)lg.tvwgt / (double)lg.n));
         for (int s = 0; s < 2; s++) lmaxw[s] = std::max(maxw[s], target[s] + mv);
      };
      std::vector<I> cw, fw;
      I cmaxw[2];
      level_maxw(*h.gs.back(), cmaxw);
      I cut = GrowBisection(*h.gs.back(), cmaxw, target0, rng, 8, cw, wk);

      for (int l = (int)h.gs.size() - 2; l >= 0; l--)
      {
         const Graph &f = *h.gs[l];
         const std::vector<I> &cmap = h.cmaps[l];
         fw.resize(f.n);
         I pw[2] = {0, 0};
         for (I u = 0; u < f.n; u++)
         {
            fw[u] = cw[cmap[u]];
            pw[fw[u]] += f.vwgt[u];
         }
         /* projection keeps the cut */
         I lmaxw[2];
         level_maxw(f, lmaxw);
         FMRefine(f, fw, pw, cut, lmaxw, 8, wk);
         cw.swap(fw);
      }
      where.swap(cw);
      return cut;
   }

   /**
    * @brief Make sure side s of a bisection has at least need[s] vertices (so that, when n >= k, no part of the
    *        recursive bisection ends up empty). Missing vertices are taken from the other side, best gain first.
    */
   void EnsureSideCounts(const Graph &g, std::vector<I> &where, const I need[2])
   {
      I cnt[2] = {0, 0};
      for (I u = 0; u < g.n; u++) cnt[where[u]]++;
      for (int s = 0; s < 2; s++)
      {
         const I d = need[s] - cnt[s];
         if (d <= 0 || cnt[1 - s] - d < need[1 - s]) continue;
         /* gain of moving u from side 1-s to side s */
         std::vector<std::pair<I, I> > cand;
         cand.reserve(cnt[1 - s]);
         for (I u = 0; u < g.n; u++)
         {
            if (where[u] == s) continue;
            I gain = 0;
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) gain += (where[g.adjncy[e]] == s) ? g.adjwgt[e] : -g.adjwgt[e];
            cand.push_back(std::make_pair(-gain, u));
         }
         std::partial_sort(cand.begin(), cand.begin() + d, cand.end());
         for (I i = 0; i < d; i++) where[cand[i].second] = s;
         cnt[s] += d;
         cnt[1 - s] -= d;
      }
   }

   /**
    * @brief Bisection that uses isolated vertices as filler. They cost nothing on either side, but FM only moves
    *        boundary vertices, so left inside the graph they cannot even out the sides and the balance has to be
    *        bought by cutting components. Here the rest of the graph is bisected with the slack the isolated
    *        vertices leave (each side may take up to its full limit), and they then fill the lighter side,
    *        heaviest first.
    */
   void BisectWithIsolated(const Graph &g, double f0, double ub, Rng &rng, std::vector<I> &where, FMWork &wk)
   {
      I niso = 0;
      for (I u = 0; u < g.n; u++) if (g.xadj[u + 1] == g.xadj[u]) niso++;
      if (niso == 0 || niso == g.n)
      {
         MLBisect(g, f0, ub, rng, where, wk);
         return;
      }
      std::vector<I> side(g.n), sub2orig, work, iso;
      iso.reserve(niso);
      for (I u = 0; u < g.n; u++)
      {
         side[u] = (g.xadj[u + 1] == g.xadj[u]) ? 1 : 0;
         if (side[u]) iso.push_back(u);
      }
      Graph core;
      ExtractSubgraph(g, side, 0, core, sub2orig, work);
      /* side s of the core may weigh up to ub * f_s * T, i.e. ub * T / core of its share of the core */
      const double ubc = std::max(ub, ub * (double)g.tvwgt / (double)core.tvwgt * (1.0 - 1.0e-12));
      std::vector<I> cw;
      MLBisect(core, f0, ubc, rng, cw, wk);
      where.assign(g.n, 0);
      I pw[2] = {0, 0};
      for (I i = 0; i < core.n; i++)
      {
         where[sub2orig[i]] = cw[i];
         pw[cw[i]] += core.vwgt[i];
      }
      const double target[2] = {f0 * (double)g.tvwgt, (1.0 - f0) * (double)g.tvwgt};
      std::stable_sort(iso.begin(), iso.end(), [&](I a, I b) { return g.vwgt[a] > g.vwgt[b]; });
      for (size_t i = 0; i < iso.size(); i++)
      {
         const I u = iso[i];
         /* the side further below its target, relative to the target */
         const int s = ((double)pw[0] / std::max(target[0], 1.0) <= (double)pw[1] / std::max(target[1], 1.0)) ? 0 : 1;
         where[u] = s;
         pw[s] += g.vwgt[u];
      }
      /* a heavy isolated vertex can still tip a side over its limit: let FM even it out with boundary vertices */
      const I t0 = (I)std::llround(f0 * (double)g.tvwgt);
      const I maxw[2] = {WeightLimit(ub, (double)t0), WeightLimit(ub, (double)(g.tvwgt - t0))};
      if (pw[0] > maxw[0] || pw[1] > maxw[1])
      {
         I cut = EdgeCut(g, where.data());
         FMRefine(g, where, pw, cut, maxw, 4, wk);
      }
   }

   /** @brief Recursive bisection of g into k parts numbered offset..offset+k-1. */
   void RecursiveBisect(const Graph &g, const std::vector<I> &orig, I k, I offset, double ub, Rng &rng, I *part,
                        FMWork &wk)
   {
      if (g.n == 0) return;
      if (k <= 1)
      {
         for (I i = 0; i < g.n; i++) part[orig[i]] = offset;
         return;
      }
      I k0 = k / 2, k1 = k - k0;
      std::vector<I> where;
      BisectWithIsolated(g, (double)k0 / (double)k, ub, rng, where, wk);
      if (g.n >= k)
      {
         const I need[2] = {k0, k1};
         EnsureSideCounts(g, where, need);
      }
      std::vector<I> work;
      for (int s = 0; s < 2; s++)
      {
         Graph sub;
         std::vector<I> sub2orig;
         ExtractSubgraph(g, where, s, sub, sub2orig, work);
         for (size_t i = 0; i < sub2orig.size(); i++) sub2orig[i] = orig[sub2orig[i]];
         RecursiveBisect(sub, sub2orig, s == 0 ? k0 : k1, s == 0 ? offset : offset + k0, ub, rng, part, wk);
      }
   }

   /** @brief Per-level imbalance factor so that log2(k) levels of bisection multiply up to ub. */
   double RBLevelUb(double ub, I k)
   {
      double levels = std::ceil(std::log2((double)std::max(k, (I)2)));
      return std::pow(ub, 1.0 / levels);
   }

   /* ------------------------------------------------------------------ */
   /* k-way greedy refinement (sequential)                                 */
   /* ------------------------------------------------------------------ */

   /**
    * @brief Connectivity of every vertex to the parts it touches, kept up to date as vertices move (the
    *        "external degree" bookkeeping of Karypis and Kumar's k-way refinement). For vertex u the parts other
    *        than its own and the weight of the edges to them are kept in the slots [xadj[u], xadj[u] + nnb[u])
    *        of nbp and nbc (u has at most deg(u) adjacent parts), and id[u] is the weight of its edges inside its
    *        own part. Choosing a move then costs O(adjacent parts) and a move costs O(deg * adjacent parts),
    *        instead of O(deg) and O(deg^2) when the adjacency is scanned again.
    */
   struct KwayConn
   {
      std::vector<I> nbp, nbc, nnb, id, conn, touched;

      /**
       * @brief Compute the connectivity from scratch. If interior is given, interior[u] != 0 promises that all
       *        neighbours of u are in u's part (e.g. u's coarse vertex was interior before the projection), and
       *        u is not scanned against part.
       */
      void Build(const Graph &g, I k, const std::vector<I> &part, const std::vector<char> *interior = NULL)
      {
         const I n = g.n;
         conn.assign(k, 0);
         nbp.resize(g.xadj[n]);
         nbc.resize(g.xadj[n]);
         nnb.resize(n);
         id.resize(n);
         for (I u = 0; u < n; u++)
         {
            const I a = part[u], base = g.xadj[u];
            I idv = 0, cnt = 0;
            if (interior && (*interior)[u])
            {
               for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) idv += std::max(g.adjwgt[e], (I)0);
               nnb[u] = 0;
               id[u] = idv;
               continue;
            }
            /* most vertices are interior: sum the internal edges first, collect the others only if needed */
            bool other = false;
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I w = g.adjwgt[e];
               if (part[g.adjncy[e]] == a) idv += std::max(w, (I)0);
               else if (w > 0) other = true;
            }
            nnb[u] = 0;
            id[u] = idv;
            if (!other) continue;
            touched.clear();
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I w = g.adjwgt[e];
               if (w <= 0) continue;
               const I p = part[g.adjncy[e]];
               if (p != a)
               {
                  if (conn[p] == 0) touched.push_back(p);
                  conn[p] += w;
               }
            }
            for (size_t i = 0; i < touched.size(); i++)
            {
               const I p = touched[i];
               nbp[base + cnt] = p;
               nbc[base + cnt] = conn[p];
               cnt++;
               conn[p] = 0;
            }
            nnb[u] = cnt;
            id[u] = idv;
         }
      }

      /** @brief Add w (may be negative) to the connectivity of v to part p; adds or drops the slot as needed. */
      void Add(const Graph &g, I v, I p, I w)
      {
         const I base = g.xadj[v];
         I &cnt = nnb[v];
         for (I i = 0; i < cnt; i++)
         {
            if (nbp[base + i] == p)
            {
               nbc[base + i] += w;
               if (nbc[base + i] <= 0)
               {
                  cnt--;
                  nbp[base + i] = nbp[base + cnt];
                  nbc[base + i] = nbc[base + cnt];
               }
               return;
            }
         }
         if (w > 0)
         {
            nbp[base + cnt] = p;
            nbc[base + cnt] = w;
            cnt++;
         }
      }

      /** @brief Weight of the edges from u to part p (p is not u's part). */
      I To(const Graph &g, I u, I p) const
      {
         const I base = g.xadj[u];
         for (I i = 0; i < nnb[u]; i++) if (nbp[base + i] == p) return nbc[base + i];
         return 0;
      }

      /** @brief Move u to part b: updates part[u] and the connectivity of u and its neighbours. */
      void Move(const Graph &g, std::vector<I> &part, I u, I b)
      {
         const I a = part[u];
         const I cb = To(g, u, b);
         if (cb > 0) Add(g, u, b, -cb);
         if (id[u] > 0) Add(g, u, a, id[u]);
         id[u] = cb;
         part[u] = b;
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            const I w = g.adjwgt[e];
            if (w <= 0) continue;
            const I v = g.adjncy[e], pv = part[v];
            if (pv == a) { id[v] -= w; Add(g, v, b, w); }
            else if (pv == b) { id[v] += w; Add(g, v, a, -w); }
            else { Add(g, v, a, -w); Add(g, v, b, w); }
         }
      }
   };

   /** @brief Reusable buffers for k-way refinement. */
   struct KwayWork
   {
      std::vector<I> bnd, next, pc;
      std::vector<char> inb;
   };

   /**
    * @brief Greedy k-way refinement (Karypis-Kumar). Only boundary vertices are visited; a vertex moves to the
    *        adjacent part with the largest gain that has room, or to any part with room when its own part is
    *        overweight. A final sweep moves vertices out of parts that are still overweight.
    *        kc must describe part on entry and describes it on return.
    */
   void KwayRefine(const Graph &g, I k, std::vector<I> &part, std::vector<I> &pw, I maxw, I minw, I &cut, Rng &rng,
                   int npasses, KwayConn &kc, KwayWork &wk)
   {
      const I n = g.n;
      std::vector<I> &bnd = wk.bnd, &next = wk.next;
      std::vector<char> &inb = wk.inb;
      std::vector<I> &pc = wk.pc; /* vertices per part: a part is never emptied */
      inb.assign(n, 0);
      pc.assign(k, 0);
      for (I u = 0; u < n; u++) pc[part[u]]++;
      bnd.clear();
      for (I u = 0; u < n; u++)
      {
         if (kc.nnb[u] > 0)
         {
            inb[u] = 1;
            bnd.push_back(u);
         }
      }

      /* returns the chosen part or -1, and the gain of the move */
      auto choose = [&](I u, bool anypart, I &gain) -> I
      {
         const I a = part[u], vw = g.vwgt[u], base = g.xadj[u];
         const bool over = pw[a] > maxw;
         if (pc[a] <= 1) return -1;
         if (!over && pw[a] - vw < minw) return -1; /* keep a light part from shrinking further */
         const I id = kc.id[u];
         I best = -1, bestgain = 0;
         for (I i = 0; i < kc.nnb[u]; i++)
         {
            const I p = kc.nbp[base + i];
            if (pw[p] + vw > maxw) continue;
            const I gain = kc.nbc[base + i] - id;
            if (best < 0 || gain > bestgain || (gain == bestgain && (pw[p] < pw[best] || (pw[p] == pw[best] && p < best))))
            {
               best = p;
               bestgain = gain;
            }
         }
         gain = bestgain;
         if (best >= 0)
         {
            if (bestgain > 0 || over || (bestgain == 0 && pw[best] + vw < pw[a])) return best;
            return -1;
         }
         if (over && anypart)
         {
            /* no adjacent part has room: the lightest part (it may still be adjacent) */
            I lp = (I)(std::min_element(pw.begin(), pw.end()) - pw.begin());
            gain = kc.To(g, u, lp) - id;
            /* the lightest part may overflow too, as long as it ends up less overweight than a is now; its light
             * vertices then leave in the next sweep (this breaks up parts made only of heavy vertices) */
            if (lp != a && pw[lp] + vw - maxw < pw[a] - maxw) return lp;
         }
         return -1;
      };

      auto do_move = [&](I u, I to)
      {
         const I a = part[u], vw = g.vwgt[u];
         kc.Move(g, part, u, to);
         pw[a] -= vw;
         pw[to] += vw;
         pc[a]--;
         pc[to]++;
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            const I v = g.adjncy[e];
            if (!inb[v])
            {
               inb[v] = 1;
               bnd.push_back(v);
            }
         }
         if (!inb[u])
         {
            inb[u] = 1;
            bnd.push_back(u);
         }
      };

      for (int pass = 0; pass < npasses; pass++)
      {
         /* drop vertices that are no longer on the boundary */
         next.clear();
         for (size_t i = 0; i < bnd.size(); i++)
         {
            const I u = bnd[i];
            if (kc.nnb[u] > 0) next.push_back(u); else inb[u] = 0;
         }
         bnd.swap(next);
         rng.Shuffle(bnd);
         const size_t nb = bnd.size();
         I nmoves = 0;
         for (size_t i = 0; i < nb; i++)
         {
            const I u = bnd[i];
            I gain;
            const I to = choose(u, false, gain);
            if (to >= 0)
            {
               do_move(u, to);
               cut -= gain;
               nmoves++;
            }
         }
         if (nmoves == 0) break;
      }

      /* balancing sweeps over overweight parts (also move interior / isolated vertices) */
      for (int sweep = 0; sweep < 4; sweep++)
      {
         bool anyover = false;
         for (I p = 0; p < k; p++) if (pw[p] > maxw) { anyover = true; break; }
         if (!anyover) break;
         for (I u = 0; u < n; u++)
         {
            if (pw[part[u]] <= maxw) continue;
            I gain;
            const I to = choose(u, true, gain);
            if (to >= 0)
            {
               do_move(u, to);
               cut -= gain;
            }
         }
      }
   }

   /** @brief Reusable buffers for k-way FM refinement. */
   struct KwayFMWork
   {
      std::vector<I> target, movedu, movedfrom, pc;
      std::vector<char> locked;
      MaxHeap q;
   };

   /**
    * @brief k-way Fiduccia-Mattheyses refinement: boundary vertices are moved in order of their best gain (to an
    *        adjacent part with room), each at most once per pass, negative gains included, and every pass is rolled
    *        back to its best prefix. This escapes the local minima of the greedy refinement.
    *        kc must describe part on entry and describes it on return.
    */
   void KwayFMRefine(const Graph &g, I k, std::vector<I> &part, std::vector<I> &pw, I maxw, I minw, I &cut,
                     int npasses, KwayConn &kc, KwayFMWork &wk)
   {
      const I n = g.n;
      wk.target.assign(n, -1);
      wk.locked.assign(n, 0);
      wk.q.Init(n);
      wk.pc.assign(k, 0);
      for (I u = 0; u < n; u++) wk.pc[part[u]]++;
      const I limit = std::min(std::max((I)(0.002 * (double)n), (I)50), (I)300);

      auto move = [&](I u, I b)
      {
         const I a = part[u], vw = g.vwgt[u];
         kc.Move(g, part, u, b);
         pw[a] -= vw;
         pw[b] += vw;
         wk.pc[a]--;
         wk.pc[b]++;
      };
      /* best feasible target of u and its gain; returns -1 when u is interior or nothing has room */
      auto best_target = [&](I u, I &gain) -> I
      {
         const I a = part[u], vw = g.vwgt[u], base = g.xadj[u];
         gain = 0;
         if (wk.pc[a] <= 1) return -1; /* never empty a part */
         if (pw[a] - vw < minw) return -1;  /* nor shrink a part below the floor */
         I best = -1, bc = 0;
         for (I i = 0; i < kc.nnb[u]; i++)
         {
            const I p = kc.nbp[base + i], c = kc.nbc[base + i];
            if (pw[p] + vw <= maxw && (best < 0 || c > bc || (c == bc && (pw[p] < pw[best] || (pw[p] == pw[best] && p < best)))))
            {
               best = p;
               bc = c;
            }
         }
         if (best >= 0) gain = bc - kc.id[u];
         return best;
      };
      auto requeue = [&](I u)
      {
         I gn;
         const I t = best_target(u, gn);
         wk.target[u] = t;
         if (t < 0)
         {
            if (wk.q.Contains(u)) wk.q.Remove(u);
         }
         else if (wk.q.Contains(u)) wk.q.Update(u, gn);
         else wk.q.Insert(u, gn);
      };

      for (int pass = 0; pass < npasses; pass++)
      {
         wk.q.Clear();
         for (I u = 0; u < n; u++)
         {
            if (kc.nnb[u] > 0) requeue(u);
         }
         wk.movedu.clear();
         wk.movedfrom.clear();
         I curcut = cut, bestcut = cut, nobetter = 0;
         size_t bestidx = 0;
         while (!wk.q.Empty())
         {
            const I u = wk.q.Top();
            const I gn = wk.q.TopKey();
            wk.q.Remove(u);
            const I to = wk.target[u];
            const I a = part[u], vw = g.vwgt[u];
            if (pw[to] + vw > maxw || wk.pc[a] <= 1 || pw[a] - vw < minw)
            {
               /* room or part size changed since u was queued */
               requeue(u);
               continue;
            }
            move(u, to);
            curcut -= gn;
            wk.locked[u] = 1;
            wk.movedu.push_back(u);
            wk.movedfrom.push_back(a);
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I v = g.adjncy[e];
               if (!wk.locked[v]) requeue(v);
            }
            if (curcut < bestcut)
            {
               bestcut = curcut;
               bestidx = wk.movedu.size();
               nobetter = 0;
            }
            else if (++nobetter > limit)
            {
               break;
            }
         }
         /* roll back to the best prefix */
         for (size_t i = wk.movedu.size(); i > bestidx; i--) move(wk.movedu[i - 1], wk.movedfrom[i - 1]);
         for (size_t i = 0; i < wk.movedu.size(); i++) wk.locked[wk.movedu[i]] = 0;
         cut = bestcut;
         if (bestidx == 0) break;
      }
      wk.q.Clear();
   }

   /** @brief Multilevel k-way: coarsen once, recursive bisection of the coarsest graph, greedy k-way refinement
    *         on every level on the way back. */
   I PartKwayConnected(const Graph &g, I k, double ub, Rng &rng, I *part)
   {
      if (g.n == 0) return 0;
      if (k <= 1)
      {
         std::fill(part, part + g.n, (I)0);
         return 0;
      }
      if (g.n <= k)
      {
         for (I i = 0; i < g.n; i++) part[i] = i;
         return EdgeCut(g, part);
      }
      FMWork fwk;
      KwayWork kwk;
      KwayConn kc;
      KwayFMWork fmk;
      const int nfm = 2; /* k-way FM passes per level */
      const int ngr = 2; /* greedy passes per level (balance first, then cheap gains) */

      Hierarchy h;
      /* the coarse-vertex weight limit is based on METIS's coarsening size max(n / (20 log2 k), 30 k), so it
       * stays below about 1/20 of a part and a heavy input vertex is not merged with its light neighbours into a
       * lump that no later level can split; coarsening still stops at the smaller size below */
      I lg2 = 0;
      for (I kk = k; kk > 1; kk >>= 1) lg2++;
      const I wcoarsen_to = std::max(std::max(g.n / ((I)20 * std::max(lg2, (I)1)), (I)30 * k), (I)200);
      const I coarsen_to = std::max((I)20 * k, (I)200);
      Coarsen(g, coarsen_to, rng, h, wcoarsen_to);

      const I maxw_fine = WeightLimit(ub, (double)g.tvwgt / (double)k);
      /* a coarse level can only be balanced up to the granularity of its vertices: allow about two average
       * vertex weights of slack (not the heaviest vertex, which may be a single heavy input vertex) */
      auto level_maxw = [&](const Graph &lg)
      {
         const I sl = std::min(lg.MaxVwgt(), (I)std::ceil(2.0 * (double)lg.tvwgt / (double)lg.n));
         return std::max(maxw_fine, (I)std::ceil((double)g.tvwgt / (double)k) + sl);
      };
      /* the floor mirrors the limit: the same slack below the average as above it on a coarse level */
      const double avg = (double)g.tvwgt / (double)k;
      const I minw_fine = WeightFloor(ub, avg);
      auto level_minw = [&](I maxw)
      {
         const I slack = std::max((I)0, maxw - (I)std::ceil(avg));
         return std::min(minw_fine, std::max((I)0, (I)std::floor(avg) - slack));
      };
      auto refine = [&](const Graph &lg, std::vector<I> &lp, std::vector<I> &pw, I maxw, I &cut,
                        const std::vector<char> *interior)
      {
         const I minw = level_minw(maxw);
         kc.Build(lg, k, lp, interior);
         KwayRefine(lg, k, lp, pw, maxw, minw, cut, rng, ngr, kc, kwk);
         if (nfm > 0) KwayFMRefine(lg, k, lp, pw, maxw, minw, cut, nfm, kc, fmk);
      };

      /* initial partition of the coarsest graph: best of a few recursive bisections */
      const Graph &cg = *h.gs.back();
      const double ublevel = RBLevelUb(ub, k);
      std::vector<I> orig(cg.n), cpart(cg.n), trial(cg.n), pw(k), bestpw(k);
      std::iota(orig.begin(), orig.end(), (I)0);
      const int ntrials = (h.gs.size() > 1) ? 4 : 1;
      I bestcut = -1, bestover = 0;
      const I cmaxw = (h.gs.size() > 1) ? level_maxw(cg) : maxw_fine;
      for (int t = 0; t < ntrials; t++)
      {
         RecursiveBisect(cg, orig, k, 0, ublevel, rng, trial.data(), fwk);
         std::fill(pw.begin(), pw.end(), (I)0);
         for (I u = 0; u < cg.n; u++) pw[trial[u]] += cg.vwgt[u];
         I cut = EdgeCut(cg, trial.data());
         refine(cg, trial, pw, cmaxw, cut, NULL);
         I over = 0;
         for (I p = 0; p < k; p++) over += std::max((I)0, pw[p] - cmaxw);
         if (bestcut < 0 || over < bestover || (over == bestover && cut < bestcut))
         {
            bestcut = cut;
            bestover = over;
            cpart.swap(trial);
            trial.resize(cg.n);
            bestpw = pw;
         }
      }

      /* uncoarsen: the projection keeps the cut and the part weights */
      I cut = bestcut;
      pw = bestpw;
      std::vector<I> fpart;
      std::vector<char> finterior;
      if (h.gs.size() > 1) kc.Build(cg, k, cpart); /* the best trial is not necessarily the last one refined */
      for (int l = (int)h.gs.size() - 2; l >= 0; l--)
      {
         const Graph &f = *h.gs[l];
         const std::vector<I> &cmap = h.cmaps[l];
         fpart.resize(f.n);
         finterior.resize(f.n);
         for (I u = 0; u < f.n; u++)
         {
            fpart[u] = cpart[cmap[u]];
            finterior[u] = (kc.nnb[cmap[u]] == 0); /* kc still describes the coarse level */
         }
         refine(f, fpart, pw, l == 0 ? maxw_fine : level_maxw(f), cut, &finterior);
         cpart.swap(fpart);
      }
      std::copy(cpart.begin(), cpart.end(), part);
      return cut;
   }

   /**
    * @brief Give every part at least one interior vertex (one whose neighbours all lie in its own part), where
    *        this is possible within the weight limit. pargemslr builds a separator from the cut and needs an
    *        interior vertex in every part; on small, densely coupled graphs (high-order 3D elements) a part can
    *        end up all boundary, and the solver then drops the whole level. For such a part the vertex with the
    *        fewest outside neighbours pulls those neighbours in, provided every donor part keeps a vertex and an
    *        interior vertex; if the part then exceeds maxw, boundary vertices not adjacent to the chosen vertex
    *        leave for adjacent parts with room (largest gain first). A failed attempt is rolled back.
    *        g must be symmetric without duplicate entries. Returns true when the partition changed.
    */
   bool EnsureInterior(const Graph &g, I k, I *part, I maxw)
   {
      const I n = g.n;
      if (k <= 1 || n <= k) return false;
      std::vector<I> pw(k, 0), pc(k, 0), nint(k, 0), outc(n, 0);
      for (I u = 0; u < n; u++)
      {
         pw[part[u]] += g.vwgt[u];
         pc[part[u]]++;
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) if (part[g.adjncy[e]] != part[u]) outc[u]++;
         if (outc[u] == 0) nint[part[u]]++;
      }
      bool anymissing = false;
      for (I p = 0; p < k; p++) if (pc[p] > 0 && nint[p] == 0) { anymissing = true; break; }
      if (!anymissing) return false;

      std::vector<std::pair<I, I> > log; /* (vertex, part it came from) */
      auto move = [&](I v, I to)
      {
         const I from = part[v];
         log.push_back(std::make_pair(v, from));
         if (outc[v] == 0) nint[from]--;
         for (I e = g.xadj[v]; e < g.xadj[v + 1]; e++)
         {
            const I w = g.adjncy[e];
            const I before = outc[w];
            if (part[w] == from) outc[w]++;
            else if (part[w] == to) outc[w]--;
            if (before == 0 && outc[w] > 0) nint[part[w]]--;
            else if (before > 0 && outc[w] == 0) nint[part[w]]++;
         }
         part[v] = to;
         outc[v] = 0;
         for (I e = g.xadj[v]; e < g.xadj[v + 1]; e++) if (part[g.adjncy[e]] != to) outc[v]++;
         if (outc[v] == 0) nint[to]++;
         pw[from] -= g.vwgt[v];
         pw[to] += g.vwgt[v];
         pc[from]--;
         pc[to]++;
      };
      auto rollback = [&](size_t mark)
      {
         while (log.size() > mark)
         {
            const std::pair<I, I> m = log.back();
            move(m.first, m.second);
            log.pop_back(); /* the undo move logged itself */
            log.pop_back();
         }
      };

      bool changed = false;
      std::vector<I> cand, conn(k, 0), touched;
      std::vector<char> nearu(n, 0);
      const int ntry = 16;
      for (I p = 0; p < k; p++)
      {
         if (pc[p] == 0 || nint[p] > 0) continue;
         cand.clear();
         for (I u = 0; u < n; u++) if (part[u] == p) cand.push_back(u);
         std::stable_sort(cand.begin(), cand.end(), [&](I a, I b) { return outc[a] < outc[b]; });
         for (int t = 0; t < ntry && t < (int)cand.size(); t++)
         {
            const I u = cand[t];
            if (part[u] != p) continue;
            const size_t mark = log.size();
            bool ok = true;
            /* pull the outside neighbours of u into p */
            for (I e = g.xadj[u]; e < g.xadj[u + 1] && ok; e++)
            {
               const I v = g.adjncy[e];
               const I q = part[v];
               if (q == p) continue;
               if (pc[q] <= 1) { ok = false; break; }
               const bool qhad = nint[q] > 0;
               move(v, p);
               if (qhad && nint[q] == 0) ok = false; /* the donor would lose its last interior vertex */
            }
            /* back within the weight limit: shed boundary vertices away from u */
            if (ok && pw[p] > maxw)
            {
               nearu[u] = 1;
               for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) nearu[g.adjncy[e]] = 1;
               while (pw[p] > maxw)
               {
                  I bw = -1, bq = -1, bgain = 0;
                  for (I w = 0; w < n; w++)
                  {
                     if (part[w] != p || nearu[w] || outc[w] == 0) continue;
                     I in = 0;
                     touched.clear();
                     for (I e = g.xadj[w]; e < g.xadj[w + 1]; e++)
                     {
                        const I q = part[g.adjncy[e]];
                        const I wt = g.adjwgt[e];
                        if (q == p) in += wt;
                        else
                        {
                           if (conn[q] == 0) touched.push_back(q);
                           conn[q] += wt;
                        }
                     }
                     for (size_t i = 0; i < touched.size(); i++)
                     {
                        const I q = touched[i];
                        if (pw[q] + g.vwgt[w] <= maxw && (bw < 0 || conn[q] - in > bgain))
                        {
                           bw = w;
                           bq = q;
                           bgain = conn[q] - in;
                        }
                        conn[q] = 0;
                     }
                  }
                  if (bw < 0) { ok = false; break; }
                  move(bw, bq);
               }
               nearu[u] = 0;
               for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++) nearu[g.adjncy[e]] = 0;
            }
            if (ok && nint[p] > 0)
            {
               changed = true;
               break;
            }
            rollback(mark);
         }
      }
      return changed;
   }

   /**
    * @brief Multilevel k-way partition. Isolated vertices cost nothing wherever they go, so they are taken out,
    *        the rest is partitioned with the slack they leave, and they are then used to fill the lightest parts
    *        (heaviest first). This keeps whole components together on graphs with many isolated vertices
    *        (e.g. Dirichlet rows of a matrix).
    */
   I PartKwayGraphCore(const Graph &g, I k, double ub, Rng &rng, I *part)
   {
      I niso = 0;
      for (I u = 0; u < g.n; u++) if (g.xadj[u + 1] == g.xadj[u]) niso++;
      if (niso == 0 || niso == g.n || k <= 1 || g.n <= k) return PartKwayConnected(g, k, ub, rng, part);

      const I maxw = WeightLimit(ub, (double)g.tvwgt / (double)k);
      std::vector<I> where(g.n), sub2orig, work, iso;
      iso.reserve(niso);
      for (I u = 0; u < g.n; u++)
      {
         where[u] = (g.xadj[u + 1] == g.xadj[u]) ? 1 : 0;
         if (where[u]) iso.push_back(u);
      }
      Graph core;
      ExtractSubgraph(g, where, 0, core, sub2orig, work);
      /* the core may use the full part limit; the isolated vertices even it out afterwards */
      const double ubc = std::max(1.0, (double)maxw * (double)k / (double)core.tvwgt * (1.0 - 1.0e-12));
      std::vector<I> cpart(core.n);
      const I cut = PartKwayConnected(core, k, ubc, rng, cpart.data());
      std::vector<I> pw(k, 0);
      for (I i = 0; i < core.n; i++)
      {
         part[sub2orig[i]] = cpart[i];
         pw[cpart[i]] += core.vwgt[i];
      }
      /* longest-processing-time fill: heaviest isolated vertex into the lightest part */
      std::stable_sort(iso.begin(), iso.end(), [&](I a, I b) { return g.vwgt[a] > g.vwgt[b]; });
      /* (weight, nonempty, part) min-heap: empty parts first even when vertex weights are zero */
      std::vector<char> nonempty(k, 0);
      for (I i = 0; i < core.n; i++) nonempty[cpart[i]] = 1;
      typedef std::tuple<I, int, I> HeapItem;
      std::vector<HeapItem> heap;
      heap.reserve(k);
      for (I p = 0; p < k; p++) heap.push_back(HeapItem(pw[p], nonempty[p], p));
      std::make_heap(heap.begin(), heap.end(), std::greater<HeapItem>());
      for (size_t i = 0; i < iso.size(); i++)
      {
         std::pop_heap(heap.begin(), heap.end(), std::greater<HeapItem>());
         std::get<0>(heap.back()) += g.vwgt[iso[i]];
         std::get<1>(heap.back()) = 1;
         part[iso[i]] = std::get<2>(heap.back());
         std::push_heap(heap.begin(), heap.end(), std::greater<HeapItem>());
      }
      /* a heavy isolated vertex can still push the lightest part over the limit (the core used the full limit):
       * let k-way refinement move boundary vertices out of such a part */
      bool over = false;
      for (size_t i = 0; i < heap.size(); i++) if (std::get<0>(heap[i]) > maxw) over = true;
      if (over)
      {
         std::vector<I> fp(part, part + g.n), fpw(k, 0);
         for (I u = 0; u < g.n; u++) fpw[fp[u]] += g.vwgt[u];
         I fcut = cut;
         KwayConn kc;
         KwayWork kwk;
         KwayFMWork fmk;
         const I minw = WeightFloor(ub, (double)g.tvwgt / (double)k);
         kc.Build(g, k, fp, NULL);
         KwayRefine(g, k, fp, fpw, maxw, minw, fcut, rng, 2, kc, kwk);
         KwayFMRefine(g, k, fp, fpw, maxw, minw, fcut, 2, kc, fmk);
         std::copy(fp.begin(), fp.end(), part);
         return fcut;
      }
      return cut;
   }

   /** @brief Multilevel k-way partition, then an interior vertex for every part where possible. */
   I PartKwayGraph(const Graph &g, I k, double ub, Rng &rng, I *part)
   {
      const I cut = PartKwayGraphCore(g, k, ub, rng, part);
      if (k > 1 && EnsureInterior(g, k, part, WeightLimit(ub, (double)g.tvwgt / (double)k))) return EdgeCut(g, part);
      return cut;
   }

   /* ------------------------------------------------------------------ */
   /* vertex separator from a bisection (min vertex cover, Koenig)         */
   /* ------------------------------------------------------------------ */

   /** @brief Turn an edge bisection into a vertex separator; on return where[v] == 2 marks the separator. */
   void EdgeToVertexSeparator(const Graph &g, std::vector<I> &where)
   {
      std::vector<I> bid(g.n, -1);
      std::vector<I> A, B;
      for (I u = 0; u < g.n; u++)
      {
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            if (where[g.adjncy[e]] != where[u])
            {
               if (where[u] == 0) { bid[u] = (I)A.size(); A.push_back(u); }
               else { bid[u] = (I)B.size(); B.push_back(u); }
               break;
            }
         }
      }
      I na = (I)A.size(), nb = (I)B.size();
      if (na == 0 || nb == 0) return;
      /* bipartite adjacency A -> B */
      std::vector<I> bx(na + 1, 0), badj;
      for (I i = 0; i < na; i++)
      {
         I u = A[i];
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            I v = g.adjncy[e];
            if (where[v] == 1 && bid[v] >= 0) badj.push_back(bid[v]); /* bid[v] < 0 only for non-symmetric input */
         }
         bx[i + 1] = (I)badj.size();
      }
      /* Hopcroft-Karp */
      std::vector<I> mateA(na, -1), mateB(nb, -1), dist(na), it(na), queue, stack;
      const I INF = na + nb + 5;
      while (true)
      {
         queue.clear();
         for (I a = 0; a < na; a++)
         {
            if (mateA[a] < 0) { dist[a] = 0; queue.push_back(a); } else dist[a] = INF;
         }
         bool found = false;
         for (size_t hd = 0; hd < queue.size(); hd++)
         {
            I a = queue[hd];
            for (I e = bx[a]; e < bx[a + 1]; e++)
            {
               I a2 = mateB[badj[e]];
               if (a2 < 0) found = true;
               else if (dist[a2] == INF) { dist[a2] = dist[a] + 1; queue.push_back(a2); }
            }
         }
         if (!found) break;
         for (I a = 0; a < na; a++) it[a] = bx[a];
         /* iterative DFS for augmenting paths along the BFS layers */
         for (I a0 = 0; a0 < na; a0++)
         {
            if (mateA[a0] >= 0 || dist[a0] != 0) continue;
            stack.assign(1, a0);
            while (!stack.empty())
            {
               I a = stack.back();
               if (it[a] == bx[a + 1])
               {
                  dist[a] = INF;
                  stack.pop_back();
                  if (!stack.empty()) it[stack.back()]++;
                  continue;
               }
               I b = badj[it[a]];
               I a2 = mateB[b];
               if (a2 < 0)
               {
                  for (size_t s = 0; s < stack.size(); s++)
                  {
                     I aa = stack[s];
                     I bb = badj[it[aa]];
                     mateA[aa] = bb;
                     mateB[bb] = aa;
                  }
                  break;
               }
               if (dist[a2] == dist[a] + 1) stack.push_back(a2);
               else it[a]++;
            }
         }
      }
      /* Koenig: Z = vertices reachable from unmatched A by alternating paths; cover = (A \ Z) + (B n Z) */
      std::vector<char> za(na, 0), zb(nb, 0);
      queue.clear();
      for (I a = 0; a < na; a++) if (mateA[a] < 0) { za[a] = 1; queue.push_back(a); }
      for (size_t hd = 0; hd < queue.size(); hd++)
      {
         I a = queue[hd];
         for (I e = bx[a]; e < bx[a + 1]; e++)
         {
            I b = badj[e];
            if (zb[b] || mateA[a] == b) continue;
            zb[b] = 1;
            I a2 = mateB[b];
            if (a2 >= 0 && !za[a2]) { za[a2] = 1; queue.push_back(a2); }
         }
      }
      for (I a = 0; a < na; a++) if (!za[a]) where[A[a]] = 2;
      for (I b = 0; b < nb; b++) if (zb[b]) where[B[b]] = 2;
   }

   /**
    * @brief Make the graph undirected: add the missing reverse edges (with the weight of the edge they mirror) and
    *        give an edge listed with two different weights the larger one. The k-way connectivity bookkeeping and
    *        vertex separators rely on this. Graphs that are already symmetric are left untouched.
    */
   inline unsigned long long MixEdge(I v, I w)
   {
      unsigned long long x = (unsigned long long)v * 0x9E3779B97F4A7C15ULL ^ ((unsigned long long)w + 0x632BE59BD9B4E019ULL);
      x ^= x >> 30;
      x *= 0xBF58476D1CE4E5B9ULL;
      x ^= x >> 27;
      x *= 0x94D049BB133111EBULL;
      x ^= x >> 31;
      return x;
   }

   void Symmetrize(Graph &g)
   {
      const I n = g.n, m = g.xadj[n];
      /* quick test: compare, for every vertex, a hash of the (neighbour, weight) pairs it lists with a hash of the
       * pairs that list it. Any difference means the graph is not symmetric; if all agree it is symmetric unless
       * two 64-bit sums collide, so most inputs (already symmetric) cost one pass over the edges. */
      {
         std::vector<unsigned long long> hin(n, 0ULL);
         std::vector<unsigned long long> hout(n, 0ULL);
         for (I u = 0; u < n; u++)
         {
            unsigned long long h = 0ULL;
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I v = g.adjncy[e], w = g.adjwgt[e];
               h += MixEdge(v, w);
               hin[v] += MixEdge(u, w);
            }
            hout[u] = h;
         }
         if (hin == hout) return;
      }
      /* transpose: for every u, the vertices v that list u, with the weight v gives the edge */
      std::vector<I> tx(n + 1, 0), tadj(m), twgt(m);
      for (I e = 0; e < m; e++) tx[g.adjncy[e] + 1]++;
      for (I i = 0; i < n; i++) tx[i + 1] += tx[i];
      {
         std::vector<I> pos(tx.begin(), tx.end() - 1);
         for (I u = 0; u < n; u++)
         {
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I v = g.adjncy[e];
               tadj[pos[v]] = u;
               twgt[pos[v]++] = g.adjwgt[e];
            }
         }
      }
      /* union of both directions; an edge listed with two different weights gets the larger one. Positions in
       * nadj only grow, so where[v] >= start tells that v is already in the row of u being built. */
      bool same = true;
      std::vector<I> where(n, -1), nx(n + 1, 0), nadj, nwgt;
      nadj.reserve(m);
      nwgt.reserve(m);
      for (I u = 0; u < n; u++)
      {
         const I start = (I)nadj.size();
         for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
         {
            where[g.adjncy[e]] = (I)nadj.size();
            nadj.push_back(g.adjncy[e]);
            nwgt.push_back(g.adjwgt[e]);
         }
         for (I e = tx[u]; e < tx[u + 1]; e++)
         {
            const I v = tadj[e], w = twgt[e];
            if (where[v] >= start)
            {
               I &x = nwgt[where[v]];
               if (x != w)
               {
                  same = false;
                  x = std::max(x, w);
               }
            }
            else
            {
               same = false;
               where[v] = (I)nadj.size();
               nadj.push_back(v);
               nwgt.push_back(w);
            }
         }
         nx[u + 1] = (I)nadj.size();
      }
      if (same) return;
      g.xadj.swap(nx);
      g.adjncy.swap(nadj);
      g.adjwgt.swap(nwgt);
   }

   /* ------------------------------------------------------------------ */
   /* vertex separator refinement (node FM) and multilevel node bisection  */
   /* ------------------------------------------------------------------ */

   struct SepWork
   {
      std::vector<I> e[2], moved, movedto, nsoff, newsep;
      std::vector<char> locked;
      MaxHeap q[2];
   };

   /** @brief Quality of a node bisection: overweight first, then separator weight, then side difference. */
   struct SepState
   {
      I over, sep, diff;
      bool Better(const SepState &o) const
      {
         if (over != o.over) return over < o.over;
         if (sep != o.sep) return sep < o.sep;
         return diff < o.diff;
      }
   };

   SepState MakeSepState(const I pw[2], I psep, const I maxw[2])
   {
      SepState s;
      s.over = std::max((I)0, pw[0] - maxw[0]) + std::max((I)0, pw[1] - maxw[1]);
      s.sep = psep;
      s.diff = pw[0] > pw[1] ? pw[0] - pw[1] : pw[1] - pw[0];
      return s;
   }

   /**
    * @brief Fiduccia-Mattheyses style refinement of a vertex separator (where[v] == 2) with rollback to the best
    *        prefix of each pass. Moving separator vertex v to side X pulls its neighbours on the other side into
    *        the separator; the gain is w(v) minus their weight. Follows the two-sided node refinement described by
    *        Ashcraft and Liu (1994) and Hendrickson and Rothberg (1998). With oneside, each pass moves vertices
    *        into one side only (the lighter one first, then the other), as in the one-sided refinement of METIS.
    * @return Separator weight.
    */
   I NodeFMRefine(const Graph &g, std::vector<I> &where, const I maxw[2], int npasses, SepWork &wk,
                  bool oneside = false)
   {
      const I n = g.n;
      I pw[2] = {0, 0}, psep = 0;
      for (I u = 0; u < n; u++)
      {
         if (where[u] == 2) psep += g.vwgt[u]; else pw[where[u]] += g.vwgt[u];
      }
      if (n == 0) return 0;
      for (int s = 0; s < 2; s++)
      {
         if ((I)wk.e[s].size() < n) wk.e[s].resize(n);
         wk.q[s].Init(n);
      }
      if ((I)wk.locked.size() < n) wk.locked.resize(n, 0);
      I *e0 = wk.e[0].data(), *e1 = wk.e[1].data();
      I *eside[2] = {e0, e1};
      const I limit = std::min(std::max(n / 100, (I)50), (I)400);

      for (int pass = 0; pass < npasses; pass++)
      {
         SepState start = MakeSepState(pw, psep, maxw);
         const int only = oneside ? ((pass % 2 == 0) == (pw[0] < pw[1]) ? 0 : 1) : -1;
         wk.moved.clear();
         wk.movedto.clear();
         wk.nsoff.clear();
         wk.newsep.clear();
         for (I u = 0; u < n; u++)
         {
            if (where[u] != 2) continue;
            I a = 0, b = 0;
            for (I e = g.xadj[u]; e < g.xadj[u + 1]; e++)
            {
               const I v = g.adjncy[e];
               if (where[v] == 0) a += g.vwgt[v]; else if (where[v] == 1) b += g.vwgt[v];
            }
            e0[u] = a;
            e1[u] = b;
            wk.q[0].Insert(u, g.vwgt[u] - b);
            wk.q[1].Insert(u, g.vwgt[u] - a);
         }
         SepState best = start;
         size_t bestlen = 0;
         I bad = 0;
         while (true)
         {
            /* pick the direction: feasible tops only, larger gain first, then the lighter side */
            int X = -1;
            I gX = 0;
            for (int s = 0; s < 2; s++)
            {
               if (s == 1 - only || wk.q[s].Empty()) continue;
               const I v = wk.q[s].Top();
               if (pw[s] + g.vwgt[v] > maxw[s] && pw[s] >= pw[1 - s]) continue;
               const I gs = wk.q[s].TopKey();
               if (X < 0 || gs > gX || (gs == gX && pw[s] < pw[X])) { X = s; gX = gs; }
            }
            if (X < 0) break;
            const int Y = 1 - X;
            const I v = wk.q[X].Top();
            wk.q[0].Remove(v);
            wk.q[1].Remove(v);
            wk.locked[v] = 1;
            where[v] = X;
            pw[X] += g.vwgt[v];
            psep -= g.vwgt[v];
            wk.moved.push_back(v);
            wk.movedto.push_back(X);
            wk.nsoff.push_back((I)wk.newsep.size());
            for (I e = g.xadj[v]; e < g.xadj[v + 1]; e++)
            {
               const I u = g.adjncy[e];
               if (where[u] == 2)
               {
                  eside[X][u] += g.vwgt[v];
                  if (wk.q[Y].Contains(u)) wk.q[Y].Update(u, g.vwgt[u] - eside[X][u]);
               }
               else if (where[u] == Y)
               {
                  where[u] = 2;
                  pw[Y] -= g.vwgt[u];
                  psep += g.vwgt[u];
                  wk.newsep.push_back(u);
                  I a = 0, b = 0;
                  for (I f = g.xadj[u]; f < g.xadj[u + 1]; f++)
                  {
                     const I z = g.adjncy[f];
                     const I wz = where[z];
                     if (wz == 0) a += g.vwgt[z];
                     else if (wz == 1) b += g.vwgt[z];
                     else if (z != u)
                     {
                        /* z lost a neighbour on side Y */
                        eside[Y][z] -= g.vwgt[u];
                        if (wk.q[X].Contains(z)) wk.q[X].Update(z, g.vwgt[z] - eside[Y][z]);
                     }
                  }
                  e0[u] = a;
                  e1[u] = b;
                  if (!wk.locked[u])
                  {
                     wk.q[0].Insert(u, g.vwgt[u] - b);
                     wk.q[1].Insert(u, g.vwgt[u] - a);
                  }
               }
            }
            SepState s = MakeSepState(pw, psep, maxw);
            if (s.Better(best))
            {
               best = s;
               bestlen = wk.moved.size();
               bad = 0;
            }
            else if (++bad > limit) break;
         }
         wk.q[0].Clear();
         wk.q[1].Clear();
         /* roll back to the best prefix */
         for (size_t m = wk.moved.size(); m > bestlen; m--)
         {
            const I v = wk.moved[m - 1];
            const int X = (int)wk.movedto[m - 1];
            const int Y = 1 - X;
            const I off = wk.nsoff[m - 1];
            const I end = (m < wk.moved.size()) ? wk.nsoff[m] : (I)wk.newsep.size();
            for (I i = end; i > off; i--)
            {
               const I u = wk.newsep[i - 1];
               where[u] = Y;
               pw[Y] += g.vwgt[u];
               psep -= g.vwgt[u];
            }
            where[v] = 2;
            pw[X] -= g.vwgt[v];
            psep += g.vwgt[v];
         }
         for (size_t m = 0; m < wk.moved.size(); m++) wk.locked[wk.moved[m]] = 0;
         /* a one-sided pass that fails may still be followed by one in the other direction */
         if (!best.Better(start) && (!oneside || pass % 2 == 1)) break;
      }
      return psep;
   }

   SepState EvalSep(const Graph &g, const std::vector<I> &where, const I maxw[2])
   {
      I pw[2] = {0, 0}, psep = 0;
      for (I u = 0; u < g.n; u++)
      {
         if (where[u] == 2) psep += g.vwgt[u]; else pw[where[u]] += g.vwgt[u];
      }
      return MakeSepState(pw, psep, maxw);
   }

   /** @brief Side limits on a coarse level: it can only be balanced up to the granularity of its vertices. */
   void LevelMaxw(const Graph &lg, const Graph &g, const I maxw[2], I target0, I lmaxw[2])
   {
      const I mv = (&lg == &g) ? 0 : std::min(lg.MaxVwgt(), (I)std::ceil(2.0 * (double)lg.tvwgt / (double)lg.n));
      for (int s = 0; s < 2; s++) lmaxw[s] = std::max(maxw[s], target0 + mv);
   }

   /** @brief Project a separator of h.gs.back() to h.gs[0], refining it on every level. */
   void ProjectSeparator(const Hierarchy &h, const I maxw[2], I target0, std::vector<I> &cw, SepWork &swk)
   {
      std::vector<I> fw;
      for (int l = (int)h.gs.size() - 2; l >= 0; l--)
      {
         const Graph &f = *h.gs[l];
         const std::vector<I> &cmap = h.cmaps[l];
         fw.resize(f.n);
         for (I u = 0; u < f.n; u++) fw[u] = cw[cmap[u]];
         I lmaxw[2];
         LevelMaxw(f, *h.gs[0], maxw, target0, lmaxw);
         NodeFMRefine(f, fw, lmaxw, 8, swk);
         NodeFMRefine(f, fw, lmaxw, 4, swk, true);
         cw.swap(fw);
      }
   }

   /**
    * @brief Multilevel vertex separator: coarsen, take the best of several edge bisections of the coarsest graph
    *        turned into vertex separators (Koenig) and refined, then project the separator back level by level and
    *        refine it with node FM on every level (Hendrickson and Rothberg, SIAM J. Sci. Comput. 20(2), 1998).
    */
   void MLNodeBisectOnce(const Graph &g, const I maxw[2], Rng &rng, std::vector<I> &cw, FMWork &fwk, SepWork &swk)
   {
      const I target0 = (I)std::llround(0.5 * (double)g.tvwgt);
      Hierarchy h;
      Coarsen(g, (I)120, rng, h);
      const Graph &cg = *h.gs.back();
      I cmaxw[2];
      LevelMaxw(cg, g, maxw, target0, cmaxw);
      std::vector<I> bestw;
      SepState best = {0, 0, 0};
      const int ntries = 6;
      for (int t = 0; t < ntries; t++)
      {
         GrowBisection(cg, cmaxw, target0, rng, 1, cw, fwk);
         EdgeToVertexSeparator(cg, cw);
         NodeFMRefine(cg, cw, cmaxw, 8, swk);
         SepState s = EvalSep(cg, cw, cmaxw);
         if (t == 0 || s.Better(best))
         {
            best = s;
            bestw = cw;
         }
      }
      cw.swap(bestw);
      ProjectSeparator(h, maxw, target0, cw, swk);
   }

   /**
    * @brief One hierarchy for both candidates: each coarse edge bisection is kept as the edge candidate and, turned
    *        into a vertex separator, as the node candidate. On return cw holds the node separator and fw the edge
    *        one, both on g.
    */
   void MLNodeBisectShared(const Graph &g, const I maxw[2], Rng &rng, std::vector<I> &cw, std::vector<I> &fw,
                           FMWork &fwk, SepWork &swk)
   {
      const I target0 = (I)std::llround(0.5 * (double)g.tvwgt);
      Hierarchy h;
      Coarsen(g, (I)120, rng, h);
      const Graph &cg = *h.gs.back();
      I cmaxw[2];
      LevelMaxw(cg, g, maxw, target0, cmaxw);
      std::vector<I> ew, tw, bestn, beste;
      SepState bests = {0, 0, 0};
      BisState bestb = {0, 0};
      I cut = 0;
      for (int t = 0; t < 6; t++)
      {
         I tcut = GrowBisection(cg, cmaxw, target0, rng, 1, ew, fwk);
         I pw[2] = {0, 0};
         for (I u = 0; u < cg.n; u++) pw[ew[u]] += cg.vwgt[u];
         BisState b = MakeState(pw, cmaxw, tcut);
         if (t == 0 || b.Better(bestb))
         {
            bestb = b;
            beste = ew;
            cut = tcut;
         }
         tw = ew;
         EdgeToVertexSeparator(cg, tw);
         NodeFMRefine(cg, tw, cmaxw, 8, swk);
         SepState st = EvalSep(cg, tw, cmaxw);
         if (t == 0 || st.Better(bests))
         {
            bests = st;
            bestn.swap(tw);
         }
      }
      cw.swap(bestn);
      ProjectSeparator(h, maxw, target0, cw, swk);

      for (int l = (int)h.gs.size() - 2; l >= 0; l--)
      {
         const Graph &f = *h.gs[l];
         const std::vector<I> &cmap = h.cmaps[l];
         fw.resize(f.n);
         I pw[2] = {0, 0};
         for (I u = 0; u < f.n; u++)
         {
            fw[u] = beste[cmap[u]];
            pw[fw[u]] += f.vwgt[u];
         }
         I lmaxw[2];
         LevelMaxw(f, g, maxw, target0, lmaxw);
         FMRefine(f, fw, pw, cut, lmaxw, 8, fwk);
         beste.swap(fw);
      }
      fw.swap(beste);
      EdgeToVertexSeparator(g, fw);
      NodeFMRefine(g, fw, maxw, 8, swk);
   }

   /**
    * @brief Multilevel vertex separator. With nruns > 1 (and a large graph), the graph is first coarsened to about
    *        n/30 vertices, nruns separators of that graph are computed and the best one is refined back, as in
    *        METIS's MlevelNodeBisectionL2. On return where[v] is 0 or 1 (the two sides) or 2 (separator).
    * @return Separator weight.
    */
   I MLNodeBisect(const Graph &g, double ub, Rng &rng, std::vector<I> &where, FMWork &fwk, SepWork &swk,
                  int nruns = 1)
   {
      where.assign(g.n, 0);
      if (g.n == 0) return 0;
      const double half = 0.5 * (double)g.tvwgt;
      const I target0 = (I)std::llround(half);
      I maxw[2];
      maxw[0] = maxw[1] = WeightLimit(ub, half);

      std::vector<I> cw, fw;
      if (nruns <= 1)
      {
         MLNodeBisectShared(g, maxw, rng, cw, fw, fwk, swk);
      }
      else if (g.n < 2000)
      {
         MLNodeBisectOnce(g, maxw, rng, cw, fwk, swk);
      }
      else
      {
         Hierarchy h;
         Coarsen(g, std::max((I)100, g.n / 30), rng, h);
         const Graph &mg = *h.gs.back();
         I mmaxw[2];
         LevelMaxw(mg, g, maxw, target0, mmaxw);
         SepState best = {0, 0, 0};
         for (int r = 0; r < nruns; r++)
         {
            MLNodeBisectOnce(mg, mmaxw, rng, fw, fwk, swk);
            SepState s = EvalSep(mg, fw, mmaxw);
            if (r == 0 || s.Better(best))
            {
               best = s;
               cw.swap(fw);
            }
         }
         ProjectSeparator(h, maxw, target0, cw, swk);
      }
      /* second candidate (MLNodeBisectShared makes its own): edge bisection of the input graph turned into a vertex
       * separator and refined; this is often better on graphs with hubs (web, power-law), where node moves alone
       * get stuck */
      if (nruns > 1)
      {
         MLBisect(g, 0.5, ub, rng, fw, fwk);
         EdgeToVertexSeparator(g, fw);
         NodeFMRefine(g, fw, maxw, 8, swk);
      }
      where.swap(EvalSep(g, fw, maxw).Better(EvalSep(g, cw, maxw)) ? fw : cw);
      I psep = 0;
      for (I u = 0; u < g.n; u++) if (where[u] == 2) psep += g.vwgt[u];
      return psep;
   }

   /** @brief Nested dissection down to depth L; labels follow the ParMETIS sizes order. */
   void NestedDissect(const Graph &g, const std::vector<I> &orig, int depth, int L, I pos, I np, Rng &rng, I *label,
                      FMWork &wk, SepWork &swk)
   {
      if (depth == L)
      {
         for (I i = 0; i < g.n; i++) label[orig[i]] = pos;
         return;
      }
      I sepid = np;
      for (int d = L - 1; d > depth; d--) sepid += ((I)1 << d);
      sepid += pos;
      std::vector<I> where;
      if (g.n > 0)
      {
         MLNodeBisect(g, 1.05, rng, where, wk, swk, 4);
      }
      for (I i = 0; i < g.n; i++) if (where[i] == 2) label[orig[i]] = sepid;
      std::vector<I> work;
      for (int s = 0; s < 2; s++)
      {
         Graph sub;
         std::vector<I> sub2orig;
         if (g.n > 0) ExtractSubgraph(g, where, s, sub, sub2orig, work);
         for (size_t i = 0; i < sub2orig.size(); i++) sub2orig[i] = orig[sub2orig[i]];
         NestedDissect(sub, sub2orig, depth + 1, L, 2 * pos + s, np, rng, label, wk, swk);
      }
   }

   /* ------------------------------------------------------------------ */
   /* large-count collectives                                              */
   /* ------------------------------------------------------------------ */

   bool FitsInt(const std::vector<I> &v)
   {
      for (size_t i = 0; i < v.size(); i++) if (v[i] > (I)INT_MAX) return false;
      return true;
   }

   /**
    * @brief Allgatherv (root < 0) or Gatherv (root >= 0) with 64-bit counts. Uses the MPI call when every count
    *        and displacement fits in an int, and a chunked broadcast / point-to-point fallback otherwise.
    */
   void GatherIdx(const I *send, I nsend, I *recv, const std::vector<I> &cnt, int root, MPI_Comm comm)
   {
      int np, me;
      MPI_Comm_size(comm, &np);
      MPI_Comm_rank(comm, &me);
      std::vector<I> dsp(np + 1, 0);
      for (int p = 0; p < np; p++) dsp[p + 1] = dsp[p] + cnt[p];
      if (FitsInt(dsp))
      {
         std::vector<int> c(np), d(np);
         for (int p = 0; p < np; p++) { c[p] = (int)cnt[p]; d[p] = (int)dsp[p]; }
         if (root < 0)
            MPI_Allgatherv(send, (int)nsend, kMpiIdx, recv, c.data(), d.data(), kMpiIdx, comm);
         else
            MPI_Gatherv(send, (int)nsend, kMpiIdx, recv, c.data(), d.data(), kMpiIdx, root, comm);
         return;
      }
      const I chunk = (I)1 << 30;
      for (int p = 0; p < np; p++)
      {
         for (I off = 0; off < cnt[p]; off += chunk)
         {
            int c = (int)std::min(chunk, cnt[p] - off);
            if (root < 0)
            {
               if (p == me) std::copy(send + off, send + off + c, recv + dsp[p] + off);
               MPI_Bcast(recv + dsp[p] + off, c, kMpiIdx, p, comm);
            }
            else if (p == root && me == root)
            {
               std::copy(send + off, send + off + c, recv + dsp[p] + off);
            }
            else if (me == p)
            {
               MPI_Send(send + off, c, kMpiIdx, root, 0, comm);
            }
            else if (me == root)
            {
               MPI_Recv(recv + dsp[p] + off, c, kMpiIdx, p, 0, comm, MPI_STATUS_IGNORE);
            }
         }
      }
   }

   /* ------------------------------------------------------------------ */
   /* distributed graph                                                    */
   /* ------------------------------------------------------------------ */

   struct DGraph
   {
      MPI_Comm comm;
      int np = 1, me = 0;
      std::vector<I> vtxdist;
      I nloc = 0;
      std::vector<I> xadj, adjncy, vwgt, adjwgt;
      /* halo */
      std::vector<I> ladj;    /* local index of each edge end: < nloc local, else nloc + ghost index */
      std::vector<I> ghosts;  /* sorted global ids of ghost vertices */
      std::vector<int> scnt, sdsp, rcnt, rdsp;
      std::vector<I> sidx;    /* local indices to send */
   };

   /** @brief Owner rank of global vertex v (empty ranks are skipped). */
   inline int Owner(const std::vector<I> &vtxdist, I v)
   {
      return (int)(std::upper_bound(vtxdist.begin(), vtxdist.end(), v) - vtxdist.begin()) - 1;
   }

   void BuildHalo(DGraph &d)
   {
      const I first = d.vtxdist[d.me];
      const I last = first + d.nloc;
      d.ghosts.clear();
      for (size_t e = 0; e < d.adjncy.size(); e++)
      {
         I v = d.adjncy[e];
         if (v < first || v >= last) d.ghosts.push_back(v);
      }
      std::sort(d.ghosts.begin(), d.ghosts.end());
      d.ghosts.erase(std::unique(d.ghosts.begin(), d.ghosts.end()), d.ghosts.end());
      d.ladj.resize(d.adjncy.size());
      for (size_t e = 0; e < d.adjncy.size(); e++)
      {
         I v = d.adjncy[e];
         if (v >= first && v < last) d.ladj[e] = v - first;
         else d.ladj[e] = d.nloc + (I)(std::lower_bound(d.ghosts.begin(), d.ghosts.end(), v) - d.ghosts.begin());
      }
      d.rcnt.assign(d.np, 0);
      d.scnt.assign(d.np, 0);
      d.rdsp.assign(d.np + 1, 0);
      d.sdsp.assign(d.np + 1, 0);
      /* ghosts are sorted, so their owners are non-decreasing */
      int p = 0;
      for (size_t i = 0; i < d.ghosts.size(); i++)
      {
         while (d.vtxdist[p + 1] <= d.ghosts[i]) p++;
         d.rcnt[p]++;
      }
      MPI_Alltoall(d.rcnt.data(), 1, MPI_INT, d.scnt.data(), 1, MPI_INT, d.comm);
      for (int q = 0; q < d.np; q++)
      {
         d.rdsp[q + 1] = d.rdsp[q] + d.rcnt[q];
         d.sdsp[q + 1] = d.sdsp[q] + d.scnt[q];
      }
      d.sidx.resize(d.sdsp[d.np]);
      MPI_Alltoallv(d.ghosts.data(), d.rcnt.data(), d.rdsp.data(), kMpiIdx, d.sidx.data(), d.scnt.data(), d.sdsp.data(),
                    kMpiIdx, d.comm);
      for (size_t i = 0; i < d.sidx.size(); i++) d.sidx[i] -= first;
   }

   /** @brief Fill ghostvals with the values of local[] on the owners of the ghosts. */
   void Exchange(const DGraph &d, const I *local, std::vector<I> &ghostvals, std::vector<I> &sbuf)
   {
      sbuf.resize(d.sidx.size());
      for (size_t i = 0; i < d.sidx.size(); i++) sbuf[i] = local[d.sidx[i]];
      ghostvals.resize(d.ghosts.size());
      MPI_Alltoallv(sbuf.data(), d.scnt.data(), d.sdsp.data(), kMpiIdx, ghostvals.data(), d.rcnt.data(), d.rdsp.data(),
                    kMpiIdx, d.comm);
   }

   void SetVtxdist(DGraph &d, I nloc)
   {
      d.nloc = nloc;
      d.vtxdist.assign(d.np + 1, 0);
      MPI_Allgather(&nloc, 1, kMpiIdx, d.vtxdist.data() + 1, 1, kMpiIdx, d.comm);
      for (int p = 0; p < d.np; p++) d.vtxdist[p + 1] += d.vtxdist[p];
   }

   /**
    * @brief One level of parallel coarsening; matching is restricted to local edges (with a two-hop pass for
    *        leftovers), so every coarse vertex stays on the rank that owns its fine vertices.
    *        cmap[u] = local index of the coarse vertex.
    */
   void ParCoarsenStep(const DGraph &f, Rng &rng, I maxvwgt, DGraph &c, std::vector<I> &cmap)
   {
      const I n = f.nloc;
      /* local graph view for the matching: edges to ghosts are dropped */
      Graph lg;
      lg.n = n;
      lg.xadj.resize(n + 1);
      lg.adjncy.resize(f.adjncy.size());
      lg.adjwgt.resize(f.adjncy.size());
      lg.vwgt = f.vwgt;
      I ne = 0;
      lg.xadj[0] = 0;
      for (I u = 0; u < n; u++)
      {
         for (I e = f.xadj[u]; e < f.xadj[u + 1]; e++)
         {
            if (f.ladj[e] < n)
            {
               lg.adjncy[ne] = f.ladj[e];
               lg.adjwgt[ne] = f.adjwgt[e];
               ne++;
            }
         }
         lg.xadj[u + 1] = ne;
      }
      std::vector<I> match, perm;
      const I cn = Match(lg, rng, maxvwgt, match, perm, f.xadj.data());
      lg = Graph();

      cmap.resize(n);
      std::vector<I> rep;
      rep.reserve(cn);
      for (I u = 0; u < n; u++)
      {
         if (match[u] >= u)
         {
            cmap[u] = (I)rep.size();
            cmap[match[u]] = (I)rep.size();
            rep.push_back(u);
         }
      }
      c.comm = f.comm;
      c.np = f.np;
      c.me = f.me;
      SetVtxdist(c, cn);
      const I cfirst = c.vtxdist[c.me];
      std::vector<I> cglob(n), cghost, sbuf;
      for (I u = 0; u < n; u++) cglob[u] = cfirst + cmap[u];
      Exchange(f, cglob.data(), cghost, sbuf);

      /* coarse adjacency: local coarse neighbours are merged through a dense table, remote ones through a
       * table indexed by ghost-coarse slot */
      std::vector<I> gslot(f.ghosts.size());
      std::vector<I> gc(cghost);
      std::sort(gc.begin(), gc.end());
      gc.erase(std::unique(gc.begin(), gc.end()), gc.end());
      for (size_t i = 0; i < cghost.size(); i++)
      {
         gslot[i] = cn + (I)(std::lower_bound(gc.begin(), gc.end(), cghost[i]) - gc.begin());
      }
      std::vector<I> htab(cn + gc.size(), -1), eslot(f.adjncy.size());
      c.xadj.resize(cn + 1);
      c.vwgt.resize(cn);
      c.adjncy.resize(f.adjncy.size());
      c.adjwgt.resize(f.adjncy.size());
      c.xadj[0] = 0;
      ne = 0;
      for (I ci = 0; ci < cn; ci++)
      {
         const I u = rep[ci], v = match[u];
         const I verts[2] = {u, v};
         const int nv = (u == v) ? 1 : 2;
         const I start = ne;
         I w = 0;
         for (int k = 0; k < nv; k++)
         {
            const I x = verts[k];
            w += f.vwgt[x];
            for (I e = f.xadj[x]; e < f.xadj[x + 1]; e++)
            {
               const I l = f.ladj[e];
               const I slot = (l < n) ? cmap[l] : gslot[l - n];
               if (slot == ci) continue;
               const I h = htab[slot];
               if (h < 0)
               {
                  htab[slot] = ne;
                  eslot[ne] = slot;
                  c.adjncy[ne] = (l < n) ? cfirst + cmap[l] : cghost[l - n];
                  c.adjwgt[ne] = f.adjwgt[e];
                  ne++;
               }
               else
               {
                  c.adjwgt[h] += f.adjwgt[e];
               }
            }
         }
         for (I k = start; k < ne; k++) htab[eslot[k]] = -1;
         c.vwgt[ci] = w;
         c.xadj[ci + 1] = ne;
      }
      c.adjncy.resize(ne);
      c.adjwgt.resize(ne);
      BuildHalo(c);
   }

   /** @brief Gather the whole distributed graph on every rank (root < 0) or on one rank. */
   void GatherGraph(const DGraph &d, Graph &g, int root)
   {
      const int np = d.np;
      const bool have = (root < 0 || root == d.me);
      std::vector<I> cnt(np), ecnt(np);
      for (int p = 0; p < np; p++) cnt[p] = d.vtxdist[p + 1] - d.vtxdist[p];
      const I N = d.vtxdist[np];
      std::vector<I> deg(d.nloc), gdeg(have ? N : 0);
      for (I i = 0; i < d.nloc; i++) deg[i] = d.xadj[i + 1] - d.xadj[i];
      /* edge counts per rank are needed everywhere for the edge gathers */
      I mloc = (I)d.adjncy.size();
      MPI_Allgather(&mloc, 1, kMpiIdx, ecnt.data(), 1, kMpiIdx, d.comm);
      GatherIdx(deg.data(), d.nloc, gdeg.data(), cnt, root, d.comm);
      g = Graph();
      if (have)
      {
         g.n = N;
         g.xadj.assign(N + 1, 0);
         for (I i = 0; i < N; i++) g.xadj[i + 1] = g.xadj[i] + gdeg[i];
         g.adjncy.resize(g.xadj[N]);
         g.adjwgt.resize(g.xadj[N]);
         g.vwgt.resize(N);
      }
      GatherIdx(d.adjncy.data(), mloc, g.adjncy.data(), ecnt, root, d.comm);
      GatherIdx(d.adjwgt.data(), mloc, g.adjwgt.data(), ecnt, root, d.comm);
      GatherIdx(d.vwgt.data(), d.nloc, g.vwgt.data(), cnt, root, d.comm);
      if (have) g.Finalize();
   }

   /** @brief Reusable buffers for parallel k-way refinement. */
   struct ParKwayWork
   {
      std::vector<I> gpart, oldg, sbuf, conn, touched, delta, used, room, lroom, lused, cand, next, lc, keeper;
      std::vector<char> incand;
      /* ghost -> local vertices adjacent to it (CSR) */
      std::vector<I> gx, gadj;
   };

   /**
    * @brief Parallel greedy k-way refinement. Moves alternate between "to higher part id" and "to lower part id"
    *        phases, and every rank may only fill 1/np of the free room of a part per phase, so concurrent moves
    *        cannot oscillate or break the balance. Only vertices that may be on the boundary are visited.
    */
   void ParKwayRefine(const DGraph &d, I k, std::vector<I> &part, std::vector<I> &pw, I maxw, I minw, Rng &rng,
                      int npasses, ParKwayWork &wk)
   {
      const I n = d.nloc;
      const I ng = (I)d.ghosts.size();
      wk.conn.assign(k, 0);
      wk.delta.resize(k);
      wk.used.resize(k);
      wk.room.resize(k);
      wk.lroom.resize(k);
      wk.lused.resize(k);
      wk.incand.assign(n, 0);
      wk.cand.clear();
      /* local vertices per part; each phase the lowest rank holding a part keeps one of its vertices there,
       * so no part is ever emptied */
      wk.lc.assign(k, 0);
      wk.keeper.resize(k);
      for (I u = 0; u < n; u++) wk.lc[part[u]]++;

      /* ghost -> local adjacency */
      wk.gx.assign(ng + 1, 0);
      for (I e = 0; e < d.xadj[n]; e++) if (d.ladj[e] >= n) wk.gx[d.ladj[e] - n + 1]++;
      for (I i = 0; i < ng; i++) wk.gx[i + 1] += wk.gx[i];
      wk.gadj.resize(wk.gx[ng]);
      {
         std::vector<I> pos(wk.gx.begin(), wk.gx.end() - 1);
         for (I u = 0; u < n; u++)
         {
            for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
            {
               if (d.ladj[e] >= n) wk.gadj[pos[d.ladj[e] - n]++] = u;
            }
         }
      }
      auto add_cand = [&](I u)
      {
         if (!wk.incand[u]) { wk.incand[u] = 1; wk.cand.push_back(u); }
      };

      Exchange(d, part.data(), wk.gpart, wk.sbuf);
      /* initial candidates: boundary vertices */
      for (I u = 0; u < n; u++)
      {
         const I a = part[u];
         for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
         {
            const I l = d.ladj[e];
            const I p = (l < n) ? part[l] : wk.gpart[l - n];
            if (p != a) { add_cand(u); break; }
         }
      }
      bool first = true;
      for (int pass = 0; pass < npasses; pass++)
      {
         I moved_pass = 0;
         for (int phase = 0; phase < 2; phase++)
         {
            if (!first)
            {
               wk.oldg.swap(wk.gpart);
               Exchange(d, part.data(), wk.gpart, wk.sbuf);
               for (I i = 0; i < ng; i++)
               {
                  if (wk.gpart[i] != wk.oldg[i])
                  {
                     for (I j = wk.gx[i]; j < wk.gx[i + 1]; j++) add_cand(wk.gadj[j]);
                  }
               }
            }
            first = false;
            for (I p = 0; p < k; p++)
            {
               wk.room[p] = std::max((I)0, maxw - pw[p]) / d.np;
               wk.lroom[p] = std::max((I)0, pw[p] - minw) / d.np; /* weight a rank may take out of p */
               wk.delta[p] = 0;
               wk.used[p] = 0;
               wk.lused[p] = 0;
               wk.keeper[p] = (wk.lc[p] > 0) ? d.me : d.np;
            }
            MPI_Allreduce(MPI_IN_PLACE, wk.keeper.data(), (int)k, kMpiIdx, MPI_MIN, d.comm);
            /* the candidates of this phase; vertices touched now are kept for the next phase */
            wk.next.swap(wk.cand);
            wk.cand.clear();
            for (size_t i = 0; i < wk.next.size(); i++) wk.incand[wk.next[i]] = 0;
            rng.Shuffle(wk.next);
            I nmoves = 0;
            for (size_t t = 0; t < wk.next.size(); t++)
            {
               const I u = wk.next[t];
               const I a = part[u], vw = d.vwgt[u];
               const bool over = pw[a] + wk.delta[a] > maxw;
               const bool canleave = wk.lc[a] > ((wk.keeper[a] == d.me) ? 1 : 0);
               wk.touched.clear();
               I id = 0;
               for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
               {
                  const I l = d.ladj[e];
                  const I p = (l < n) ? part[l] : wk.gpart[l - n];
                  if (p == a) id += d.adjwgt[e];
                  else
                  {
                     if (wk.conn[p] == 0) wk.touched.push_back(p);
                     wk.conn[p] += d.adjwgt[e];
                  }
               }
               if (wk.touched.empty()) continue; /* interior: drop from the candidates */
               add_cand(u);                       /* still boundary: keep it */
               I best = -1, bestgain = 0;
               for (size_t i = 0; i < wk.touched.size(); i++)
               {
                  const I p = wk.touched[i];
                  if ((phase == 0 && p < a) || (phase == 1 && p > a)) continue;
                  if (wk.used[p] + vw > wk.room[p]) continue;
                  const I gain = wk.conn[p] - id;
                  if (best < 0 || gain > bestgain ||
                      (gain == bestgain && pw[p] + wk.delta[p] < pw[best] + wk.delta[best]))
                  {
                     best = p;
                     bestgain = gain;
                  }
               }
               for (size_t i = 0; i < wk.touched.size(); i++) wk.conn[wk.touched[i]] = 0;
               if (best < 0 || !canleave) continue;
               if (!over && wk.lused[a] + vw > wk.lroom[a]) continue; /* keep a light part from shrinking */
               const bool domove = bestgain > 0 || over ||
                                   (bestgain == 0 && pw[best] + wk.delta[best] + vw < pw[a] + wk.delta[a]);
               if (!domove) continue;
               part[u] = best;
               wk.lc[a]--;
               wk.lc[best]++;
               wk.delta[a] -= vw;
               wk.delta[best] += vw;
               wk.used[best] += vw;
               wk.lused[a] += vw;
               nmoves++;
               for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
               {
                  if (d.ladj[e] < n) add_cand(d.ladj[e]);
               }
            }
            MPI_Allreduce(MPI_IN_PLACE, wk.delta.data(), (int)k, kMpiIdx, MPI_SUM, d.comm);
            for (I p = 0; p < k; p++) pw[p] += wk.delta[p];
            MPI_Allreduce(MPI_IN_PLACE, &nmoves, 1, kMpiIdx, MPI_SUM, d.comm);
            moved_pass += nmoves;
         }
         if (moved_pass == 0) break;
      }
   }

   /**
    * @brief Share of the edge weight that joins vertices on different ranks (collective). tot returns the global
    *        number of directed edge entries.
    */
   double CrossFraction(const DGraph &d, I &tot)
   {
      double v[3] = {0.0, 0.0, 0.0};
      for (I u = 0; u < d.nloc; u++)
      {
         for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
         {
            const double w = d.adjwgt.empty() ? 1.0 : (double)d.adjwgt[e];
            v[1] += w;
            if (d.ladj[e] >= d.nloc) v[0] += w;
         }
      }
      v[2] = (double)(d.xadj[d.nloc] - d.xadj[0]);
      MPI_Allreduce(MPI_IN_PLACE, v, 3, MPI_DOUBLE, MPI_SUM, d.comm);
      tot = (I)v[2];
      return v[1] > 0.0 ? v[0] / v[1] : 0.0;
   }

   I ParEdgeCut(const DGraph &d, const std::vector<I> &part)
   {
      std::vector<I> gpart, sbuf;
      Exchange(d, part.data(), gpart, sbuf);
      I cut = 0;
      for (I u = 0; u < d.nloc; u++)
      {
         for (I e = d.xadj[u]; e < d.xadj[u + 1]; e++)
         {
            I l = d.ladj[e];
            I p = (l < d.nloc) ? part[l] : gpart[l - d.nloc];
            if (p != part[u]) cut += d.adjwgt[e];
         }
      }
      MPI_Allreduce(MPI_IN_PLACE, &cut, 1, kMpiIdx, MPI_SUM, d.comm);
      return cut / 2;
   }

   void LoadDGraph(DGraph &d, const I *vtxdist, const I *xadj, const I *adjncy, const I *vwgt, const I *adjwgt,
                   MPI_Comm comm)
   {
      d.comm = comm;
      MPI_Comm_size(comm, &d.np);
      MPI_Comm_rank(comm, &d.me);
      d.vtxdist.assign(vtxdist, vtxdist + d.np + 1);
      const I nloc = vtxdist[d.me + 1] - vtxdist[d.me];
      d.nloc = nloc;
      const I off = xadj[0];
      const I m = xadj[nloc] - off;
      const I first = vtxdist[d.me], nglob = vtxdist[d.np];
      d.xadj.resize(nloc + 1);
      d.adjncy.resize(m);
      d.adjwgt.resize(m);
      std::vector<std::pair<I, I> > tmp;
      I pos = 0;
      d.xadj[0] = 0;
      for (I i = 0; i < nloc; i++)
      {
         const I b = xadj[i] - off, deg = xadj[i + 1] - xadj[i];
         pos += CleanRow(first + i, 0, nglob, adjncy + off + b, adjwgt ? adjwgt + off + b : NULL, deg,
                         d.adjncy.data() + pos, d.adjwgt.data() + pos, tmp);
         d.xadj[i + 1] = pos;
      }
      d.adjncy.resize(pos);
      d.adjwgt.resize(pos);
      if (vwgt) d.vwgt.assign(vwgt, vwgt + nloc); else d.vwgt.assign(nloc, 1);
   }

   const unsigned long kDefaultSeed = 15;

} /* anonymous namespace */

/* ---------------------------------------------------------------------- */
/* public interface                                                         */
/* ---------------------------------------------------------------------- */

gidx_t PartRecursive(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                     gidx_t nparts, double ubfactor, unsigned long seed, gidx_t *part)
{
   if (n <= 0) return 0;
   Graph g = MakeGraph(n, xadj, adjncy, vwgt, adjwgt);
   Symmetrize(g); /* partitioning is defined for undirected graphs */
   Rng rng(seed);
   FMWork wk;
   nparts = std::max((I)1, std::min(nparts, n));
   std::vector<I> orig(n);
   std::iota(orig.begin(), orig.end(), (I)0);
   RecursiveBisect(g, orig, nparts, 0, RBLevelUb(ubfactor, nparts), rng, part, wk);
   if (nparts > 1) EnsureInterior(g, nparts, part, WeightLimit(ubfactor, (double)g.tvwgt / (double)nparts));
   return EdgeCut(g, part);
}

gidx_t NodeBisect(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, double ubfactor,
                  unsigned long seed, gidx_t *part)
{
   if (n <= 0) return 0;
   Graph g = MakeGraph(n, xadj, adjncy, vwgt, NULL);
   Symmetrize(g); /* separators are only valid on a symmetric graph */
   Rng rng(seed);
   FMWork wk;
   SepWork swk;
   std::vector<I> where;
   I sep = MLNodeBisect(g, std::max(ubfactor, 1.0), rng, where, wk, swk);
   std::copy(where.begin(), where.end(), part);
   return sep;
}

gidx_t PartKway(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                gidx_t nparts, double ubfactor, unsigned long seed, gidx_t *part)
{
   if (n <= 0) return 0;
   Graph g = MakeGraph(n, xadj, adjncy, vwgt, adjwgt);
   Symmetrize(g); /* the k-way connectivity bookkeeping needs an undirected graph */
   Rng rng(seed);
   return PartKwayGraph(g, std::max((I)1, nparts), ubfactor, rng, part);
}

gidx_t ParPartKway(const gidx_t *vtxdist, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                   gidx_t nparts, double ubfactor, gidx_t *part, MPI_Comm comm)
{
   int np, me;
   MPI_Comm_size(comm, &np);
   MPI_Comm_rank(comm, &me);
   const I nloc = vtxdist[me + 1] - vtxdist[me];
   const I k = std::max((I)1, nparts);

   if (np == 1)
   {
      return PartKway(nloc, xadj, adjncy, vwgt, adjwgt, k, ubfactor, kDefaultSeed, part);
   }

   DGraph d0;
   LoadDGraph(d0, vtxdist, xadj, adjncy, vwgt, adjwgt, comm);
   BuildHalo(d0);

   I T = 0;
   for (I i = 0; i < nloc; i++) T += d0.vwgt[i];
   MPI_Allreduce(MPI_IN_PLACE, &T, 1, kMpiIdx, MPI_SUM, comm);

   /* coarsen in parallel until the graph is small enough to be partitioned on every rank */
   const I gather_to = std::max((I)5000, (I)50 * k);
   const I maxvwgt = std::max((I)1, (I)(1.5 * (double)T / (double)gather_to));
   Rng rng(kDefaultSeed + 7919UL * (unsigned long)me);
   std::deque<DGraph> store;
   std::vector<const DGraph *> ds(1, &d0);
   std::vector<std::vector<I> > cmaps;
   /* largest graph that is gathered early (below) */
   const I early_n = (I)1 << 20, early_m = (I)1 << 24;
   while (ds.back()->vtxdist[np] > gather_to)
   {
      const DGraph &f = *ds.back();
      /* matching pairs only vertices on the same rank. When most edges cross ranks (a vertex distribution with
       * little locality) the coarse vertices of different ranks interleave and the coarse graph can no longer be
       * cut cleanly, so stop here and partition the graph whole if it is small enough to be replicated */
      I fm = 0;
      const double cross = CrossFraction(f, fm);
      if (cross > 0.25 && f.vtxdist[np] <= early_n && fm <= early_m) break;
      store.push_back(DGraph());
      cmaps.push_back(std::vector<I>());
      ParCoarsenStep(f, rng, maxvwgt, store.back(), cmaps.back());
      I nf = f.vtxdist[np], nc = store.back().vtxdist[np];
      if (nc == nf)
      {
         store.pop_back();
         cmaps.pop_back();
         break;
      }
      ds.push_back(&store.back());
      if ((double)nc > 0.9 * (double)nf) break; /* local matching stalled */
   }

   /* replicated initial partition with a different seed on every rank, keep the best one */
   const DGraph &cd = *ds.back();
   Graph cg;
   GatherGraph(cd, cg, -1);
   Symmetrize(cg); /* the input may list an edge in one direction only or with two weights */
   std::vector<I> cpart(cg.n);
   Rng irng(kDefaultSeed + 104729UL * (unsigned long)(me + 1));
   I ccut = PartKwayGraph(cg, k, ubfactor, irng, cpart.data());
   I maxw = WeightLimit(ubfactor, (double)T / (double)k);
   const I minw = WeightFloor(ubfactor, (double)T / (double)k);
   std::vector<I> pw(k, 0);
   for (I u = 0; u < cg.n; u++) pw[cpart[u]] += cg.vwgt[u];
   I over = 0;
   for (I p = 0; p < k; p++) over += std::max((I)0, pw[p] - maxw);
   struct { double val; int rank; } mine, best;
   mine.val = (double)over * 1.0e12 + (double)ccut;
   mine.rank = me;
   MPI_Allreduce(&mine, &best, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
   /* broadcast in chunks that fit an int count */
   for (I off = 0; off < cg.n; off += ((I)1 << 30))
   {
      MPI_Bcast(cpart.data() + off, (int)std::min(cg.n - off, (I)1 << 30), kMpiIdx, best.rank, comm);
   }
   std::fill(pw.begin(), pw.end(), (I)0);
   for (I u = 0; u < cg.n; u++) pw[cpart[u]] += cg.vwgt[u];
   cg = Graph();

   /* local part of the coarsest graph, then project and refine level by level */
   std::vector<I> lpart(cpart.begin() + cd.vtxdist[me], cpart.begin() + cd.vtxdist[me + 1]);
   cpart = std::vector<I>();
   ParKwayWork wk;
   for (int l = (int)ds.size() - 2; l >= 0; l--)
   {
      const DGraph &f = *ds[l];
      std::vector<I> fpart(f.nloc);
      for (I u = 0; u < f.nloc; u++) fpart[u] = lpart[cmaps[l][u]];
      ParKwayRefine(f, k, fpart, pw, maxw, minw, rng, 4, wk);
      lpart.swap(fpart);
   }
   std::copy(lpart.begin(), lpart.end(), part);
   return ParEdgeCut(d0, lpart);
}

int ParNodeND(const gidx_t *vtxdist, const gidx_t *xadj, const gidx_t *adjncy, gidx_t *label, MPI_Comm comm)
{
   int np, me;
   MPI_Comm_size(comm, &np);
   MPI_Comm_rank(comm, &me);
   if (np & (np - 1)) return -1;
   int L = 0;
   while ((1 << L) < np) L++;

   DGraph d;
   LoadDGraph(d, vtxdist, xadj, adjncy, NULL, NULL, comm);

   /* dissect once on rank 0 and scatter the labels: no rank depends on another rank computing the
    * bit-identical result, and only rank 0 holds the whole graph */
   const int root = 0;
   Graph g;
   GatherGraph(d, g, root);
   d = DGraph();
   const I N = vtxdist[np];
   std::vector<I> lab;
   if (me == root)
   {
      lab.assign(N, 0);
      std::vector<I> orig(N);
      std::iota(orig.begin(), orig.end(), (I)0);
      Rng rng(kDefaultSeed);
      FMWork wk;
      SepWork swk;
      Symmetrize(g); /* separators are only valid on a symmetric graph */
      NestedDissect(g, orig, 0, L, 0, (I)np, rng, lab.data(), wk, swk);
   }
   g = Graph();
   std::vector<I> cnt(np), dsp(np + 1, 0);
   for (int p = 0; p < np; p++) { cnt[p] = vtxdist[p + 1] - vtxdist[p]; dsp[p + 1] = dsp[p] + cnt[p]; }
   if (FitsInt(dsp))
   {
      std::vector<int> c(np), ds(np);
      for (int p = 0; p < np; p++) { c[p] = (int)cnt[p]; ds[p] = (int)dsp[p]; }
      MPI_Scatterv(lab.data(), c.data(), ds.data(), kMpiIdx, label, c[me], kMpiIdx, root, comm);
   }
   else
   {
      const I chunk = (I)1 << 30;
      for (int p = 0; p < np; p++)
      {
         for (I off = 0; off < cnt[p]; off += chunk)
         {
            int c = (int)std::min(chunk, cnt[p] - off);
            if (p == root && me == root) std::copy(lab.begin() + dsp[p] + off, lab.begin() + dsp[p] + off + c, label + off);
            else if (me == root) MPI_Send(lab.data() + dsp[p] + off, c, kMpiIdx, p, 1, comm);
            else if (me == p) MPI_Recv(label + off, c, kMpiIdx, root, 1, comm, MPI_STATUS_IGNORE);
         }
      }
   }
   return 0;
}

} /* namespace gpart */
} /* namespace pargemslr */
