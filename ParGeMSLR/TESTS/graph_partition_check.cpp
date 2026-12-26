/* The built-in partitioner on graphs that are large enough for all its levels: the parts are balanced, the returned
 * edge cut is the true one and is close to that of a cut into boxes, and separators separate. */
#include "pargemslr.hpp"
#include "../SRC/utils/fill_ordering.hpp"
#include "../SRC/utils/graph_partition.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace pargemslr;

typedef gpart::gidx_t Index;

static int nfail = 0;

static void Check(bool ok, const char *what, long int a, long int b, long int c)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(all) return;
   nfail++;
   if(parallel_log::_grank == 0) printf("FAIL %s, %ld x %ld x %ld grid\n", what, a, b, c);
}

/* rows first to last-1 of the graph of a grid */
struct Grid
{
   Index              nx, ny, nz, n;
   std::vector<Index> xadj, adjncy;

   Grid(Index nx, Index ny, Index nz) : nx(nx), ny(ny), nz(nz), n(nx * ny * nz) {}

   void Setup(Index first, Index last)
   {
      xadj.assign(1, 0);
      adjncy.clear();
      for(Index u = first; u < last; u++)
      {
         const Index i = u % nx, j = u / nx % ny, k = u / (nx * ny);
         if(k > 0) adjncy.push_back(u - nx * ny);
         if(j > 0) adjncy.push_back(u - nx);
         if(i > 0) adjncy.push_back(u - 1);
         if(i < nx - 1) adjncy.push_back(u + 1);
         if(j < ny - 1) adjncy.push_back(u + nx);
         if(k < nz - 1) adjncy.push_back(u + nx * ny);
         xadj.push_back(adjncy.size());
      }
   }
};

/* part is the partition of the whole grid. boxes is the cut of equal boxes. */
static bool GoodPartition(Grid &grid, const std::vector<Index> &part, Index nparts, double ubfactor, Index cut, Index boxes)
{
   std::vector<Index> size(nparts, 0);
   for(Index p : part)
   {
      if(p < 0 || p >= nparts) return false;
      size[p]++;
   }
   const double largest = std::ceil(ubfactor * grid.n / nparts);
   if(*std::min_element(size.begin(), size.end()) == 0 || *std::max_element(size.begin(), size.end()) > largest) return false;

   grid.Setup(0, grid.n);
   Index true_cut = 0;
   for(Index u = 0; u < grid.n; u++)
   {
      for(Index e = grid.xadj[u]; e < grid.xadj[u + 1]; e++) true_cut += part[u] != part[grid.adjncy[e]];
   }
   return cut == true_cut / 2 && cut <= 1.5 * boxes;
}

static void CheckParallelPartition(Index nx, Index ny, Index nz, Index nparts, Index boxes)
{
   int np, me;
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &me);
   Grid grid(nx, ny, nz);
   std::vector<Index> vtxdist(np + 1);
   for(int p = 0; p <= np; p++) vtxdist[p] = grid.n * p / np;
   const int nloc = vtxdist[me + 1] - vtxdist[me];

   grid.Setup(vtxdist[me], vtxdist[me + 1]);
   std::vector<Index> part(nloc, -1), all(grid.n);
   const double ubfactor = 1.05;
   const Index cut = gpart::ParPartKway(vtxdist.data(), grid.xadj.data(), grid.adjncy.data(), NULL, NULL, nparts, ubfactor, part.data(), MPI_COMM_WORLD);
   std::vector<int> count(np), offset(np);
   for(int p = 0; p < np; p++)
   {
      offset[p] = vtxdist[p];
      count[p] = vtxdist[p + 1] - vtxdist[p];
   }
   MPI_Allgatherv(part.data(), nloc, MPI_LONG, all.data(), count.data(), offset.data(), MPI_LONG, MPI_COMM_WORLD);
   Check(GoodPartition(grid, all, nparts, ubfactor, cut, boxes), "ParPartKway", nx, ny, nz);

   /* leaf p < np, then the separators from the bottom to the top */
   grid.Setup(vtxdist[me], vtxdist[me + 1]);
   const int err = gpart::ParNodeND(vtxdist.data(), grid.xadj.data(), grid.adjncy.data(), part.data(), MPI_COMM_WORLD);
   if(np & (np - 1))
   {
      Check(err == -1, "ParNodeND must refuse the number of ranks", nx, ny, nz);
      return;
   }
   MPI_Allgatherv(part.data(), nloc, MPI_LONG, all.data(), count.data(), offset.data(), MPI_LONG, MPI_COMM_WORLD);
   std::vector<Index> size(2 * np - 1, 0);
   bool ok = err == 0;
   for(Index label : all)
   {
      ok = ok && label >= 0 && label < 2 * np - 1;
      if(ok) size[label]++;
   }
   grid.Setup(0, grid.n);
   for(Index u = 0; ok && u < grid.n; u++)
   {
      for(Index e = grid.xadj[u]; ok && e < grid.xadj[u + 1]; e++)
      {
         /* one of the two is the other one or a separator above it */
         Index low = std::min(all[u], all[grid.adjncy[e]]), high = std::max(all[u], all[grid.adjncy[e]]);
         while(low < high) low = np + low / 2;
         ok = low == high;
      }
   }
   for(int p = 0; ok && p < np; p++) ok = size[p] > grid.n / (2 * np);
   Check(ok, "ParNodeND", nx, ny, nz);
}

static void CheckSequential(Index nx, Index ny, Index nz, Index nparts, Index boxes, Index separator)
{
   Grid grid(nx, ny, nz);
   std::vector<Index> part(grid.n);
   grid.Setup(0, grid.n);
   Index cut = gpart::PartKway(grid.n, grid.xadj.data(), grid.adjncy.data(), NULL, NULL, nparts, 1.03, 15UL, part.data());
   Check(GoodPartition(grid, part, nparts, 1.03, cut, boxes), "PartKway", nx, ny, nz);
   std::fill(part.begin(), part.end(), 0);
   cut = gpart::PartRecursive(grid.n, grid.xadj.data(), grid.adjncy.data(), NULL, NULL, nparts, 1.03, 15UL, part.data());
   Check(GoodPartition(grid, part, nparts, 1.03, cut, boxes), "PartRecursive", nx, ny, nz);

   const Index weight = gpart::NodeBisect(grid.n, grid.xadj.data(), grid.adjncy.data(), NULL, 1.1, 15UL, part.data());
   Index size[3] = {0, 0, 0};
   bool ok = true;
   for(Index u = 0; u < grid.n; u++)
   {
      ok = ok && part[u] >= 0 && part[u] <= 2;
      if(ok) size[part[u]]++;
      for(Index e = grid.xadj[u]; ok && e < grid.xadj[u + 1]; e++) ok = part[u] == 2 || part[grid.adjncy[e]] == 2 || part[u] == part[grid.adjncy[e]];
   }
   ok = ok && size[2] == weight && weight <= 1.5 * separator && std::max(size[0], size[1]) <= std::ceil(1.1 * grid.n / 2);
   Check(ok, "NodeBisect", nx, ny, nz);

   const std::vector<int> xadj(grid.xadj.begin(), grid.xadj.end()), adjncy(grid.adjncy.begin(), grid.adjncy.end());
   std::vector<int> perm(grid.n, -1);
   int err = ford::NestedDissectionOrder(grid.n, xadj.data(), adjncy.data(), perm.data());
   Check(err == 0 && ford::IsPermutation(grid.n, perm.data()), "NestedDissectionOrder", nx, ny, nz);
   std::fill(perm.begin(), perm.end(), -1);
   err = ford::AmdOrder(grid.n, xadj.data(), adjncy.data(), perm.data());
   Check(err == 0 && ford::IsPermutation(grid.n, perm.data()), "AmdOrder", nx, ny, nz);
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckParallelPartition(24, 24, 24, 8, 3 * 24 * 24);
   CheckParallelPartition(120, 120, 1, 9, 4 * 120);
   CheckParallelPartition(32, 32, 32, 27, 6 * 32 * 32);
   CheckSequential(24, 24, 24, 8, 3 * 24 * 24, 24 * 24);
   CheckSequential(120, 120, 1, 9, 4 * 120, 120);
   if(parallel_log::_grank == 0) printf(nfail ? "graph partition check FAILED\n" : "graph partition check passed\n");
   PargemslrFinalize();
   return nfail != 0;
}
