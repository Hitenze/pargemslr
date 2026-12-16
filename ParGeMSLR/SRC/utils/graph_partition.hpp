#ifndef PARGEMSLR_GRAPH_PARTITION_H
#define PARGEMSLR_GRAPH_PARTITION_H

/**
 * @file graph_partition.hpp
 * @brief Built-in multilevel graph partitioner used by ParGeMSLR instead of METIS/ParMETIS.
 * @details This is an independent implementation written from the published algorithms
 *          (no METIS or ParMETIS source code was used):
 *          - G. Karypis and V. Kumar, "A fast and high quality multilevel scheme for partitioning
 *            irregular graphs", SIAM J. Sci. Comput. 20(1), 1998.
 *            (heavy-edge matching, greedy graph growing, multilevel recursive bisection)
 *          - G. Karypis and V. Kumar, "Multilevel k-way partitioning scheme for irregular graphs",
 *            J. Parallel Distrib. Comput. 48(1), 1998. (multilevel k-way with greedy refinement;
 *            here followed by k-way Fiduccia-Mattheyses passes with rollback, as in Sanchis, "Multiple-way
 *            network partitioning", IEEE Trans. Computers 38(1), 1989)
 *          - G. Karypis and V. Kumar, "Parallel multilevel k-way partitioning scheme for irregular
 *            graphs", SC'96 / SIAM Review 41(2), 1999, and "A coarse-grain parallel formulation of
 *            multilevel k-way graph partitioning algorithm", PPSC 1997. (parallel coarsening,
 *            replicated initial partition, parallel greedy refinement)
 *          - C. M. Fiduccia and R. M. Mattheyses, "A linear-time heuristic for improving network
 *            partitions", DAC 1982. (2-way refinement)
 *          - B. Hendrickson and R. Leland, "A multilevel algorithm for partitioning graphs", SC'95.
 *          - A. George, "Nested dissection of a regular finite element mesh", SIAM J. Numer. Anal.
 *            10(2), 1973, and the Koenig/Hopcroft-Karp minimum vertex cover used to turn an edge
 *            separator into a vertex separator (Pothen and Fan, ACM TOMS 16(4), 1990).
 *          - B. Hendrickson and E. Rothberg, "Improving the run time and quality of nested dissection
 *            ordering", SIAM J. Sci. Comput. 20(2), 1998, and C. Ashcraft and J. W. H. Liu (1994, 1998)
 *            (multilevel vertex separators refined by node moves; NodeBisect and ParNodeND)
 *
 *          Graphs are given in the usual compressed adjacency format (xadj/adjncy) and should be
 *          symmetric. Self loops and out-of-range neighbours are ignored and repeated neighbours are
 *          merged (their weights added). Vertex/edge weights may be NULL (unit weights).
 *          When n >= nparts, no part is left empty. Results are deterministic for a given input,
 *          seed and number of ranks.
 */

#include <mpi.h>

namespace pargemslr
{
namespace gpart
{
   typedef long int gidx_t;

   /**
    * @brief   Multilevel recursive-bisection partition into nparts parts (replaces METIS_PartGraphRecursive).
    * @param [in]  n        Number of vertices.
    * @param [in]  xadj     Size n+1.
    * @param [in]  adjncy   Neighbours, size xadj[n].
    * @param [in]  vwgt     Vertex weights or NULL.
    * @param [in]  adjwgt   Edge weights or NULL.
    * @param [in]  nparts   Number of parts.
    * @param [in]  ubfactor Allowed imbalance, e.g. 1.03.
    * @param [in]  seed     Random seed.
    * @param [out] part     Size n, part id of every vertex.
    * @return      Edge cut.
    */
   gidx_t PartRecursive(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                        gidx_t nparts, double ubfactor, unsigned long seed, gidx_t *part);

   /**
    * @brief   Multilevel k-way partition (replaces METIS_PartGraphKway). Same arguments as PartRecursive.
    */
   gidx_t PartKway(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                   gidx_t nparts, double ubfactor, unsigned long seed, gidx_t *part);

   /**
    * @brief   Multilevel vertex separator (node bisection) of a symmetric graph, for nested dissection orderings.
    *          Missing reverse edges are added; edge weights are not used.
    * @param [in]  n         Number of vertices.
    * @param [in]  xadj      Adjacency offsets, length n+1.
    * @param [in]  adjncy    Neighbours.
    * @param [in]  vwgt      Vertex weights or NULL.
    * @param [in]  ubfactor  Allowed imbalance of the two sides, each side at most ubfactor * (total weight) / 2.
    * @param [in]  seed      Random seed.
    * @param [out] part      part[i] = 0 or 1 for the two sides, 2 for the separator. No edge joins side 0 and side 1.
    * @return      Separator weight.
    */
   gidx_t NodeBisect(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, double ubfactor,
                     unsigned long seed, gidx_t *part);

   /**
    * @brief   Parallel multilevel k-way partition of a distributed graph (replaces ParMETIS_V3_PartKway with
    *          unit weights). Vertex i of rank p has global id vtxdist[p]+i, adjncy holds global ids.
    * @param [in]  vtxdist  Size np+1.
    * @param [in]  xadj     Local, size nlocal+1.
    * @param [in]  adjncy   Local, global ids.
    * @param [in]  vwgt     Local vertex weights or NULL.
    * @param [in]  adjwgt   Local edge weights or NULL.
    * @param [in]  nparts   Number of parts.
    * @param [in]  ubfactor Allowed imbalance (ParMETIS ubvec), e.g. 1.05.
    * @param [out] part     Local, size nlocal.
    * @param [in]  comm     Communicator.
    * @return      Global edge cut (same on all ranks).
    */
   gidx_t ParPartKway(const gidx_t *vtxdist, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                      gidx_t nparts, double ubfactor, gidx_t *part, MPI_Comm comm);

   /**
    * @brief   Nested dissection of a distributed graph into np leaves and np-1 separators (replaces the way
    *          ParGeMSLR uses ParMETIS_V3_NodeND). np must be a power of two.
    * @details Labels follow the ParMETIS "sizes" order: leaves 0..np-1 from left to right, then the separators of
    *          the deepest level from left to right, ..., the top separator last (label 2*np-2).
    *          The graph is gathered on rank 0, symmetrized if needed, dissected there and the labels are
    *          scattered back, so rank 0 must hold the whole graph (fine for the top log2(np) levels;
    *          this option is experimental in ParGeMSLR).
    * @param [out] label    Local, size nlocal.
    * @return      0 on success, -1 if np is not a power of two.
    */
   int ParNodeND(const gidx_t *vtxdist, const gidx_t *xadj, const gidx_t *adjncy, gidx_t *label, MPI_Comm comm);

}
}

#endif
