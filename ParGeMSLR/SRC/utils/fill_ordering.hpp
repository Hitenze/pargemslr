#ifndef PARGEMSLR_FILL_ORDERING_H
#define PARGEMSLR_FILL_ORDERING_H

/**
 * @file fill_ordering.hpp
 * @brief Built-in fill-reducing orderings (approximate minimum degree and nested dissection) used for
 *        the local ILU factorizations, replacing the earlier calls to SuiteSparse AMD and METIS_NodeND.
 * @details Independent implementations written from the published algorithms; no code from SuiteSparse
 *          (AMD, CAMD, COLAMD, CSparse), METIS or ParMETIS was used.
 *
 *          Approximate minimum degree (AmdOrder):
 *          - P. R. Amestoy, T. A. Davis and I. S. Duff, "An approximate minimum degree ordering algorithm",
 *            SIAM J. Matrix Anal. Appl. 17(4), 886-905, 1996. (quotient graph, approximate external degree
 *            via |Le \ Lp|, element absorption and aggressive absorption, supervariables found by hashing,
 *            mass elimination)
 *          - P. R. Amestoy, T. A. Davis and I. S. Duff, "Algorithm 837: AMD, an approximate minimum degree
 *            ordering algorithm", ACM TOMS 30(3), 381-388, 2004. (removal of dense rows, postordering of the
 *            assembly tree) -- only the algorithm description was used.
 *          - A. George and J. W. H. Liu, "The evolution of the minimum degree ordering algorithm",
 *            SIAM Review 31(1), 1-19, 1989. (quotient graph model, supervariables, mass elimination)
 *
 *          Nested dissection (NestedDissectionOrder):
 *          - A. George, "Nested dissection of a regular finite element mesh", SIAM J. Numer. Anal. 10(2), 1973.
 *          - multilevel vertex separators from the built-in partitioner (gpart::NodeBisect, see
 *            graph_partition.hpp), computed on the graph of indistinguishable vertices (C. Ashcraft, "Compressed
 *            graphs and the minimum degree algorithm", SIAM J. Sci. Comput. 16(6), 1995);
 *          - the final order is a minimum degree ordering constrained by the dissection tree (leaves first, then
 *            the separators bottom-up by tree height), in the spirit of ND orderings finished by a constrained
 *            minimum degree pass (e.g. Ashcraft and Liu, "Robust ordering of sparse matrices using multisection",
 *            SIAM J. Matrix Anal. Appl. 19(3), 1998).
 *
 *          All graphs are given in compressed adjacency form (xadj, adjncy), symmetric, 0-based, with no self
 *          loops. The output permutation follows ParGeMSLR's convention: perm[k] is the old index of the
 *          vertex placed at position k.
 */

#include <vector>

namespace pargemslr
{
namespace ford
{

   /**
    * @brief   Pattern of A+A^T without the diagonal, as a symmetric adjacency graph.
    * @param [in]  n     Matrix size.
    * @param [in]  ia    Row pointer (CSR) or column pointer (CSC); either gives the same result.
    * @param [in]  ja    Column (or row) indices.
    * @param [out] xadj  Size n+1.
    * @param [out] adjncy
    * @return      0 on success, -1 on an index out of range.
    */
   int SymmetrizePattern( int n, const int *ia, const int *ja, std::vector<int> &xadj, std::vector<int> &adjncy);

   /**
    * @brief   Approximate minimum degree ordering of a symmetric graph.
    * @param [in]  n            Number of vertices.
    * @param [in]  xadj         Size n+1.
    * @param [in]  adjncy       Neighbours.
    * @param [out] perm         Size n, perm[k] = old index at position k.
    * @param [in]  dense_alpha  Vertices with degree > max(16, dense_alpha*sqrt(n)) are ordered last;
    *                           a negative value turns the dense test off. Default 10.
    * @return      0 on success.
    */
   int AmdOrder( int n, const int *xadj, const int *adjncy, int *perm, double dense_alpha = 10.0);

   /**
    * @brief   Approximate minimum degree constrained by groups: every vertex of group g is eliminated before any
    *          vertex of group g+1 (apart from vertices that become indistinguishable from a pivot, which are
    *          eliminated with it at no fill). cgroup == NULL gives plain AmdOrder.
    * @param [in]  cgroup   Size n, values in 0..n-1, or NULL.
    */
   int ConstrainedAmdOrder( int n, const int *xadj, const int *adjncy, const int *cgroup, int *perm, double dense_alpha = 10.0);

   /**
    * @brief   Nested dissection ordering of a symmetric graph, built on the built-in partitioner.
    * @param [in]  n          Number of vertices.
    * @param [in]  xadj       Size n+1.
    * @param [in]  adjncy     Neighbours.
    * @param [out] perm       Size n, perm[k] = old index at position k.
    * @param [in]  leaf_size  Subgraphs of at most this many vertices are not dissected further. Default 500.
    * @param [in]  seed       Random seed passed to the partitioner. Default 15.
    * @return      0 on success.
    */
   int NestedDissectionOrder( int n, const int *xadj, const int *adjncy, int *perm, int leaf_size = 500, unsigned long seed = 15);

   /**
    * @brief   Check that perm is a permutation of 0..n-1.
    */
   bool IsPermutation( int n, const int *perm);

}
}

#endif
