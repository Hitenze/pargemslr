#ifndef PARGEMSLR_DDPQ_H
#define PARGEMSLR_DDPQ_H

/**
 * @file ddpq.hpp
 * @brief The ddPQ ordering: row and column permutations that give a diagonally dominant leading block.
 * @details It follows
 *          - Y. Saad, "Multilevel ILU with reorderings for diagonal dominance", SIAM J. Sci. Comput. 27(3),
 *            1032-1057, 2005.
 */

#include <vector>

namespace pargemslr
{
   /**
    * @brief   One level of the ddPQ ordering.
    * @details Every row proposes its largest entry as a pivot. Rows with a small ratio of the largest entry to the
    *          1-norm are left out, the others are taken in the order of this ratio divided by the number of
    *          nonzeros. A row is accepted if its pivot still dominates the entries in the columns taken so far.
    * @param [in]  n       Matrix size.
    * @param [in]  A_i     Row pointer.
    * @param [in]  A_j     Column indices, no repeated entries in a row.
    * @param [in]  A_abs   Absolute values.
    * @param [in]  tol     Leave out the rows whose ratio is below tol times the largest ratio, between 0 and 1.
    * @param [out] P       Size n, row i of A is row P[i] of the permuted matrix.
    * @param [out] Q       Size n, column j of A is column Q[j] of the permuted matrix.
    * @return      The size of the leading block.
    */
   int DdpqOrder( int n, const int *A_i, const int *A_j, const double *A_abs, double tol, std::vector<int> &P, std::vector<int> &Q);
}

#endif
